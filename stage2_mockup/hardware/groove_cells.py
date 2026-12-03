"""Per-pad cells whose boundaries follow the grooves between notes.

Source: docs/tenor_pan_layout.png, a top-down render of the real deepPan pad outlines
(from the 3D model), registered to the pad centres in stage 3's data [R1]:

  1. segment the outer (red), central (blue) and inner (green) pad pixels: 29 blobs;
  2. match blobs to pads one-to-one within each ring, then warp the image into the
     level frame with a thin-plate spline that hits all 29 pad centres exactly (the
     image is a view of the tilted scan, so the deep central and inner pads shift by up
     to ~20 mm against a plain similarity fit);
  3. give every pixel inside the rim to its nearest pad (a distance transform), so each
     cell boundary runs down the middle of the groove between two notes;
  4. trace each cell's outline and convert it to millimetres in the level frame.

When the stage 3 groove meshes are available (data/grooves/*.obj, built from
"Tenor Pan only.obj"), they should replace the image as the source.
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from shapely.geometry import Polygon
from skimage import measure

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
IMG = os.path.join(ROOT, "docs", "tenor_pan_layout.png")


def _blobs():
    im = np.array(Image.open(IMG).convert("RGB")).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    masks = {
        "outer": (r > 150) & (g < 110) & (b < 100),
        "central": (b > 150) & (r < 110) & (g > 100) & (g < 190),
        "inner": (g > 150) & (r < 120) & (b < 150),
    }
    blobs = []
    for ring, m in masks.items():
        m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3))
        lab, n = ndimage.label(m)
        for i in range(1, n + 1):
            region = lab == i
            if region.sum() > 2000:            # drop the legend swatches
                cy, cx = ndimage.center_of_mass(region)
                blobs.append({"ring": ring, "mask": region, "px": np.array([cx, cy])})
    return im.shape[:2], blobs


def _fit_similarity(src, dst):
    """Least-squares similarity dst ~ s R src + t (2D)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1, d]) @ vt
    s = (sig * [1, d]).sum() / (a ** 2).sum()
    return s, rot, md - s * rot @ ms


def groove_cells(pads, rim_r):
    from scipy.interpolate import RBFInterpolator
    from scipy.optimize import linear_sum_assignment
    shape, blobs = _blobs()
    keys = list(pads)
    mm = {k: np.array([pads[k].centroid[0], pads[k].centroid[2]]) for k in keys}
    # 1. rough similarity from the outer ring (image y flipped)
    outer_px = np.array([bl["px"] for bl in blobs if bl["ring"] == "outer"])
    c_px = outer_px.mean(0)
    outer_mm = np.array([mm[k] for k in keys if pads[k].ring == "outer"])
    s0 = np.linalg.norm(outer_mm, axis=1).mean() / np.linalg.norm(outer_px - c_px, axis=1).mean()
    rough = lambda p: np.array([(p[0] - c_px[0]) * s0, -(p[1] - c_px[1]) * s0])
    # 2. optimal one-to-one matching of blobs to pads within each ring
    for ring in ("outer", "central", "inner"):
        bl_r = [bl for bl in blobs if bl["ring"] == ring]
        k_r = [k for k in keys if pads[k].ring == ring]
        cost = np.array([[np.linalg.norm(mm[k] - rough(bl["px"])) for k in k_r] for bl in bl_r])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            bl_r[i]["pad"] = k_r[j]
    assert len({bl["pad"] for bl in blobs}) == 29, "blob-to-pad matching failed"
    # 3. smooth warp image px -> level-frame mm, exact at the 29 pad centres
    src = np.array([bl["px"] for bl in blobs])
    dst = np.array([mm[bl["pad"]] for bl in blobs])
    warp = RBFInterpolator(src, dst, kernel="thin_plate_spline")
    sim_resid = np.linalg.norm(np.array([rough(p) for p in src]) - dst, axis=1)
    # 4. nearest-pad labelling of every pixel, restricted to the rim
    label = np.zeros(shape, int)
    for i, bl in enumerate(blobs, 1):
        label[bl["mask"]] = i
    _, (iy, ix) = ndimage.distance_transform_edt(label == 0, return_indices=True)
    nearest = label[iy, ix]
    step = 4                                                    # warp a coarse grid, then upsample
    gy, gx = np.mgrid[0:shape[0]:step, 0:shape[1]:step]
    gmm = warp(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gy.shape[0], gy.shape[1], 2)
    r_coarse = np.hypot(gmm[..., 0], gmm[..., 1])
    r_full = np.kron(r_coarse, np.ones((step, step)))[:shape[0], :shape[1]]
    inside = r_full <= rim_r
    cells = {}
    for i, bl in enumerate(blobs, 1):
        m = ndimage.binary_opening((nearest == i) & inside, iterations=2)
        cs = measure.find_contours(m.astype(float), 0.5)
        c = max(cs, key=len)                                    # (row, col)
        poly = Polygon(warp(c[:, ::-1])).buffer(0).simplify(0.4)
        cells[bl["pad"]] = poly
    return cells, {"rough_similarity_resid_mm_mean": float(sim_resid.mean()),
                   "rough_similarity_resid_mm_max": float(sim_resid.max()),
                   "warp": "thin-plate spline, exact at the 29 pad centres"}
