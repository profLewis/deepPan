#!/usr/bin/env python3
"""Tessellate the underside of the pan into one tile per pad, with tile boundaries
running down the grooves between notes (groove_cells.py: the real pad outlines from
docs/tenor_pan_layout.png, warped onto the stage 3 pad centres). Voronoi cells of the
pad centres are the fallback (--voronoi). Then check what fits in each tile.

Each tile would hold, on its top face, a recess for the piezo disc (at the pad centre,
glued to the cardboard or the printed pad above) and, beside it, the component cavity
of the conditioning circuit. Two cavity layouts are tried:
    linear  36 x 13 mm  (the layout in piezo_module.scad: parts in a row, 2 rows)
    compact 24 x 18 mm  (same 5 parts folded into 3 short rows)
For each tile we search over position and angle for the first layout that fits beside
the piezo; if neither does, the tile only carries the piezo and the circuit moves to
the second layer (the mux tray under the centre).

Writes renders/tessellation.png, tiles.json (polygons + cavity poses) and prints a summary.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.affinity import rotate, translate
from shapely.ops import voronoi_diagram

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "stage1_sticks", "host"))
from pan_geometry import load_pads  # noqa: E402
sys.path.insert(0, HERE)
from groove_cells import groove_cells  # noqa: E402

RIM_R = 258.0          # tile layer outer radius (mm), just inside the drum wall
WALL_GAP = 0.6         # clearance on each side between neighbouring tiles
EDGE = 1.6             # minimum wall between cavity / piezo recess and the tile edge
PIEZO_D = {"outer": 27.6, "central": 27.6, "inner": 14.6}   # recess: large / small bare discs (placeholders: measure, see piezo_mount.scad)
CAVITIES = {"linear": (36.0, 13.0), "compact": (24.0, 18.0)}


def best_fit(region, piezo, w, h, c0):
    """Search positions and angles for a w x h rectangle inside region, not hitting piezo
    (pass piezo=None to allow overlap, i.e. a cavity on the layer under the piezo)."""
    keep_out = piezo.buffer(EDGE) if piezo is not None else None
    inner = region.buffer(-EDGE)
    if inner.is_empty:
        return None
    minx, miny, maxx, maxy = inner.bounds
    best = None
    rect0 = box(-w / 2, -h / 2, w / 2, h / 2)
    for ang in range(0, 180, 6):
        r = rotate(rect0, ang, origin=(0, 0))
        for x in np.arange(minx, maxx, 2.0):
            for y in np.arange(miny, maxy, 2.0):
                cand = translate(r, x, y)
                if inner.contains(cand) and (keep_out is None or not cand.intersects(keep_out)):
                    d = np.hypot(x - c0[0], y - c0[1])          # prefer close to the piezo
                    if best is None or d < best[0]:
                        best = (d, x, y, ang)
    return best


def main():
    pads = load_pads()
    order = sorted(pads, key=lambda k: ("OCI".index(k[0]), int(k[1:])))
    pts = {k: (pads[k].centroid[0], pads[k].centroid[2]) for k in order}
    rim = Point(0, 0).buffer(RIM_R, 128)
    use_voronoi = "--voronoi" in sys.argv
    if use_voronoi:
        vor = voronoi_diagram(MultiPoint(list(pts.values())), envelope=rim.buffer(50))
        raw_cells = {k: next(c for c in vor.geoms if c.contains(Point(pts[k]))).intersection(rim) for k in order}
    else:
        raw_cells, info = groove_cells(pads, RIM_R)
        print("groove cells:", info)
    out, summary = [], {"linear": [], "compact": [], "layer2": []}
    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    ringc = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
    for k in order:
        p = Point(pts[k])
        cell = raw_cells[k].intersection(rim).buffer(-WALL_GAP)
        if cell.geom_type != "Polygon":
            cell = max(cell.geoms, key=lambda g: g.area)
        piezo = p.buffer(PIEZO_D[pads[k].ring] / 2, 64)
        fits_piezo = cell.buffer(-EDGE).contains(piezo)
        kind, pose = None, None
        for name, (w, h) in CAVITIES.items():
            f = best_fit(cell, piezo, w, h, pts[k])
            if f:
                kind, pose = name, {"x": round(f[1], 2), "y": round(f[2], 2), "angle": f[3], "w": w, "h": h, "layer": "beside"}
                break
        if pose is None:   # no room beside the piezo: put the cavity on a lower layer, under it
            w, h = CAVITIES["linear"]
            f = best_fit(cell, None, w, h, pts[k])
            kind = "layer2"
            pose = {"x": round(f[1], 2), "y": round(f[2], 2), "angle": f[3], "w": w, "h": h, "layer": "under"}
        summary[kind].append(k)
        col = ringc[pads[k].ring]
        xs, ys = cell.exterior.xy
        ax.fill(xs, ys, fc=col, alpha=0.10, ec=col, lw=1.2)
        ax.add_patch(plt.Circle(pts[k], PIEZO_D[pads[k].ring] / 2, fc="#ecc94b", ec="#975a16", lw=0.7))
        if pose:
            r = translate(rotate(box(-pose["w"] / 2, -pose["h"] / 2, pose["w"] / 2, pose["h"] / 2), pose["angle"], origin=(0, 0)), pose["x"], pose["y"])
            rx, ry = r.exterior.xy
            if pose["layer"] == "beside":
                ax.fill(rx, ry, fc="white", ec="#222", lw=0.8)
            else:
                ax.fill(rx, ry, fc="none", ec="#222", lw=1.1, ls="--", zorder=5)
                ax.text(pose["x"], pose["y"] - 11, "under", ha="center", fontsize=6, color="#222", zorder=5)
        ax.text(pts[k][0], pts[k][1], k, ha="center", va="center", fontsize=6.5, fontweight="bold")
        out.append({"pad": k, "note": pads[k].note + str(pads[k].octave), "ring": pads[k].ring,
                    "piezo": [round(v, 2) for v in pts[k]], "piezo_fits": bool(fits_piezo),
                    "cavity": kind, "pose": pose, "area_mm2": round(cell.area),
                    "polygon": [[round(x, 2), round(y, 2)] for x, y in list(cell.exterior.coords)[:-1]]})
    ax.add_patch(plt.Circle((0, 0), RIM_R, fc="none", ec="#222", lw=1.5))
    ax.set_xlim(-270, 270)
    ax.set_ylim(-270, 270)
    ax.set_aspect("equal")
    ax.set_title(("Tessellated tiles, one per pad: Voronoi cells of the pad centres" if use_voronoi else
                  "Tessellated tiles, one per pad: boundaries follow the grooves between notes") + "\n"
                 f"White: component cavity that fits beside the piezo. linear {len(summary['linear'])}, "
                 f"compact {len(summary['compact'])}; dashed = cavity under the piezo (2-layer tile) {len(summary['layer2'])}", fontsize=10, loc="left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "tessellation.png"), dpi=170)
    json.dump(out, open(os.path.join(HERE, "tiles.json"), "w"), indent=1)
    for kname, ks in summary.items():
        print(f"{kname:8s} {len(ks):2d}  {' '.join(ks)}")
    print("piezo recess fits in every tile:", all(o["piezo_fits"] for o in out))
    for o in out:
        if o["ring"] == "inner":
            print(o["pad"], "area", o["area_mm2"], "cavity", o["cavity"])


if __name__ == "__main__":
    main()
