#!/usr/bin/env python3
"""P2: the groove cells on the true playing surface, one flat frame per pad.

tiles.json (tessellate.py) holds each pad's groove cell in PLAN, seen from above. That's
right for the near-flat inner pads but not the outer ring, which tilts 34-36 deg: there a
plan outline is about 20% too short radially. This script, per pad:

  1. lifts the plan cell (clipped at r = EDGE_R, 2 mm inside the playing surface's edge,
     so no skin touches the rim lip) onto the scanned surface (surface.npz),
  2. fits the plane that best matches the surface inside the cell,
  3. projects the lifted cell outline onto that plane along its normal, so the outline is
     the pad's true extent seen square-on, and re-fits the circuit cavity beside the piezo,
  4. places the pad's own frame:
        origin  on the skin's flat underside, under the piezo point (the pad centre on
                the surface, projected along the normal)
        e1      radial, outward, in the pad's plane;  e2 = n x e1;  n the plane normal, up
     so a point (a, b, h) of the pad is at  origin + a*e1 + b*e2 + h*n  in the drum frame.
     The skin occupies 0 <= h <= surface (SKIN_MIN at its thinnest), the tile -H <= h <= 0.

Seen from +n the (a, b) frame is counter-clockwise, i.e. outlines are "seen from above"
and make_tiles.py uses them as they are.

Writes tiles3d.json (same fields as tiles.json, in each pad's (a, b) frame, plus "frame",
"hub" = the pan axis in (a, b), "tilt_deg", "relief_mm", "stretch") and
renders/surface_cells.png. Prints a table.

Usage:  python surface_cells.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from shapely import contains_xy
from shapely.geometry import Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EDGE_R = 236.0       # clip the outer cells here: the surface ends at r = 238 (rim lip beyond)
WALL_GAP = 1.2       # half the groove between pads, in the pad's plane (5 Dec: 2.4 mm groove, near
                     # the scan's 2.9 mm, so the TPU fill is 2.0 at the surface). Less where the pad
                     # would not fit its circuit cavity (3.0 left no room in I0 and I2).
TESS_GAP = 0.6       # tessellate.py's own shrink per side
SKIN_MIN = 3.0       # keep in step with make_tiles.SKIN_MIN
OVERLAY_T = 1.5      # TPU top layer glued on every skin (5 Dec): the skin stops this far below the surface
GRID = 1.0           # plane-fit sample spacing, mm


class Surface:
    """The playing surface y(x, z) in the drum frame (scan_surface.py)."""

    def __init__(self, path=os.path.join(HERE, "surface.npz")):
        from scipy.ndimage import distance_transform_edt
        d = np.load(path)
        Y = d["y"].copy()
        # the scan stops at r = 238 mm; a pad tilted 35 deg reaches a few mm past that when its
        # edge is projected along the pad's normal, so carry the edge height outward (nearest value)
        bad = np.isnan(Y)
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        Y[bad] = Y[tuple(i[bad] for i in idx)]
        self.valid = ~bad
        self.f = RegularGridInterpolator((d["z"], d["x"]), Y, bounds_error=False, fill_value=None)

    def y(self, x, z):
        return self.f(np.c_[np.ravel(z), np.ravel(x)]).reshape(np.shape(x))


def frame_arrays(fr):
    return (np.asarray(fr["origin"]), np.asarray(fr["e1"]), np.asarray(fr["e2"]), np.asarray(fr["n"]))


def to_world(fr, a, b, h):
    """Pad frame (a, b, h) -> drum frame, arrays of points (N, 3)."""
    O, e1, e2, n = frame_arrays(fr)
    a, b, h = (np.asarray(v, float).reshape(-1, 1) for v in (a, b, h))
    return O + a * e1 + b * e2 + h * n


def height_on_normal(surf, fr, a, b, iters=12):
    """Distance h along the frame normal from the point (a, b, 0) up to the surface, NaN off it.
    Solves y(P) = surf.y(P.x, P.z) for P = base + h n by Newton steps (|slope| < 1 so it converges)."""
    O, e1, e2, n = frame_arrays(fr)
    base = O + np.outer(a, e1) + np.outer(b, e2)
    h = np.zeros(len(base))
    for _ in range(iters):
        P = base + np.outer(h, n)
        g = P[:, 1] - surf.y(P[:, 0], P[:, 2])          # height above the surface
        # d g / d h = n_y - (dY/dx n_x + dY/dz n_z); slopes from a small finite difference
        e = 0.5
        dx = (surf.y(P[:, 0] + e, P[:, 2]) - surf.y(P[:, 0] - e, P[:, 2])) / (2 * e)
        dz = (surf.y(P[:, 0], P[:, 2] + e) - surf.y(P[:, 0], P[:, 2] - e)) / (2 * e)
        dg = n[1] - dx * n[0] - dz * n[2]
        h = h - g / dg
    return h


def densify(coords, step=1.0):
    out = []
    for p, q in zip(coords[:-1], coords[1:]):
        k = max(1, int(np.ceil(np.hypot(*(np.subtract(q, p))) / step)))
        out += [np.add(p, np.subtract(q, p) * i / k) for i in range(k)]
    return np.array(out)


def lift_cell(surf, rec):
    """One pad: plan cell -> plane, frame and (a, b) outline."""
    plan = Polygon(rec["polygon"]).buffer(TESS_GAP, join_style=2).intersection(Point(0, 0).buffer(EDGE_R, 256))
    if plan.geom_type != "Polygon":
        plan = max(plan.geoms, key=lambda g: g.area)
    # plane fit on a grid inside the cell (plan coordinates are (x, z) of the drum frame)
    x0, z0, x1, z1 = plan.bounds
    gx, gz = np.meshgrid(np.arange(x0, x1, GRID), np.arange(z0, z1, GRID))
    G = np.c_[gx.ravel(), gz.ravel()]
    G = G[contains_xy(plan, G[:, 0], G[:, 1])]
    Y = surf.y(G[:, 0], G[:, 1])
    ok = ~np.isnan(Y)
    A = np.c_[G[ok], np.ones(ok.sum())]
    (cx, cz, c0), *_ = np.linalg.lstsq(A, Y[ok], rcond=None)
    n = np.array([-cx, 1.0, -cz])
    n /= np.linalg.norm(n)
    # piezo point: the pad centre on the surface
    px, pz = rec["piezo"]
    S = np.array([px, surf.y(np.array([px]), np.array([pz]))[0], pz])
    plane_pt = np.array([px, cx * px + cz * pz + c0, pz])
    O = S - np.dot(S - plane_pt, n) * n                    # S projected onto the plane
    r = np.array([px, 0.0, pz])
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1.0, 0.0, 0.0])
    e1 = r - np.dot(r, n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    fr = {"origin": O, "e1": e1, "e2": e2, "n": n}
    # outline: lift the plan boundary onto the surface, project onto the plane
    B = densify(np.asarray(plan.exterior.coords), 1.0)
    P = np.c_[B[:, 0], surf.y(B[:, 0], B[:, 1]), B[:, 1]]
    if np.isnan(P[:, 1]).any():
        raise RuntimeError(f"{rec['pad']}: cell runs off the surface")
    ab = np.c_[(P - O) @ e1, (P - O) @ e2]
    cell = Polygon(ab).buffer(0)
    # the skin's underside sits SKIN_MIN + OVERLAY_T below the lowest point of the surface over the cell
    gab = np.c_[(np.c_[G[ok, 0], Y[ok], G[ok, 1]] - O) @ e1, (np.c_[G[ok, 0], Y[ok], G[ok, 1]] - O) @ e2]
    h = height_on_normal(surf, fr, gab[:, 0], gab[:, 1])
    hb = height_on_normal(surf, fr, ab[:, 0], ab[:, 1])
    lo = min(np.nanmin(h), np.nanmin(hb))
    relief = max(np.nanmax(h), np.nanmax(hb)) - lo
    fr["origin"] = O + (lo - SKIN_MIN - OVERLAY_T) * n
    # the pan axis in (a, b): where the mux hub is
    hub = np.array([0.0, O[1], 0.0]) - fr["origin"]
    tilt = np.degrees(np.arccos(n[1]))
    # radial stretch: true radial extent over plan radial extent
    rad_plan = np.ptp(np.hypot(B[:, 0], B[:, 1]))
    stretch = np.ptp(ab[:, 0]) / rad_plan if rad_plan > 0 else 1.0
    return dict(plan=plan, cell=cell, frame=fr, hub=(float(hub @ e1), float(hub @ e2)),
                tilt=tilt, relief=relief, stretch=stretch)


def check_handedness(fr):
    """(a, b) must map to the view from above, (x, -z), without a mirror."""
    O, e1, e2, n = frame_arrays(fr)
    M = np.array([[e1[0], e2[0]], [-e1[2], -e2[2]]])
    return np.linalg.det(M) > 0


def main():
    from tessellate import CAVITIES, PIEZO_D, best_fit
    surf = Surface()
    recs = json.load(open(os.path.join(HERE, "tiles.json")))
    out, rows, lifted = [], [], {}
    for rec in recs:
        L = lift_cell(surf, rec)
        assert check_handedness(L["frame"]), rec["pad"]
        # widest groove up to WALL_GAP a side that still leaves room for the circuit cavity
        # (I0 takes 1.0 at most)
        for gap in np.arange(WALL_GAP, 0.55, -0.1):
            cell = L["cell"].buffer(-gap, join_style=2)
            if cell.geom_type != "Polygon":
                cell = max(cell.geoms, key=lambda g: g.area)
            if best_fit(cell, None, *CAVITIES["linear"], (0.0, 0.0)):
                break
        if gap < WALL_GAP - 0.01:
            print(f"{rec['pad']}: groove {gap:.1f} a side (not {WALL_GAP}) so the circuit cavity fits")
        piezo = Point(0, 0).buffer(PIEZO_D[rec["ring"]] / 2, 64)
        fits = cell.buffer(-1.6).contains(piezo)
        kind, pose = None, None
        for name, (w, h) in CAVITIES.items():
            if name != "linear":      # make_tiles.py builds the 36 x 13 layout only
                continue
            f = best_fit(cell, piezo, w, h, (0.0, 0.0))
            if f:
                kind, pose = name, {"x": round(f[1], 2), "y": round(f[2], 2), "angle": f[3], "w": w, "h": h, "layer": "beside"}
        if pose is None:
            w, h = CAVITIES["linear"]
            f = best_fit(cell, None, w, h, (0.0, 0.0))
            kind, pose = "layer2", {"x": round(f[1], 2), "y": round(f[2], 2), "angle": f[3], "w": w, "h": h, "layer": "under"}
        fr = {k: [round(float(v), 5) for v in L["frame"][k]] for k in ("origin", "e1", "e2", "n")}
        out.append({"pad": rec["pad"], "note": rec["note"], "ring": rec["ring"], "piezo": [0.0, 0.0],
                    "piezo_fits": bool(fits), "cavity": kind, "pose": pose, "area_mm2": round(cell.area),
                    "polygon": [[round(x, 2), round(y, 2)] for x, y in list(cell.exterior.coords)[:-1]],
                    "frame": fr, "hub": [round(v, 2) for v in L["hub"]],
                    "tilt_deg": round(L["tilt"], 2), "relief_mm": round(L["relief"], 2),
                    "stretch": round(L["stretch"], 3)})
        lifted[rec["pad"]] = L
        a0, b0, a1, b1 = cell.bounds
        rows.append(f"{rec['pad']:4s} tilt {L['tilt']:5.1f}  relief {L['relief']:5.1f} mm  "
                    f"area plan {Polygon(rec['polygon']).area / 100:6.1f} -> {cell.area / 100:6.1f} cm2  "
                    f"radial x{L['stretch']:.3f}  {a1 - a0:5.0f} x {b1 - b0:4.0f} mm  cavity {pose['layer']}")
    json.dump(out, open(os.path.join(HERE, "tiles3d.json"), "w"), indent=1)
    print("\n".join(rows))
    under = [o["pad"] for o in out if o["pose"]["layer"] == "under"]
    print(f"cavity under the piezo: {len(under)} ({' '.join(under)}); beside: {len(out) - len(under)}")
    render(recs, lifted, out, os.path.join(HERE, "renders", "surface_cells.png"))


def render(recs, lifted, out, path):
    fig, ax = plt.subplots(figsize=(9, 9))
    ringc = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
    for rec in recs:
        L = lifted[rec["pad"]]
        col = ringc[rec["ring"]]
        P = Polygon(rec["polygon"])
        ax.plot(*np.c_[P.exterior.xy].T * [[1], [-1]], color="#aaa", lw=0.6, ls=":")
        x, z = L["plan"].exterior.xy
        ax.fill(x, -np.asarray(z), fc=col, alpha=0.10, ec=col, lw=1.0)
        ax.text(rec["piezo"][0], -rec["piezo"][1], f"{rec['pad']}\n{L['tilt']:.0f}°", ha="center", va="center", fontsize=6.5)
    ax.add_patch(plt.Circle((0, 0), EDGE_R, fc="none", ec="#222", lw=1.0, ls="--"))
    ax.set_aspect("equal")
    ax.set_xlim(-265, 265)
    ax.set_ylim(-265, 265)
    ax.grid(alpha=0.2)
    ax.set_title(f"Plan, seen from above: cells clipped at r = {EDGE_R:.0f} mm (dashed),\n"
                 "dotted = old cells to r = 258 mm. Numbers: tilt of each pad's plane.", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    render_outlines(out, path.replace("surface_cells", "surface_outlines"))


def render_outlines(out, path):
    """Every pad's true outline in its own plane, same scale, radial (e1) up the page."""
    from shapely.affinity import rotate as srot, translate as stra
    from shapely.geometry import box
    ringc = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
    v = lambda a, b: (-np.asarray(b), np.asarray(a))     # e1 up, e2 left: seen from above
    fig, axs = plt.subplots(5, 6, figsize=(15, 13.5))
    for ax in axs.flat:
        ax.axis("off")
    for ax, o in zip(axs.flat, out):
        col = ringc[o["ring"]]
        cell = Polygon(o["polygon"])
        ax.fill(*v(*cell.exterior.xy), fc=col, alpha=0.12, ec=col, lw=1.2)
        p = o["pose"]
        r = stra(srot(box(-p["w"] / 2, -p["h"] / 2, p["w"] / 2, p["h"] / 2), p["angle"], origin=(0, 0)), p["x"], p["y"])
        ax.fill(*v(*r.exterior.xy), fc="#eee" if p["layer"] == "beside" else "none", ec="#222", lw=0.8,
                ls="-" if p["layer"] == "beside" else "--")
        d = 20.0 if o["pad"] in ("I2", "I4") else 27.0
        ax.add_patch(plt.Circle((0, 0), d / 2, fc="#ecc94b", ec="#975a16", lw=0.6, alpha=0.9))
        hx, hy = v(*(np.array(o["hub"]) / np.hypot(*o["hub"]) * 40))
        ax.annotate("", xy=(hx, hy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#555", lw=0.8))
        ax.set_xlim(-80, 80)
        ax.set_ylim(-110, 70)
        ax.set_aspect("equal")
        ax.set_title(f"{o['pad']}  {o['tilt_deg']:.0f}°  relief {o['relief_mm']:.1f} mm", fontsize=9)
    fig.suptitle("True pad outlines, each in its own plane, all at the same scale (160 mm across a panel). "
                 "Outward is up; arrow: towards the pan centre.\nYellow: piezo (27 or 20 mm). Grey: circuit cavity "
                 "beside the piezo; dashed: under it. Relief: how far the playing face rises above the flat underside.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
