#!/usr/bin/env python3
"""Punch marks along the grooves (owner's idea, 5 Dec).

A real pan's notes are bounded by a groove punched with a nail-set: a line of small round dents
round each dome. The scan holds those grooves as its "Groves" objects, one strip about 2.9 mm
wide per note: a closed ring round each central and inner dome, an open U round each outer
note's inner end. This script takes each strip in plan, walks its centre line, puts a dent
every PUNCH_PITCH (with a little seeded jitter in spacing, size and depth, so it looks
hand-punched) and lifts it onto the playing surface.

Writes punch_points.json: a list of {"x", "y", "z", "r", "depth"} in the drum frame (y up;
(x, y, z) on the playing surface). make_tiles.py dents each pad's TPU top layer with the ones
that fall on it, carrier.py dents the TPU groove fill with the rest.

Usage:  python groove_lines.py
"""
import json
import os
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scan_surface as SS  # noqa: E402
from surface_cells import Surface  # noqa: E402

SCAN = os.path.expanduser("~/Documents/retirement/3D printing /tenor-steel-pan-1/Tenor Pan only.obj")
OUT = os.path.join(HERE, "punch_points.json")
PUNCH_D = 3.0        # dent diameter (the scan's grooves are 2.9 mm wide)
PUNCH_DEPTH = 0.6    # dent depth
PUNCH_PITCH = 3.5    # spacing along the groove
SLIVER = 1.2         # strip shrunk by this each side: what's left traces its centre line


def groove_strips():
    """The scan's groove strips in plan (x, z), drum frame."""
    V, objs = SS.read_obj(SCAN)
    V = SS.level(V)
    ax = json.load(open(os.path.join(SS.S3, "drum_axis.json")))
    V = (V - np.array(ax["axis_point"])) @ np.array(ax["rotation_matrix"]).T
    strips = []
    for name, o in objs.items():
        if o["mtl"] != "Groves" or not o["faces"]:
            continue
        tris = []
        for f in o["faces"]:
            tris += [Polygon(V[[f[0], f[i], f[i + 1]]][:, [0, 2]]) for i in range(1, len(f) - 1)]
        A = unary_union([t.buffer(0.01) for t in tris if t.area > 1e-6])
        if A.geom_type != "Polygon":
            A = max(A.geoms, key=lambda g: g.area)
        strips.append((name, A))
    return strips


def punch_points(strips, seed=1868):
    rng = np.random.default_rng(seed)
    pts = []
    for name, A in strips:
        s = A.buffer(-SLIVER)
        if s.is_empty:
            s = A
        geoms = list(getattr(s, "geoms", [s]))
        cand = []
        for g in geoms:
            for ring in [g.exterior, *g.interiors]:
                line = ring.segmentize(0.3)
                cand.append(np.asarray(line.coords)[:, :2])
        cand = np.vstack(cand)
        took = []
        need = PUNCH_PITCH * rng.uniform(0.9, 1.1)
        for p in cand:
            if not took or np.min(np.hypot(*(np.asarray(took) - p).T)) >= need:
                took.append(p)
                need = PUNCH_PITCH * rng.uniform(0.9, 1.1)
        took = np.asarray(took) + rng.normal(0, 0.15, (len(took), 2))
        pts += [(x, z, PUNCH_D / 2 * rng.uniform(0.9, 1.1), PUNCH_DEPTH * rng.uniform(0.8, 1.2))
                for x, z in took]
    return pts


def load():
    return json.load(open(OUT))


def dent(p, seg=20):
    """One punch mark as a sphere in the drum frame: cuts a dent p["r"] wide, p["depth"] deep,
    into the surface at p, along its normal."""
    from manifold3d import Manifold
    R = (p["r"] ** 2 + p["depth"] ** 2) / (2 * p["depth"])
    c = np.array([p["x"], p["y"], p["z"]]) + (R - p["depth"]) * np.array(p["n"])
    return Manifold.sphere(R, seg).translate(tuple(c))


def main():
    strips = groove_strips()
    pts = punch_points(strips)
    surf = Surface()
    P = np.array(pts)
    y = surf.y(P[:, 0], P[:, 1])
    e = 0.5                                       # surface normal by central differences
    gx = (surf.y(P[:, 0] + e, P[:, 1]) - surf.y(P[:, 0] - e, P[:, 1])) / (2 * e)
    gz = (surf.y(P[:, 0], P[:, 1] + e) - surf.y(P[:, 0], P[:, 1] - e)) / (2 * e)
    N = np.c_[-gx, np.ones(len(P)), -gz]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    out = [{"x": round(float(x), 3), "y": round(float(yy), 3), "z": round(float(z), 3),
            "r": round(float(r), 3), "depth": round(float(d), 3), "n": [round(float(v), 4) for v in nn]}
           for (x, z, r, d), yy, nn in zip(pts, y, N)]
    json.dump(out, open(OUT, "w"))
    print(f"{len(strips)} groove strips, {len(out)} punch marks -> {os.path.basename(OUT)}")


if __name__ == "__main__":
    main()
