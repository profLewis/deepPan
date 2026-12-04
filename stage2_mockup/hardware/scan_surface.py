#!/usr/bin/env python3
"""P1: the drum's playing surface from the scan, as a height field in the level frame.

The scan (stage3_printed_pan/data/Tenor Pan only.obj, gitignored: copy it there) is a
whole scene: drum, stand, knobs, a floor plane and two pairs of sticks lying on the
playing surface. Only the playing surface is kept: objects with material "Pan" (the
notes and the bowl between them) or "Groves" (the grooves round each note), minus the
rim lip and drum wall (objects that reach beyond RIM_R).

Drum frame: the level frame of stage1_sticks/host/pan_geometry.py (scan cm x 20 -> mm,
minus the centroid offset, then the section rotation), corrected so the drum wall is
vertical. The wall in the scan is an exact cylinder; its axis is fitted here and written to
stage3_printed_pan/data/drum_axis.json (shift the axis to the origin, rotate it onto y),
which pan_geometry.py then applies too. x right, y up the drum axis, z towards O0.
The plan coordinates used by tiles.json are (x, z).

Writes surface.npz: the top of the playing surface sampled on a 1 mm grid,
    x (nx,), z (nz,), y (nz, nx) float32, NaN outside the surface,
and renders/surface.png (height map with the tile outlines, and the per-tile check:
tilt of the best-fit plane, curve above it).

Usage: python scan_surface.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator
from shapely import contains_xy
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
S3 = os.path.join(ROOT, "stage3_printed_pan", "data")
SCAN = os.path.join(S3, "Tenor Pan only.obj")
KEEP = {"Pan", "Groves"}
RIM_R = 238.0       # objects reaching beyond this are the rim lip / drum wall
GRID = 1.0          # mm


def read_obj(path):
    """Vertices and per-object (material, faces). Handles '\\' line continuations."""
    V, objs, cur = [], {}, None
    buf = ""
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.endswith("\\"):
                buf += line[:-1] + " "
                continue
            line, buf = buf + line, ""
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith(("g ", "o ")):
                cur = line.split(None, 1)[1].strip()
                objs.setdefault(cur, {"mtl": "", "faces": []})
            elif line.startswith("usemtl") and cur:
                objs[cur]["mtl"] = line.split(None, 1)[1].strip()
            elif line.startswith("f ") and cur:
                idx = [int(p.split("/")[0]) for p in line.split()[1:]]
                objs[cur]["faces"].append([i - 1 if i > 0 else len(V) + i for i in idx])
    return np.array(V), objs


def level(V):
    R = np.array(json.load(open(os.path.join(S3, "quarters", "section_properties.json")))["rotation_matrix"])
    off = np.array(json.load(open(os.path.join(S3, "pan_centroid_offset.json")))["centroid_offset_mm"])
    return (V * 20.0 - off) @ R.T


def fit_drum_axis(V, objs):
    """Fit a cylinder to the drum wall (the 'Pan' object that runs down the skirt). Returns
    the transform to the drum frame: p_drum = R @ (p_level - [cx, 0, cz])."""
    from scipy.optimize import least_squares
    wall = None
    for name, o in objs.items():
        if o["mtl"] != "Pan" or not o["faces"]:
            continue
        vi = np.unique(np.concatenate([np.array(f) for f in o["faces"]]))
        if np.ptp(V[vi, 1]) > 100 and np.hypot(V[vi, 0], V[vi, 2]).min() > 200:
            wall = (name, V[vi])
    name, W = wall
    W = W[(W[:, 1] > -110) & (W[:, 1] < 20)]                      # the straight skirt

    def resid(p):
        cx, cz, tx, tz, r = p
        d = np.array([tx, 1.0, tz]) / np.linalg.norm([tx, 1.0, tz])
        q = W - np.array([cx, 0.0, cz])
        return np.linalg.norm(q - np.outer(q @ d, d), axis=1) - r

    f = least_squares(resid, [0, 0, 0, 0, np.hypot(W[:, 0], W[:, 2]).mean()])
    cx, cz, tx, tz, r = f.x
    d = np.array([tx, 1.0, tz]) / np.linalg.norm([tx, 1.0, tz])
    y = np.array([0.0, 1.0, 0.0])                                   # rotate d onto y (Rodrigues)
    v, c = np.cross(d, y), d @ y
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c)
    info = {"description": "Drum frame: p_drum = rotation_matrix @ (p_level - axis_point). Fitted to the "
                           "drum wall (an exact cylinder in the scan) by stage2_mockup/hardware/scan_surface.py.",
            "wall_object": name, "axis_point": [float(cx), 0.0, float(cz)], "axis_direction": d.tolist(),
            "tilt_deg": float(np.degrees(np.arccos(c))), "wall_radius_mm": float(r),
            "fit_rms_mm": float(np.sqrt(np.mean(f.fun ** 2))), "rotation_matrix": R.tolist()}
    return R, np.array([cx, 0.0, cz]), info


def playing_surface(V, objs):
    """Vertices of the playing surface, and a report of what was kept and dropped."""
    keep, report = [], {"kept": [], "dropped": []}
    for name, o in objs.items():
        if not o["faces"]:
            continue
        vi = np.unique(np.concatenate([np.array(f) for f in o["faces"]]))
        r = np.hypot(V[vi, 0], V[vi, 2])
        if o["mtl"] in KEEP and r.max() <= RIM_R + 12:
            keep.append(vi)
            report["kept"].append(name)
        else:
            report["dropped"].append(f"{name} ({o['mtl']})")
    vi = np.unique(np.concatenate(keep))
    P = V[vi]
    return P[np.hypot(P[:, 0], P[:, 2]) <= RIM_R + 12], report


def height_field(P):
    """Top surface on a 1 mm grid: highest point per 1 mm cell, then linear interpolation."""
    k = np.round(P[:, [0, 2]] / GRID).astype(int)
    order = np.lexsort((-P[:, 1], k[:, 1], k[:, 0]))
    ks = k[order]
    first = np.r_[True, np.any(ks[1:] != ks[:-1], axis=1)]
    top = P[order[first]]
    interp = LinearNDInterpolator(top[:, [0, 2]], top[:, 1])
    x = np.arange(-RIM_R, RIM_R + GRID, GRID)
    z = np.arange(-RIM_R, RIM_R + GRID, GRID)
    X, Z = np.meshgrid(x, z)
    Y = interp(X, Z)
    Y[np.hypot(X, Z) > RIM_R] = np.nan
    return x, z, Y.astype(np.float32)


def tile_check(x, z, Y, tiles):
    """Per tile: tilt of the best-fit plane and the curve above it (P2-P98 range)."""
    X, Z = np.meshgrid(x, z)
    ok = ~np.isnan(Y)
    rows = []
    for t in tiles:
        m = ok & contains_xy(Polygon(t["polygon"]), X, Z)
        A = np.c_[X[m], Z[m], np.ones(m.sum())]
        c, *_ = np.linalg.lstsq(A, Y[m], rcond=None)
        res = Y[m] - A @ c
        p2, p98 = np.percentile(res, [2, 98])
        rows.append((t["pad"], np.degrees(np.arctan(np.hypot(c[0], c[1]))), p98 - p2, res.max() - res.min(),
                     m.sum() / Polygon(t["polygon"]).area))
    return rows


def main():
    if not os.path.exists(SCAN):
        sys.exit(f"scan not found: {SCAN}\ncopy 'Tenor Pan only.obj' there (it is gitignored)")
    V, objs = read_obj(SCAN)
    V = level(V)
    R, t, info = fit_drum_axis(V, objs)
    json.dump(info, open(os.path.join(S3, "drum_axis.json"), "w"), indent=1)
    print(f"drum axis: tilt {info['tilt_deg']:.2f}° off the level frame, centre offset "
          f"({t[0]:.1f}, {t[2]:.1f}) mm, wall radius {info['wall_radius_mm']:.1f} mm, fit rms {info['fit_rms_mm']:.3f} mm "
          f"-> stage3_printed_pan/data/drum_axis.json")
    V = (V - t) @ R.T                                               # into the drum frame
    P, report = playing_surface(V, objs)
    print(f"kept {len(report['kept'])} objects ({len(P)} vertices); dropped: {', '.join(report['dropped'])}")
    x, z, Y = height_field(P)
    np.savez_compressed(os.path.join(HERE, "surface.npz"), x=x.astype(np.float32), z=z.astype(np.float32), y=Y)
    print(f"surface.npz: {len(x)} x {len(z)} grid, y {np.nanmin(Y):.1f} .. {np.nanmax(Y):.1f} mm")

    tiles = json.load(open(os.path.join(HERE, "tiles.json")))
    rows = tile_check(x, z, Y, tiles)
    print(f"{'pad':4s} {'tilt':>6s} {'curve P2-98':>11s} {'full':>6s} {'covered':>8s}")
    for pad, tilt, rng, full, cov in rows:
        print(f"{pad:4s} {tilt:5.1f}° {rng:9.1f} mm {full:5.1f} {100 * cov:6.0f}%")

    fig, axs = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1.1, 1]})
    im = axs[0].imshow(Y, origin="lower", extent=[x[0], x[-1], z[0], z[-1]], cmap="viridis")
    for t in tiles:
        axs[0].plot(*Polygon(t["polygon"]).exterior.xy, color="w", lw=0.6)
        axs[0].text(*t["piezo"], t["pad"], color="w", fontsize=6.5, ha="center", va="center")
    fig.colorbar(im, ax=axs[0], label="height y (mm)", shrink=0.8)
    axs[0].set_title("Playing surface from the scan (sticks, stand and wall removed), drum frame (wall vertical)", fontsize=10)
    axs[0].set_aspect("equal")
    names = [r[0] for r in rows]
    cols = ["#c53030" if n[0] == "O" else "#2b6cb0" if n[0] == "C" else "#2f855a" for n in names]
    axs[1].bar(range(len(rows)), [r[2] for r in rows], color=cols)
    ax2 = axs[1].twinx()
    ax2.plot(range(len(rows)), [r[1] for r in rows], "k.-", lw=0.8)
    ax2.set_ylabel("tilt of the pad's best-fit plane (°, dots)")
    axs[1].set_xticks(range(len(rows)))
    axs[1].set_xticklabels(names, rotation=90, fontsize=8)
    axs[1].set_ylabel("curve above the plane, P2-P98 (mm, bars)")
    axs[1].set_title("Per pad: the skin's top carries the curve; the frame takes the tilt", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "surface.png"), dpi=120)


if __name__ == "__main__":
    main()
