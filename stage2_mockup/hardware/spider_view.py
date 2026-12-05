#!/usr/bin/env python3
"""Concept: the bowl from below with (left) splice plates and pins at every joint, and (right) a
spider frame instead: radial ribs along the outer pieces' joints and 2 rings, screwed into each
piece it crosses. Writes renders/bowl_joining.png and prints the counts."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carrier as CR  # noqa: E402
import bowl_joints as BJ  # noqa: E402

RIB_W = 14.0
RINGS = (95.0, 175.0)
RING_W = 14.0


def main():
    cells = CR.plan_cells()
    tiles = {t["pad"]: t for t in json.load(open(os.path.join(HERE, "tiles3d.json")))}
    J = BJ.joints(cells)
    n_plate = sum(max(1, int(round(ln.length / BJ.PLATE_EVERY))) for _, _, ln in J if True)
    n_pin = sum(1 if ln.length < BJ.SHORT else BJ.PIN_N for _, _, ln in J)
    # spider: radial ribs along the joints between outer pieces, from the hub ring to the ledge
    radial = [ln for p, q, ln in J if p[0] == "O" and q[0] == "O"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 8.2))
    col = {"O": "#f3e3d3", "C": "#dcefdc", "I": "#dbe4f7"}
    for ax in axs:
        for p, c in cells.items():
            x, y = c.exterior.xy
            ax.fill(x, [-v for v in y], color=col[p[0]], ec="#777", lw=0.6)
            ax.text(c.centroid.x, -c.centroid.y, p, ha="center", va="center", fontsize=7, color="#555")
        ax.add_patch(plt.Circle((0, 0), 249.7, fill=False, ec="#444", lw=2))
        ax.add_patch(plt.Circle((0, 0), 237.0, fill=False, ec="#999", lw=6, alpha=0.4))
        ax.set_aspect("equal"); ax.set_xlim(-260, 260); ax.set_ylim(-260, 260); ax.set_xticks([]); ax.set_yticks([])
    # left: plates and pins
    ax = axs[0]
    for p, q, ln in J:
        L = ln.length
        for k in range(max(1, int(round(L / BJ.PLATE_EVERY)))):
            pt = ln.interpolate(L * (k + 1) / (max(1, int(round(L / BJ.PLATE_EVERY))) + 1))
            ax.add_patch(plt.Rectangle((pt.x - 6, pt.y - 6), 12, 12, color="#2563eb"))
        for k in range(1 if L < BJ.SHORT else BJ.PIN_N):
            pt = ln.interpolate(L * (k + 0.5) / (1 if L < BJ.SHORT else BJ.PIN_N))
            ax.plot(pt.x, pt.y, "o", color="#dc2626", ms=4)
    ax.set_title(f"A. Splice plates and pins at every joint: {len(J)} joints,\n"
                 f"{n_plate} plates (blue, {4 * n_plate} M3 screws + inserts), {n_pin} pins 3 x 12 (red)", fontsize=10, loc="left")
    # right: spider
    ax = axs[1]
    for ln in radial:
        x, y = ln.xy
        ax.plot(x, y, color="#2563eb", lw=RIB_W * 0.55, solid_capstyle="butt", alpha=0.85)
    for r in RINGS:
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ec="#2563eb", lw=RING_W * 0.55, alpha=0.85))
    ax.add_patch(plt.Circle((0, 0), 40, color="#374151"))
    ax.text(0, 0, "hub", color="w", ha="center", va="center", fontsize=8)
    n_screw = 0
    for p, c in cells.items():          # 2 screws per piece into the frame where it crosses
        hit = [ln for ln in radial if c.buffer(1).intersects(LineString([(x, -y) for x, y in ln.coords]))]
        ring_hit = any(c.exterior.distance(Point(0, 0)) < r < Point(0, 0).hausdorff_distance(c.exterior) for r in RINGS)
        n_screw += 2 * (len(hit) > 0 or ring_hit)
    ax.set_title(f"B. Spider frame: {len(radial)} radial ribs + {len(RINGS)} rings (blue), printed in ~{2 * len(radial) + 2 * 8} parts,\n"
                 f"screwed up into every piece it crosses; plus pins and epoxy at each joint", fontsize=10, loc="left")
    fig.suptitle("The bowl from below: two ways to hold the 29 bowl pieces together", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "bowl_joining.png"), dpi=110)
    print(f"joints {len(J)}, plates {n_plate}, pins {n_pin}, radial ribs {len(radial)}")


if __name__ == "__main__":
    main()
