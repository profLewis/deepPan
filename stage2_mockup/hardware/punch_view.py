#!/usr/bin/env python3
"""Where the punch marks go: the dents along the scan's grooves (groove_lines.py) over the pad
outlines, seen from above, whole pan and a close-up. Writes renders/punch_marks.png.
Usage: python punch_view.py"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiles as MT  # noqa: E402
import groove_lines as GL  # noqa: E402
from surface_cells import to_world  # noqa: E402

RING_C = {"outer": "#c2410c", "central": "#15803d", "inner": "#1d4ed8"}


def main():
    tiles = json.load(open(os.path.join(HERE, "tiles3d.json")))
    sizes = MT.disc_sizes()
    pts = GL.load()
    fig, axs = plt.subplots(1, 2, figsize=(16, 8.4))
    for ax, lim in zip(axs, [(-245, 245, -245, 245), (-20, 130, -80, 70)]):
        for t in tiles:
            L = MT.plan_tile(t, sizes)
            c = np.asarray(L["cell"].exterior.coords)
            W = to_world(t["frame"], c[:, 0], c[:, 1], np.zeros(len(c)))
            ax.fill(W[:, 0], W[:, 2], color=RING_C[t["ring"]], alpha=0.10, lw=0)
            ax.plot(W[:, 0], W[:, 2], color=RING_C[t["ring"]], lw=0.7)
            if lim[1] - lim[0] < 300:
                o = to_world(t["frame"], [0], [0], [0])[0]
                ax.text(o[0], o[2], t["pad"], ha="center", va="center", fontsize=9)
        for p in pts:
            ax.add_patch(Circle((p["x"], p["z"]), p["r"], facecolor="#555", edgecolor="none", alpha=0.75))
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    axs[0].set_title(f"{len(pts)} punch marks along the scan's grooves, over the pad outlines (from above)",
                     fontsize=10, loc="left")
    axs[1].set_title("close-up", fontsize=10, loc="left")
    fig.suptitle(f"Punch marks: {GL.PUNCH_D:.0f} mm dents, {GL.PUNCH_DEPTH} mm deep, every {GL.PUNCH_PITCH} mm "
                 "along each groove (jittered so it looks hand-punched)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "punch_marks.png"), dpi=120)
    print("wrote renders/punch_marks.png")


if __name__ == "__main__":
    main()
