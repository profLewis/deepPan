#!/usr/bin/env python3
"""Close-up section through the piezo of a few pads: skin with the glued-in disc, tile under it.
Writes renders/piezo_pocket.png.   Usage: python piezo_section.py [O0 C0 I3]"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiles as MT  # noqa: E402
from surface_cells import Surface  # noqa: E402


def section(mesh, origin, normal):
    s = mesh.section(plane_origin=origin, plane_normal=normal)
    return [] if s is None else s.discrete


def main():
    pads = sys.argv[1:] or ["O0", "C0", "I3"]
    tiles = {t["pad"]: t for t in json.load(open(os.path.join(HERE, "tiles3d.json")))}
    sizes = MT.disc_sizes()
    surf = Surface()
    fig, axs = plt.subplots(len(pads), 1, figsize=(12, 3.4 * len(pads)))
    for ax, pad in zip(np.atleast_1d(axs), pads):
        t = tiles[pad]
        L = MT.plan_tile(t, sizes)
        tile = MT.to_trimesh(MT.build_tile(t, L))
        skin_m, _, _ = MT.build_skin3d(t, L, surf)
        skin = MT.to_trimesh(skin_m)
        pz = np.asarray(L["pz"])
        H = L["H"]
        # cut along e1 (radial) through the piezo: plane normal = e2
        o = np.array([pz[0], pz[1], 0.0])
        for mesh, col, dz in ((skin, "#c53030" if t["ring"] == "outer" else "#2b6cb0" if t["ring"] == "central" else "#2f855a", 0.0),
                              (tile, "#b8a98a", -H)):
            for poly in section(mesh, o, [0, 1, 0]):
                ax.fill(poly[:, 0] - pz[0], poly[:, 2] + dz, fc=col, ec="#222", lw=0.5, alpha=0.9)
        depth, cover = L["piezo_pocket"]
        d = L["disc_d"]
        import carrier as CR
        seat_h = -(H + CR.TPU_T)
        r_p, h0, h1 = CR.post_dims(L, seat_h)
        ax.add_patch(plt.Rectangle((-r_p, h0), 2 * r_p, h1 - h0, fc="#7a5ea8", ec="#3d2a63", lw=0.6, zorder=3))
        if not L["under"]:
            ax.add_patch(plt.Rectangle((-60, seat_h), 120, CR.TPU_T, fc="#7a5ea8", ec="none", alpha=0.8, zorder=1))
            ax.add_patch(plt.Rectangle((-60, seat_h - 6), 120, 6, fc="#6b7280", ec="none", alpha=0.8, zorder=1))
        ax.annotate("TPU post: pushes the disc\ninto the skin (0.5 mm squeeze)" if not L["under"] else
                    "loose TPU puck in the tile's\npiezo pocket", xy=(r_p, (h0 + h1) / 2), xytext=(-58, h0 + 1),
                    fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7), color="#3d2a63")
        ax.add_patch(plt.Rectangle((-d / 2, depth - MT.PIEZO_T), d, MT.PIEZO_T, fc="#c9a227", ec="#7a5a00", lw=0.6, zorder=5))
        ax.annotate(f"piezo, glued brass side up\n{cover:.1f} mm of skin above it",
                    xy=(0, depth), xytext=(d / 2 + 8, depth + 6), fontsize=8.5,
                    arrowprops=dict(arrowstyle="->", lw=0.7))
        ax.axhline(0, color="#777", lw=0.5, ls=":")
        ax.set_aspect("equal")
        ax.set_xlim(-60, 60)
        ax.set_ylim(-H - 12, 18)
        ax.grid(alpha=0.2)
        ax.set_title(f"{pad}: section through the piezo, outward to the right. Skin above the dotted line, tile below; "
                     f"pocket {depth:.1f} mm deep.", fontsize=9.5, loc="left")
        ax.set_xlabel("mm along the pad (radial)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "piezo_pocket.png"), dpi=130)
    print("wrote renders/piezo_pocket.png")


if __name__ == "__main__":
    main()
