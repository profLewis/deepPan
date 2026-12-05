#!/usr/bin/env python3
"""Two ways to hold the pads up, drawn to scale on a radial section through O0 (from the
pan centre out to the rim), with the real scanned surface. Writes renders/support_options.png.

  A  ribs + TPU pads (PLAN.md as of 4 Dec): one flat tile per pad, carried at a few points
     on radial ribs. Skin = flat underside under a curved top: up to ~15 mm on the outer ring.
  B  solid printed bowl: a continuous carrier with a flat seat per tile facet, a full-area
     TPU layer, and the outer pads' tiles in 2 flat facets so the skin stays thin.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from surface_cells import Surface  # noqa: E402

SKIN_MIN = 3.0      # magnet pocket 2.1 + cover
MAG = (6.0, 2.1)
TILE_H = 6.0
TPU = 2.0
GAP = 2.0
CARRIER = 8.0
C = dict(skin_o="#c53030", skin_c="#2b6cb0", skin_i="#2f855a", tile="#b8a98a", tpu="#7a5ea8",
         rib="#9aa3ad", carrier="#6b7280", piezo="#c9a227", mag="#333333")


def profile(surf, d, r):
    P = np.outer(r, d)
    return surf.y(P[:, 0], P[:, 2])


def facet(r, y, r0, r1):
    """Best-fit line over [r0, r1]; returns unit direction t, normal n (up), a point p0 on the
    skin's flat underside (SKIN_MIN below the surface at its closest), and the surface points."""
    m = (r >= r0) & (r <= r1)
    R, Y = r[m], y[m]
    a, b = np.polyfit(R, Y, 1)
    t = np.array([1.0, a]) / np.hypot(1, a)
    n = np.array([-t[1], t[0]])
    S = np.c_[R, Y]
    p = np.array([R[0], a * R[0] + b])
    h = (S - p) @ n                                   # height of the surface above the line
    p0 = p + (h.min() - SKIN_MIN) * n
    return t, n, p0, S


def on_line(t, n, p0, S):
    """Project surface points S onto the underside line: their feet."""
    s = (S - p0) @ t
    return p0 + np.outer(s, t), (S - p0) @ n


def band(ax, t, n, p0, s0, s1, z0, z1, **kw):
    q = [p0 + s0 * t + z0 * n, p0 + s1 * t + z0 * n, p0 + s1 * t + z1 * n, p0 + s0 * t + z1 * n]
    ax.add_patch(MPoly(q, closed=True, **kw))


def draw_pad(ax, r, y, segs, col, piezo_r=None, facets=1, label=None, tile=True):
    """One pad = len(segs) facets. Draws skin, tile(s), magnets; returns the facet geometry."""
    out = []
    for k, (r0, r1) in enumerate(segs):
        t, n, p0, S = facet(r, y, r0, r1)
        foot, h = on_line(t, n, p0, S)
        sk = np.vstack([S, foot[::-1]])
        ax.add_patch(MPoly(sk, closed=True, fc=col, ec="#222", lw=0.6, alpha=0.9))
        s0, s1 = (foot[0] - p0) @ t, (foot[-1] - p0) @ t
        if tile:
            band(ax, t, n, p0, s0, s1, -TILE_H, 0, fc=C["tile"], ec="#222", lw=0.6)
            # circuit cavity hint (open below) in the facet holding the piezo
        for sm in (s0 + 5, s1 - 5):
            band(ax, t, n, p0, sm - MAG[0] / 2, sm + MAG[0] / 2, 0, MAG[1], fc=C["mag"], ec="none")
            band(ax, t, n, p0, sm - MAG[0] / 2, sm + MAG[0] / 2, -MAG[1], 0, fc=C["mag"], ec="none")
        if piezo_r is not None and r0 <= piezo_r <= r1:
            sp = ((np.array([piezo_r, np.interp(piezo_r, r, y)]) - p0) @ t)
            # the disc, drawn thicker than life (0.5 mm) so it shows; the circuit cavity is beside it,
            # round the ring, so out of this cut
            band(ax, t, n, p0, sp - 13.5, sp + 13.5, -1.5, 0, fc=C["piezo"], ec="#7a5a00", lw=0.5, zorder=4)
        out.append((t, n, p0, s0, s1, h.min(), h.max()))
    if label:
        q = out[0][2] + ((out[0][3] + out[-1][4]) / 2 if len(out) == 1 else out[0][4]) * out[0][0] + 22 * out[0][1]
        ax.text(*q, label, ha="center", fontsize=8.5, fontweight="bold")
    return out


def main():
    surf = Surface()
    tiles = {t["pad"]: t for t in json.load(open(os.path.join(HERE, "tiles3d.json")))}
    O = np.asarray(tiles["O0"]["frame"]["origin"])
    d = np.array([O[0], 0, O[2]])
    d /= np.linalg.norm(d)
    r = np.linspace(0, 236, 2361)
    y = profile(surf, d, r)
    # pad extents along this line, from the section of the real tiles: I0 | C0 | O0
    I0 = (2.0, 42.0)
    C0 = (44.0, 136.0)
    O0 = (138.0, 236.0)
    pz = {"O0": 196.0, "C0": 85.0, "I0": 20.0}

    fig, axs = plt.subplots(2, 1, figsize=(15, 10.5))
    for ax, opt in zip(axs, "AB"):
        ax.plot(r, y, color="k", lw=0.6, ls="--", zorder=5)
        ax.text(0, y[0] + 6, "pan centre", fontsize=8, ha="left")
        if opt == "A":
            fo = draw_pad(ax, r, y, [O0], C["skin_o"], pz["O0"], label="O0")
            fc = draw_pad(ax, r, y, [C0], C["skin_c"], pz["C0"], label="C0")
            fi = draw_pad(ax, r, y, [I0], C["skin_i"], None, label="I0")
            # ribs: a flat plate behind the section, top edge stepped to the tiles; TPU pads at 2 points per tile
            rib = []
            for (t, n, p0, s0, s1, *_ ) in fi + fc + fo:
                for s in (s0 + 12, s1 - 12):
                    q = p0 + s * t - TILE_H * n
                    band(ax, t, n, p0, s - 5, s + 5, -TILE_H - TPU, -TILE_H, fc=C["tpu"], ec="none")
                    rib.append(q - TPU * n)
            rib = np.array(rib)
            base = -95.0
            poly = np.vstack([[rib[0][0], base], rib, [240, rib[-1][1]], [240, base]])
            ax.add_patch(MPoly(poly, closed=True, fc=C["rib"], ec="#555", lw=0.6, alpha=0.35, zorder=0))
            ax.text(120, -80, "radial rib (a flat plate, seen side-on behind the cut)\n"
                    "touches each tile only at the purple TPU pads", ha="center", fontsize=8.5, color="#333")
            thick = (fo[0][6] - fo[0][5]) + SKIN_MIN
            ax.set_title(f"A.  Ribs and TPU pads (current plan).  One flat tile per pad, held at a few points; "
                         f"the space under the tiles is open.\n     Outer skin: one flat underside under a curved top, "
                         f"{SKIN_MIN:.0f}-{thick:.0f} mm thick.", fontsize=10.5, loc="left")
        else:
            # outer pad in 2 facets, split away from the piezo
            split = 168.0
            fo = draw_pad(ax, r, y, [(O0[0], split - GAP / 2), (split + GAP / 2, O0[1])], C["skin_o"], pz["O0"], label="O0  (2 facets)")
            fc = draw_pad(ax, r, y, [C0], C["skin_c"], pz["C0"], label="C0")
            fi = draw_pad(ax, r, y, [I0], C["skin_i"], None, label="I0")
            # full TPU layer and a continuous carrier with a flat seat under every facet
            seats = []
            for (t, n, p0, s0, s1, *_ ) in fi + fc + fo:
                band(ax, t, n, p0, s0, s1, -TILE_H - TPU, -TILE_H, fc=C["tpu"], ec="none")
                seats += [p0 + s0 * t - (TILE_H + TPU) * n, p0 + s1 * t - (TILE_H + TPU) * n]
            seats = np.array(seats)
            lower = seats - np.array([0, CARRIER])
            poly = np.vstack([seats, [[245, seats[-1][1]], [245, lower[-1][1] - 4]], lower[::-1]])
            ax.add_patch(MPoly(poly, closed=True, fc=C["carrier"], ec="#222", lw=0.6, alpha=0.85, zorder=0))
            ax.text(120, -78, "printed bowl (carrier): one continuous shell, a flat seat for every tile;\n"
                    "purple = full-area soft TPU under every tile. Circuit lids reached through holes in the shell.",
                    ha="center", fontsize=8.5, color="#333")
            thick = max(f[6] - f[5] for f in fo) + SKIN_MIN
            ax.set_title(f"B.  Solid printed bowl.  Every point of every pad is backed; pads still don't touch.\n"
                         f"     Outer tile in 2 flat facets (hinge-free: 2 plates), so the outer skin is "
                         f"{SKIN_MIN:.0f}-{thick:.0f} mm thick.", fontsize=10.5, loc="left")
        ax.set_aspect("equal")
        ax.set_xlim(-5, 250)
        ax.set_ylim(-100, 55)
        ax.grid(alpha=0.2)
        ax.set_xlabel("mm out from the pan centre, through pad O0")
        ax.set_ylabel("height (mm)")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(fc=C["skin_o"], label="skin (PLA), what you hit"), Patch(fc=C["tile"], label="tile (ePLA-LW)"),
                           Patch(fc=C["piezo"], label="piezo disc"), Patch(fc=C["mag"], label="magnets (3 mm skin minimum)"),
                           Patch(fc=C["tpu"], label="TPU (soft, isolates pads)"), Patch(fc="white", ec="#222", label="gap between pads")],
                  loc="upper center", fontsize=8, ncol=3)
    fig.suptitle("How the pads are held up: section through the pan centre and pad O0, to scale. "
                 "Dashed: the scanned playing surface.", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "support_options.png"), dpi=125)
    print("wrote renders/support_options.png")


if __name__ == "__main__":
    main()
