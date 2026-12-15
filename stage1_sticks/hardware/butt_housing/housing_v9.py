#!/usr/bin/env python3
"""Stick butt-end housing v9 (14 Dec 2026): SHORT oval cradle + split SLEEVE over the battery slit.

Owner, 14 Dec: make the end piece as short as the XIAO allows (it pokes out sideways anyway);
the battery is slightly wider than the 12.7 mm stick, so a plastic sleeve, integrated with the
end piece, covers it; fix it to the stick with a small pin.

Changes from v8 (oval, cap, tether, magnets, bulkhead, switch: all as v8, imported from it):
  * No tenon. The oval body ends 0.5 mm in front of the board (z = 23.2, v8: 31.4 + 12 tenon);
    the stick's end face stops there. A 45 deg step takes the oval down to a round sleeve.
  * The sleeve (14.7 OD, 0.9 wall, 12.9 bore) runs on over the stick to past the slit and tapers
    to a thin lip. It is split like the housing, on the board's plane: part 1 is the lower half
    (cradle + lower sleeve), part 2 the upper (cover + upper sleeve). The cover now drops
    straight down: no 45 deg joint, pins or joint magnets.
  * Held by ONE 1.75 mm filament pin, square to the board, through both halves and the wood
    just past the slit, and at the rear by the cap's skirt. No glue: it comes apart.
  * Inside the sleeve a pocket clears the battery where it stands proud of the stick (BATT).
  * Stick: the end hole only carries the leads, so it is 5.5 mm (the cross-hole bit), 9 mm deep;
    cross holes at 8 and 48 mm from the stick's end (v8: 15, 55); pin hole 2.0 mm at 54.

Print both halves standing on the rear face (as v7/v8), cap flat end down, tether flat.
Usage: python housing_v9.py
"""
import os

import numpy as np
import trimesh
from manifold3d import Manifold

import housing_v8 as v8
from housing_v8 import (A, BULK, MAG_P1, MAG_P2, PCB_BOT, PCB_L, POCKET_W, RAIL, SPLIT, TG_D, TG_W,
                        TG_Z0, USB_OVER, WALL, box, circle, cyl, loft, mag_pockets, oval, slab,
                        usb_switch_cuts)

HERE = os.path.dirname(os.path.abspath(__file__))

Z_BE = USB_OVER + PCB_L + 0.25    # 22.73: board pocket ends
Z_ST = Z_BE + 0.5                 # 23.23: the stick's end face
CH_R = 6.45                       # sleeve bore radius (stick 6.35 + 0.1)
SLV_R = 7.35                      # sleeve outside radius (0.9 wall)
STEP = A - SLV_R                  # 45 deg step from the oval to the sleeve
LIP_R = CH_R + 0.35               # the sleeve's front lip

# along the stick, from its end face (s = z - Z_ST)
SLIT = 5.5                        # slit width = cross-hole bit
END_HOLE, END_DEPTH = 5.5, 9.0    # leads only; reaches the first cross hole
X1, X2 = 8.0, 48.0                # cross-hole centres
PIN_S, PIN_D = 54.0, 1.95         # 1.75 mm filament pin (2.0 mm hole in the wood)
SLV_S = 57.0                      # sleeve full thickness to here
LIP_S = 61.0                      # then tapers to the lip
BATT = (13.0, 4.8, 38.8)          # battery width (x), thickness (y), length: MEASURE and edit
BATT_CL = 0.2                     # clearance round it in the sleeve's pocket


def outer_body():
    st = [(0, oval(v8.SPIG_IN)), (v8.SPIG_L, oval(v8.SPIG_IN)), (v8.SPIG_L + v8.CHAMF, oval()),
          (TG_Z0, oval()), (TG_Z0 + TG_D, oval(TG_D)), (TG_Z0 + TG_W - TG_D, oval(TG_D)),
          (TG_Z0 + TG_W, oval()), (Z_ST, oval()), (Z_ST + STEP, circle(SLV_R)),
          (Z_ST + SLV_S, circle(SLV_R)), (Z_ST + LIP_S, circle(LIP_R))]
    return loft(st)


def common_cuts():
    """Cuts shared by both halves: stick bore, battery pocket, USB-C, switch, board windows, pin."""
    bore = cyl(CH_R, Z_ST, Z_ST + LIP_S + 1)
    bw, bt = BATT[0] / 2 + BATT_CL, BATT[1] / 2 + BATT_CL
    pocket = box(-bw, bw, -bt, bt, Z_ST + X1 - SLIT / 2, Z_ST + X2 + SLIT / 2)
    win = (box(POCKET_W / 2 - 0.05, 20, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE + 0.1)
           + box(-20, -(POCKET_W / 2 - 0.05), PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE + 0.1))
    pin = Manifold.cylinder(30, PIN_D / 2, PIN_D / 2, 48).rotate((90, 0, 0)).translate((0, 15, Z_ST + PIN_S))
    return bore + pocket + win + pin + usb_switch_cuts()


def inner_loft():
    """The inside of the oval, closing at 45 deg onto the stick bore just past the stick's end."""
    return Manifold.batch_hull([oval(WALL).extrude(Z_ST - BULK).translate((0, 0, BULK)),
                                slab(circle(CH_R), Z_ST + (A - WALL - CH_R))])


def part1():
    xr = POCKET_W / 2 - RAIL
    cavity = inner_loft() ^ box(-xr, xr, -20, PCB_BOT + 0.01, BULK, 80)
    xin = 6.2                     # board pocket narrows at 45 deg to inside the stick bore
    pcb = Manifold.batch_hull([box(-POCKET_W / 2, POCKET_W / 2, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE),
                               box(-xin, xin, PCB_BOT, SPLIT + 0.01, Z_BE + POCKET_W / 2 - xin, Z_BE + POCKET_W / 2 - xin + 0.01)])
    upper = box(-20, 20, SPLIT, 20, -1, 100)
    return outer_body() - common_cuts() - cavity - pcb - upper - mag_pockets(MAG_P1)


def part2():
    keep_wall = cyl(30, TG_Z0 + TG_W + 0.4, 100) + oval(TG_D + 0.8).extrude(100)
    hollow = inner_loft() ^ box(-20, 20, SPLIT - 0.01, 20, 0, 100) ^ keep_wall
    upper = box(-20, 20, SPLIT, 20, -1, 100)
    return (outer_body() ^ upper) - common_cuts() - hollow - mag_pockets(MAG_P2)


# ---------------------------------------------------------------- stick (drawing; the jig cuts it)
def stick(length=80.0):
    s = cyl(v8.WOOD_R, Z_ST, Z_ST + length)
    s -= cyl(END_HOLE / 2, Z_ST - 1, Z_ST + END_DEPTH)
    slot = Manifold.batch_hull([Manifold.cylinder(30, SLIT / 2, SLIT / 2, 64).rotate((0, 90, 0))
                                .translate((-15, 0, Z_ST + zc)) for zc in (X1, X2)])
    pin = Manifold.cylinder(30, 1.0, 1.0, 32).rotate((90, 0, 0)).translate((0, 15, Z_ST + PIN_S))
    return s - slot - pin


def battery():
    z = Z_ST + X1 - 1.0
    return box(-BATT[0] / 2, BATT[0] / 2, -BATT[1] / 2, BATT[1] / 2, z, z + BATT[2])


def pin():
    return Manifold.cylinder(2 * SLV_R, 0.875, 0.875, 32).rotate((90, 0, 0)).translate((0, SLV_R, Z_ST + PIN_S))


# ---------------------------------------------------------------- output
def draw(parts, zs, fname, tag="v9"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    def patch(ax, polys, col):
        if not polys:
            return
        verts = np.concatenate([np.vstack([p, p[:1]]) for p in polys])
        codes = np.concatenate([[Path.MOVETO] + [Path.LINETO] * (len(p) - 1) + [Path.CLOSEPOLY] for p in polys])
        ax.add_patch(PathPatch(Path(verts, codes), fc=col, ec="k", lw=0.4, alpha=0.9))

    fig = plt.figure(figsize=(15, 9))
    for row, (plane, label) in enumerate((((0, 90, 0), "x = 0: board and stick edge on"),
                                          (None, "y = 0: looking down on the board"))):
        ax = fig.add_axes([0.04, 0.69 - row * 0.29, 0.92, 0.27])
        for _, m, col in parts:
            if plane:                       # x = 0: polygons come out in (z, y)
                polys = m.rotate((0, 90, 0)).slice(0.0).to_polygons()
            else:                           # y = 0: (x, -z) -> plot (z, x)
                polys = [np.c_[-p[:, 1], p[:, 0]] for p in m.rotate((90, 0, 0)).slice(0.0).to_polygons()]
            patch(ax, polys, col)
        for z in zs:
            ax.axvline(z, color="r", lw=0.6, ls="--")
        ax.set_xlim(-6, Z_ST + 82); ax.set_ylim(-11, 11); ax.set_aspect("equal")
        ax.set_title(f"{tag} section on {label}", fontsize=10)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for _, _, c in parts], [n for n, _, _ in parts],
              loc="lower right", fontsize=8, ncol=4)
    for i, z in enumerate(zs):
        a2 = fig.add_axes([0.04 + i * 0.19, 0.03, 0.17, 0.32])
        for _, m, col in parts:
            patch(a2, m.slice(z).to_polygons(), col)
        a2.set_xlim(-10.5, 10.5); a2.set_ylim(-9, 9); a2.set_aspect("equal")
        a2.set_title(f"z = {z:.1f}", fontsize=9); a2.tick_params(labelsize=7)
    fig.savefig(os.path.join(HERE, fname), dpi=120)
    print(fname)


if __name__ == "__main__":
    p1, p2 = part1(), part2()
    for m, n in ((p1, "housing_v9_part1.stl"), (p2, "housing_v9_part2.stl"),
                 (v8.part3(), "housing_v9_part3.stl"), (v8.part4(), "housing_v9_part4.stl")):
        v8.save(m, n)
    cap = v8.cap_world()
    print("overlaps (mm3): part1/part2 %.3f, with the cap %.3f, %.3f; stick in the housing %.3f, battery %.3f"
          % ((p1 ^ p2).volume(), (p1 ^ cap).volume(), (p2 ^ cap).volume(),
             ((p1 + p2) ^ stick()).volume(), ((p1 + p2) ^ battery()).volume()))
    print(f"oval body {Z_ST:.1f} mm long (v8 {v8.Z_SH1:.1f} + {v8.TENON_L:.0f} tenon); overall {Z_ST + LIP_S:.1f} + cap {v8.CAP_T}")
    draw([("part 1", p1, "dimgray"), ("cover", p2, "lightsteelblue"), ("cap", cap, "steelblue"),
          ("board", v8.board(), "forestgreen"), ("switch", v8.switch(), "gold"),
          ("stick", stick(), "burlywood"), ("battery", battery(), "royalblue"), ("pin", pin(), "red")],
         [0.5, 12.0, Z_ST + 3, Z_ST + 30, Z_ST + PIN_S], "housing_v9_sections.png")
