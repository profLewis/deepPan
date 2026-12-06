#!/usr/bin/env python3
"""Stick cap v3 (6 Dec): a ROUND butt end for a PP458 stick holding the XIAO nRF52840 Sense
and its LiPo, as close to the stick's own profile as the parts allow.

Owner, after printing v1: nothing hanging off the stick; the battery wires need a way in; the
board must go in fully; the cap sat off; and the finished stick should have a normal round
profile, the same diameter as the stick where possible (carving the wood is fine).

Limits: the XIAO is 17.8 mm wide, so the board section can't be under ~21 mm round; the
battery (12 x 6 mm) needs 13.4 mm across its diagonal, so its section is ~16 mm round. So
the profile, from the stick up (all round, one revolved shape):

    stick 12.7  ->  JOINT: flush with the stick (same 12.7 mm), a 6 mm hardwood dowel glued
                    into holes in both (drill the stick's end: the only carving)
                ->  BATTERY section, ~16 mm, tapering up from the joint
                ->  WIRE CHAMBER: battery leads, mated 1.25 mm plug pair, slide switch (its lever
                    out through a slot)
                ->  BOARD section, ~21 mm: the PCB stands along the axis, held between ribs on
                    the wall, on two ledges; the pigtail runs up its underside to BAT+/BAT-
                ->  END CAP: flat end with a big round edge, its ring in a counterbore (centres
                    itself, takes no room from the board); USB-C opening, LED hole

Everything goes in from the top: battery, then plug pair and switch, then the board.
Prints upright, joint end down, no supports. Measure the battery and edit BATT.
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

HERE = os.path.dirname(os.path.abspath(__file__))

STICK_D = 12.7
DOWEL = (6.0, 12.0)            # hardwood dowel: diameter, depth into the cap (and ~15 into the stick)
WALL = 1.2
BOARD = (17.8, 21.0, 1.2)      # XIAO: width (x), length (z), PCB thickness
USB_OVER = 1.2                 # USB-C shell past the PCB's end
BATT = (12.0, 36.0, 6.0)       # battery: width, length, thickness  (MEASURE)
CH_H = 9.0                     # wire chamber
SWITCH = (8.6, 3.8, 3.6)       # slide switch: length (z), width, height
LEVER = (4.0, 2.0)             # lever slot: travel, lever width
CLR = 0.3
CB = (0.6, 2.0)                # cap counterbore: width into the wall, depth
USB = (9.6, 3.6)
CAP_T = 1.6
SEG = 128


def dims():
    r_batt_in = np.hypot(BATT[0], BATT[2]) / 2 + CLR
    r_board_in = np.hypot(BOARD[0] / 2, BOARD[2] / 2) + CLR
    z_floor = DOWEL[1] + 1.0                       # solid below: the dowel's hole
    z_batt1 = z_floor + BATT[1] + CLR
    z_ch1 = z_batt1 + CH_H
    z_top = z_ch1 + BOARD[1] + USB_OVER + CLR
    return dict(r0=STICK_D / 2, rb=r_batt_in + WALL, rB=r_board_in + WALL,
                rb_in=r_batt_in, rB_in=r_board_in, z_floor=z_floor, z_batt1=z_batt1,
                z_ch1=z_ch1, z_board=z_ch1, z_top=z_top)


def ease(a, b, t):
    t = np.clip(t, 0, 1)
    return a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * t))


def r_out(z, d):
    """Outer radius along the axis: flush with the stick, easing out to the battery section,
    then to the board section across the chamber."""
    r = np.where(z < 14.0, ease(d["r0"], d["rb"], z / 14.0), d["rb"])
    t = (z - (d["z_batt1"] - 2.0)) / (CH_H + 2.0)
    return np.where(z > d["z_batt1"] - 2.0, ease(d["rb"], d["rB"], t), r)


def r_in(z, d):
    r = np.where(z < d["z_batt1"], d["rb_in"], d["rB_in"])
    t = (z - d["z_batt1"]) / CH_H
    return np.where(z > d["z_batt1"], ease(d["rb_in"], d["rB_in"], t), r)


def revolved(rz):
    """Solid of revolution from (r, z) points (closed down the axis)."""
    pts = [(0.0, rz[0][1])] + [(float(r), float(z)) for r, z in rz] + [(0.0, rz[-1][1])]
    return Manifold.revolve(CrossSection([pts]), SEG)


def build():
    d = dims()
    zt = d["z_top"]
    z = np.linspace(0, zt, 240)
    outer = revolved(list(zip(r_out(z, d), z)))
    zi = np.linspace(d["z_floor"], zt + 1, 200)
    cav = revolved(list(zip(np.minimum(r_in(zi, d), r_out(zi, d) - WALL), zi)))
    body = outer - cav
    body = body - Manifold.cylinder(DOWEL[1] + 0.01, DOWEL[0] / 2 + 0.1, DOWEL[0] / 2 + 0.1, 48).translate((0, 0, -0.01))
    # PCB: y in [-t/2, t/2] (components toward -y). Ribs either side of its edges, ledges under them.
    t = BOARD[2]
    for sx in (-1, 1):
        x0, x1 = 7.4, d["rB_in"] + 0.5
        lo, hi = (min(sx * x0, sx * x1), max(sx * x0, sx * x1))
        for y0, y1 in ((-t / 2 - CLR / 2 - 0.9, -t / 2 - CLR / 2), (t / 2 + CLR / 2, t / 2 + CLR / 2 + 0.9)):
            body = body + (Manifold.cube((hi - lo, y1 - y0, zt - d["z_board"] - CB[1]))
                           .translate((lo, y0, d["z_board"])) ^ outer)
        # ledge under the PCB edge, 45 deg underneath so it prints
        led = Manifold.batch_hull([Manifold.cube((hi - lo, 2.6, 0.01)).translate((lo, -1.3, d["z_board"] - 0.01)),
                                   Manifold.cube((0.01, 2.6, 0.01)).translate((sx * x1 if sx > 0 else lo, -1.3, d["z_board"] - (hi - lo)))])
        body = body + (led ^ outer)
    # counterbore for the cap's ring
    body = body - Manifold.cylinder(CB[1] + 1, d["rB_in"] + CB[0], d["rB_in"] + CB[0], SEG).translate((0, 0, zt - CB[1]))
    # switch lever slot (in the chamber, on +y side: the PCB's underside / wire side)
    zs = d["z_batt1"] + CH_H / 2
    body = body - Manifold.cube((LEVER[1], 20, SWITCH[0] - 2.0 + LEVER[0])).translate((-LEVER[1] / 2, 0, zs - (SWITCH[0] - 2 + LEVER[0]) / 2))
    # cap: flat end, big round edge, ring into the counterbore
    R, f = d["rB"], 3.0
    prof = [(R, 0.0)] + [(R - f + f * np.cos(a), CAP_T + 1.0 - f + f * np.sin(a)) for a in np.linspace(0, np.pi / 2, 16)]
    cap = revolved(prof).translate((0, 0, zt))
    ring = (Manifold.cylinder(CB[1] - 0.2, d["rB_in"] + CB[0] - 0.15, d["rB_in"] + CB[0] - 0.15, SEG)
            - Manifold.cylinder(CB[1], d["rB_in"] - 0.05, d["rB_in"] - 0.05, SEG).translate((0, 0, -0.1))).translate((0, 0, zt - CB[1] + 0.2))
    cap = cap + ring
    yu = -t / 2 - 1.6                                  # USB-C shell centre, on the components side
    cap = cap - Manifold.cube((USB[0], USB[1], 20), True).translate((0, yu, zt))
    cap = cap - Manifold.cylinder(20, 0.9, 0.9, 24).translate((6.0, -t / 2 - 1.0, zt - 5))
    return body, cap, d


def contents(d):
    t = BOARD[2]
    zb = d["z_board"]
    pcb = Manifold.cube((BOARD[0], t, BOARD[1])).translate((-BOARD[0] / 2, -t / 2, zb))
    shield = Manifold.cube((13, 2.4, 12)).translate((-6.5, -t / 2 - 2.4, zb + 2))
    usb = Manifold.cube((9, 3.2, 7.3)).translate((-4.5, -t / 2 - 3.2, zb + BOARD[1] - 6.1))
    batt = Manifold.cube((BATT[0], BATT[2], BATT[1]), True).translate((0, 0, d["z_floor"] + BATT[1] / 2 + 0.1))
    zs = d["z_batt1"] + CH_H / 2
    sw = Manifold.cube((SWITCH[1], SWITCH[2], SWITCH[0]), True).translate((0, d["rB_in"] - 4.6, zs + 1.0))
    plug = Manifold.cube((6, 3.5, 5.5), True).translate((-4.5, -2.0, zs))
    return pcb + shield + usb, batt, sw + plug


def main():
    import trimesh
    body, cap, d = build()
    for m, name in ((body, "stick_cap.stl"), (cap.rotate((180, 0, 0)), "stick_cap_end.stl")):
        g = m.to_mesh()
        trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts)).export(os.path.join(HERE, name))
    print(f"stick cap v3: round; {2 * d['r0']:.1f} mm at the joint (= stick), {2 * d['rb']:.1f} mm over the battery, "
          f"{2 * d['rB']:.1f} mm over the board; {d['z_top'] + CAP_T + 1:.1f} mm long; "
          f"{(body.volume() + cap.volume()) / 1000:.1f} cm3; parts: body {len(body.decompose())}, cap {len(cap.decompose())}")
    board, batt, extra = contents(d)
    for nm, m in (("board", board), ("battery", batt), ("switch+plug", extra)):
        print(f"  {nm}: clash with body {(m ^ body).volume():.2f} mm3, with cap {(m ^ cap).volume():.2f} mm3")
    render(body, cap, d)


def render(body, cap, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    board, batt, extra = contents(d)
    fig = plt.figure(figsize=(15, 8))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    light = np.array([0.4, -0.7, 0.6]); light /= np.linalg.norm(light)
    stick = Manifold.cylinder(50.0, STICK_D / 2, STICK_D / 2, 64).translate((0, 0, -50.0))
    for m, col in ((stick, (0.65, 0.45, 0.25)), (body, (0.88, 0.86, 0.80)), (cap.translate((0, 0, 8)), (0.55, 0.65, 0.85))):
        g = m.to_mesh()
        V = np.asarray(g.vert_properties)[:, :3]; F = np.asarray(g.tri_verts); T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        k = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
        pc = Poly3DCollection(T, facecolors=[(*(np.array(col) * kk), 1.0) for kk in k], edgecolors="none")
        pc.set_zsort("average"); ax.add_collection3d(pc)
    ax.set_xlim(-25, 25); ax.set_ylim(-25, 25); ax.set_zlim(-50, 90); ax.set_box_aspect((50, 50, 140))
    ax.view_init(12, -55); ax.set_axis_off(); ax.set_title("on the stick (cap lifted off)", fontsize=10)

    def section(ax, plane, title):
        for m, fc in ((body, "#d9d4c7"), (cap, "#a9bde0"), (board, "#2f7d32"), (batt, "#c0392b"), (extra, "#f1c40f")):
            # cyclic axis swaps (rotations, not mirrors), then slice at the new z = 0:
            #   yz: new (x, y, z) = (y, z, x): cut at x = 0, polygons in (y, z)
            #   xz: new (x, y, z) = (z, x, y): cut at y = 0, polygons in (z, x)
            mm = m.warp_batch(lambda V: V[:, [1, 2, 0]] if plane == "yz" else V[:, [2, 0, 1]])
            for P in mm.slice(0.0).to_polygons():
                P = np.asarray(P)
                if plane == "yz":
                    ax.fill(P[:, 0], P[:, 1], fc=fc, ec="k", lw=0.6)
                else:
                    ax.fill(P[:, 1], P[:, 0], fc=fc, ec="k", lw=0.6)
        ax.fill([-STICK_D / 2, STICK_D / 2, STICK_D / 2, -STICK_D / 2], [-30, -30, 0, 0], fc="#a0703c", ec="k", lw=0.6)
        ax.fill([-DOWEL[0] / 2, DOWEL[0] / 2, DOWEL[0] / 2, -DOWEL[0] / 2], [-15, -15, DOWEL[1], DOWEL[1]], fc="#d4a96a", ec="k", lw=0.6)
        ax.set_aspect("equal"); ax.set_xlim(-16, 16); ax.set_ylim(-30, d["z_top"] + 6)
        ax.set_title(title, fontsize=10); ax.tick_params(labelsize=7)
    section(fig.add_subplot(1, 3, 2), "yz", "cut front to back\nboard green, battery red, switch + plug yellow")
    section(fig.add_subplot(1, 3, 3), "xz", "cut side to side\nPCB between wall ribs, on ledges; dowel joint")
    fig.suptitle(f"Stick cap v3: round, flush with the stick at the joint ({STICK_D} mm), "
                 f"{2 * d['rb']:.1f} mm over the battery, {2 * d['rB']:.1f} mm over the board "
                 f"(battery {BATT[0]:g} x {BATT[1]:g} x {BATT[2]:g} mm is a guess)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "stick_cap.png"), dpi=100)
    print("wrote stick_cap.png")


if __name__ == "__main__":
    main()
