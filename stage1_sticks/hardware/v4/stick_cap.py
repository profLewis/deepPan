#!/usr/bin/env python3
"""Stick cap v4 (6 Dec): the battery lies in a HALF-LAP cut in the stick's end, the board above.

Owner: "remove a half section of the stick for just over the length of the battery and attach
to that - don't remove more stick than needed"; show where the switch and the wires go.

z along the stick, z = 0 at the (cut) stick's end, y = 0 on the cut's flat face.

      top     -- END CAP: flat end, big round edge; ring in a counterbore (centres itself);
                 USB-C opening, LED hole
              -- BOARD: PCB on the axis between wall ribs, on two ledges. Components face -y,
                 the underside (BAT+ / BAT- pads) faces +y, the battery's side.
              -- WIRE CHAMBER (CH_H): plug pair (battery side and pigtail side) and the slide
                 switch, its lever out through a slot in the +y wall. Wires:
                   battery + --> plug --> switch --> BAT+ ;  battery - --> plug --> BAT-
                 the pigtail runs up the board's underside to the pads.
      z = 0   -- stick end: the half that's left
              -- HALF-LAP, CUT long: the stick cut to its centre line (the +y half removed);
                 the battery lies flat on the cut face, its leads out of its top end.
              -- TAPER: the body's sleeve over the whole stick, easing from the stick's own
                 diameter to the pod's.

Assembly: cut the half-lap (saw down the centre line CUT deep, then across); epoxy the body
on (the stick slides up into it); battery in from the top, leads up; plug and switch; board
down onto its ledges; cap on. Prints upright, sleeve down, no supports. Measure BATT.
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

HERE = os.path.dirname(os.path.abspath(__file__))   # v4 frozen copy: writes its outputs here

STICK_D = 12.7
FIT = 0.3                      # diametral clearance on the stick
WALL = 1.2
BOARD = (17.8, 21.0, 1.2)      # XIAO: width (x), length (z), PCB thickness
USB_OVER = 1.2
BATT = (12.0, 36.0, 6.0)       # battery: width (x), length (z), thickness (y)  (MEASURE)
CH_H = 9.0                     # wire chamber
TAPER = 12.0                   # sleeve over the uncut stick, easing out to the pod
SWITCH = (8.6, 3.8, 3.6)       # slide switch: length, width, height (body)
LEVER = (4.0, 2.0)             # lever slot: travel, width
CLR = 0.3
CB = (0.6, 2.0)                # cap counterbore: width, depth
USB = (9.6, 3.6)
CAP_T = 1.6
SEG = 128


def dims():
    R = STICK_D / 2
    cut = BATT[1] + 1.5                                   # half-lap length: just over the battery
    # battery on the flat (y from 0 to BATT t): its outer corners set the pod's inside radius
    r_batt = np.hypot(BATT[0] / 2 + CLR, BATT[2] + CLR)
    r_board = np.hypot(BOARD[0] / 2 + CLR, BOARD[2] / 2 + CLR)
    r_in = max(r_batt, r_board)
    z_board = CH_H
    z_top = z_board + BOARD[1] + USB_OVER + CLR
    return dict(R=R, cut=cut, r_in=r_in, r_out=r_in + WALL, z_board=z_board, z_top=z_top,
                z_bot=-cut - TAPER)


def ease(a, b, t):
    t = np.clip(t, 0, 1)
    return a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * t))


def revolved(rz):
    pts = [(0.0, rz[0][1])] + [(float(r), float(z)) for r, z in rz] + [(0.0, rz[-1][1])]
    return Manifold.revolve(CrossSection([pts]), SEG)


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def build():
    d = dims()
    R, cut, zt, zb = d["R"], d["cut"], d["z_top"], d["z_bot"]
    z = np.linspace(zb, zt, 300)
    rr = np.where(z < -cut, ease(R + FIT / 2 + 0.9, d["r_out"], (z - zb) / TAPER), d["r_out"])
    outer = revolved(list(zip(rr, z)))
    # the stick: whole below the cut, the -y half up to z = 0
    rs = R + FIT / 2
    stick_full = Manifold.cylinder(TAPER + 0.02, rs, rs, 96).translate((0, 0, zb - 0.01))
    stick_half = Manifold.cylinder(cut + 0.02, rs, rs, 96).translate((0, 0, -cut - 0.01)) ^ box((-20, -20, -cut - 1), (20, 0.0, 1))
    # battery pocket on the flat, open up into the chamber
    bw, bt = BATT[0] + 2 * CLR, BATT[2] + CLR
    pocket = box((-bw / 2, 0.0, -cut + 0.5), (bw / 2, bt, 0.5))
    # chamber and board bay: round, full inside radius, from the stick end up
    bay = Manifold.cylinder(zt + 5, d["r_in"], d["r_in"], SEG)
    body = outer - stick_full - stick_half - pocket - bay
    # ribs either side of the PCB's edges, and ledges under them (45 deg below)
    t = BOARD[2]
    for sx in (-1, 1):
        x0, x1 = 7.4, d["r_in"] + 0.5
        lo, hi = min(sx * x0, sx * x1), max(sx * x0, sx * x1)
        for y0, y1 in ((-t / 2 - CLR / 2 - 0.9, -t / 2 - CLR / 2), (t / 2 + CLR / 2, t / 2 + CLR / 2 + 0.9)):
            body = body + (box((lo, y0, d["z_board"]), (hi, y1, zt - CB[1])) ^ outer)
        edge = hi if sx > 0 else lo
        led = Manifold.batch_hull([box((lo, -1.3, d["z_board"] - 0.01), (hi, 1.3, d["z_board"])),
                                   box((edge - 0.01 if sx > 0 else edge, -1.3, d["z_board"] - (hi - lo)),
                                       (edge if sx > 0 else edge + 0.01, 1.3, d["z_board"] - (hi - lo) + 0.01))])
        body = body + (led ^ outer)
    body = body - Manifold.cylinder(CB[1] + 1, d["r_in"] + CB[0], d["r_in"] + CB[0], SEG).translate((0, 0, zt - CB[1]))
    # switch lever slot through the +y wall, in the chamber
    zs = CH_H / 2
    body = body - box((-LEVER[0] / 2 - 1.0, 0, zs - LEVER[1] / 2), (LEVER[0] / 2 + 1.0, 20, zs + LEVER[1] / 2))
    # cap
    Ro, f = d["r_out"], 3.0
    prof = [(Ro, 0.0)] + [(Ro - f + f * np.cos(a), CAP_T + 1.0 - f + f * np.sin(a)) for a in np.linspace(0, np.pi / 2, 16)]
    cap = revolved(prof).translate((0, 0, zt))
    ring = (Manifold.cylinder(CB[1] - 0.2, d["r_in"] + CB[0] - 0.15, d["r_in"] + CB[0] - 0.15, SEG)
            - Manifold.cylinder(CB[1] + 0.2, d["r_in"] - 0.05, d["r_in"] - 0.05, SEG).translate((0, 0, -0.1))).translate((0, 0, zt - CB[1] + 0.2))
    cap = cap + ring
    yu = -t / 2 - 1.6
    cap = cap - box((-USB[0] / 2, yu - USB[1] / 2, zt - 5), (USB[0] / 2, yu + USB[1] / 2, zt + 10))
    cap = cap - Manifold.cylinder(20, 0.9, 0.9, 24).translate((6.0, -t / 2 - 1.0, zt - 5))
    return body, cap, d


def contents(d):
    """Board, battery, switch and plug pair (for the drawings and the clash check)."""
    t, zb = BOARD[2], d["z_board"]
    pcb = box((-BOARD[0] / 2, -t / 2, zb), (BOARD[0] / 2, t / 2, zb + BOARD[1]))
    shield = box((-6.5, -t / 2 - 2.4, zb + 2), (6.5, -t / 2, zb + 14))
    usb = box((-4.5, -t / 2 - 3.2, zb + BOARD[1] - 6.1), (4.5, -t / 2, zb + BOARD[1] + USB_OVER))
    batt = box((-BATT[0] / 2, CLR / 2, -BATT[1] - 0.5), (BATT[0] / 2, CLR / 2 + BATT[2], -0.5))
    zs = CH_H / 2
    yw = d["r_in"]                                       # switch body against the +y wall, lever out
    sw = box((-SWITCH[0] / 2, yw - SWITCH[2] - 0.6, zs - SWITCH[1] / 2), (SWITCH[0] / 2, yw - 0.6, zs + SWITCH[1] / 2))
    plug = box((-7.5, 1.5, 1.0), (-2.5, 5.0, 6.5))
    return dict(board=pcb + shield + usb, batt=batt, sw=sw, plug=plug)


def wires(d):
    """Routes in the y-z plane (x noted), for the front-to-back drawing: (colour, label, [(y, z)])."""
    zb, t = d["z_board"], BOARD[2]
    ys = d["r_in"] - 3.0
    return [
        ("#d62728", "battery + > plug > switch > BAT+",
         [(4.0, -0.5), (4.0, 1.0), (3.2, 3.5), (5.6, CH_H / 2 - 1), (ys, CH_H / 2), (5.0, CH_H / 2 + 1.5),
          (t / 2 + 1.2, zb + 1.5), (t / 2 + 1.2, zb + BOARD[1] - 3.0)]),
        ("#111111", "battery - > plug > BAT-",
         [(2.2, -0.5), (2.2, 1.0), (2.2, 3.5), (2.2, 6.5), (t / 2 + 0.6, zb + 1.5), (t / 2 + 0.6, zb + BOARD[1] - 4.5)]),
    ]


def main():
    import trimesh
    body, cap, d = build()
    for m, name in ((body, "stick_cap.stl"), (cap.rotate((180, 0, 0)), "stick_cap_end.stl")):
        g = m.to_mesh()
        trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts)).export(os.path.join(HERE, name))
    print(f"stick cap v4: half-lap {d['cut']:.1f} mm long (half the stick removed), pod {2 * d['r_out']:.1f} mm round; "
          f"{d['z_top'] + CAP_T + 1:.1f} mm above the stick end, sleeve {TAPER:.0f} mm below the cut; "
          f"{(body.volume() + cap.volume()) / 1000:.1f} cm3; parts: body {len(body.decompose())}, cap {len(cap.decompose())}")
    for nm, m in contents(d).items():
        print(f"  {nm}: clash with body {(m ^ body).volume():.2f} mm3, with cap {(m ^ cap).volume():.2f} mm3")
    render(body, cap, d)


def render(body, cap, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    C = contents(d)
    R, cut = d["R"], d["cut"]
    stick = (Manifold.cylinder(60.0 - cut, R, R, 64).translate((0, 0, -60.0))
             + (Manifold.cylinder(cut, R, R, 64).translate((0, 0, -cut)) ^ box((-9, -9, -cut - 1), (9, 0, 1))))
    cols = dict(body="#d9d4c7", cap="#a9bde0", stick="#a0703c", board="#2f7d32", batt="#c0392b", sw="#f1c40f", plug="#7f8c8d")
    fig = plt.figure(figsize=(18, 9))
    ax = fig.add_subplot(1, 4, 1, projection="3d")
    light = np.array([0.4, -0.7, 0.6]); light /= np.linalg.norm(light)
    for m, col in ((stick.translate((0, 0, 0)), (0.65, 0.45, 0.25)), (C["batt"].translate((0, 30, 0)), (0.75, 0.22, 0.2)),
                   (body.translate((0, 0, 30)), (0.88, 0.86, 0.80)), (cap.translate((0, 0, 50)), (0.55, 0.65, 0.85))):
        g = m.to_mesh()
        V = np.asarray(g.vert_properties)[:, :3]; F = np.asarray(g.tri_verts); T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        k = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
        pc = Poly3DCollection(T, facecolors=[(*(np.array(col) * kk), 1.0) for kk in k], edgecolors="none")
        pc.set_zsort("average"); ax.add_collection3d(pc)
    ax.set_xlim(-30, 30); ax.set_ylim(-20, 40); ax.set_zlim(-60, 90); ax.set_box_aspect((60, 60, 150))
    ax.view_init(15, -40); ax.set_axis_off()
    ax.set_title("exploded: the stick with its half-lap,\nthe battery, the body (slides up over\nthe stick), the cap", fontsize=10)

    def section(ax, plane):
        parts = [(stick, "stick"), (body, "body"), (cap, "cap"), (C["batt"], "batt"), (C["board"], "board"),
                 (C["plug"], "plug"), (C["sw"], "sw")]
        for m, k in parts:
            mm = m.warp_batch(lambda V: V[:, [1, 2, 0]] if plane == "yz" else V[:, [2, 0, 1]])
            cut_at = 0.0 if plane == "yz" else -2.0     # side cut 2 mm into the wood
            for P in mm.slice(cut_at).to_polygons():
                P = np.asarray(P)
                if plane == "yz":
                    ax.fill(P[:, 0], P[:, 1], fc=cols[k], ec="k", lw=0.5)
                else:
                    ax.fill(P[:, 1], P[:, 0], fc=cols[k], ec="k", lw=0.5)
        ax.set_aspect("equal"); ax.set_xlim(-13, 13); ax.set_ylim(-cut - TAPER - 6, d["z_top"] + 6)
        ax.tick_params(labelsize=7)

    ax2 = fig.add_subplot(1, 4, 2); section(ax2, "yz")
    # the switch and plug sit off the cut plane: draw their outlines too
    for k in ("sw", "plug"):
        bb = np.array(C[k].bounding_box())
        ax2.add_patch(plt.Rectangle((bb[1], bb[2]), bb[4] - bb[1], bb[5] - bb[2], fc=cols[k], ec="k", lw=0.8, alpha=0.9))
    for col, lab, pts in wires(d):
        P = np.array(pts); ax2.plot(P[:, 0], P[:, 1], color=col, lw=2.2, label=lab)
    ax2.legend(loc="lower right", fontsize=7)
    ax2.annotate("switch, lever out\nthrough the wall", (d["r_in"] - 1, CH_H / 2), (6, -12), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax2.annotate("plug pair", (-1, 4), (-12, 16), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax2.annotate("battery on\nthe cut face", (3, -20), (-12, -30), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax2.annotate("half the stick\nleft (wood)", (-3, -20), (-12, -45), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax2.annotate("BAT+ / BAT- pads\n(board underside)", (1.5, d["z_board"] + BOARD[1] - 4), (2, d["z_top"] + 3), fontsize=8,
                 arrowprops=dict(arrowstyle="->"))
    ax2.set_title("cut front to back (x = 0)\nwires: red +, black -", fontsize=10)
    ax3 = fig.add_subplot(1, 4, 3); section(ax3, "xz")
    ax3.set_title("cut side to side (2 mm into the wood)\nboard between ribs, on ledges", fontsize=10)
    # cross-section through the battery
    ax4 = fig.add_subplot(1, 4, 4)
    zc = -cut / 2
    for m, k in ((body, "body"), (stick, "stick"), (C["batt"], "batt")):
        for P in m.slice(zc).to_polygons():
            P = np.asarray(P); ax4.fill(P[:, 0], P[:, 1], fc=cols[k], ec="k", lw=0.6)
    ax4.add_patch(plt.Circle((0, 0), R, fill=False, ls="--", ec="#555"))
    ax4.text(0, -R - 3.5, f"dashed: the stick's own {STICK_D} mm", ha="center", fontsize=8)
    ax4.set_aspect("equal"); ax4.set_xlim(-12, 12); ax4.set_ylim(-12, 12)
    ax4.set_title(f"across the battery (z = {zc:.0f})\nwood below the cut, battery above", fontsize=10)
    fig.suptitle(f"Stick cap v4: battery in a half-lap cut {d['cut']:.0f} mm long; board, plug and switch above the stick end; "
                 f"pod {2 * d['r_out']:.1f} mm round (battery {BATT[0]:g} x {BATT[1]:g} x {BATT[2]:g} mm is a guess)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "stick_cap.png"), dpi=95)
    print("wrote stick_cap.png")


if __name__ == "__main__":
    main()
