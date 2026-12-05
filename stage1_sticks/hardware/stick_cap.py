#!/usr/bin/env python3
"""Stick cap (owner's idea, 5 Dec): one printed piece on the butt end of a PP458 stick that holds
the XIAO nRF52840 Sense as close to the stick's end as it can, and covers the battery too.

Axis: z along the stick, z = 0 at the stick's butt end, the stick below (z < 0), the board
above. x across the board, y through its thickness.

  * SOCKET    slides over the stick's end (bore STICK_D + clearance), epoxied on; the battery
              pocket runs down its side, so it is as long as the battery.
  * BAY       the board stands LENGTHWISE along the stick (its 21 mm along z): the slimmest
              section, about 21 x 8 mm. Its x-axis (IMU) is then along the stick. It slides in
              from the top; USB-C points out of the end through the END CAP (a second small
              print, pressed or glued on, with the USB-C opening and a light pipe hole for the LED).
  * BATTERY   a flat pocket on the +y side of the socket, open at the side so the cell drops in;
              the overgrip closes it. A channel joins it to the bay for the 2 wires.
  * SWITCH    a slot through the bay wall for the SPDT slide switch's lever, beside the board.

Everything is a parameter: measure your parts and change the numbers at the top.
Prints upright (socket down): vertical walls, chamfered tops, no supports.

Writes stick_cap.stl, stick_cap_end.stl and stick_cap.png here.
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

HERE = os.path.dirname(os.path.abspath(__file__))

STICK_D = 12.7        # stick diameter at the butt end (measure!)
FIT = 0.4             # diametral clearance on the stick
WALL = 1.6
BOARD = (17.8, 21.0, 1.2)      # XIAO: width (x), length (z), PCB thickness
TOP_H, BOT_H = 2.6, 1.2        # parts above the PCB (shield, IMU, USB-C), and below (pads, tape)
BATT = (12.0, 36.0, 6.0)       # battery: width (x), length (z), thickness (y)  (measure!)
SWITCH = (8.6, 3.8, 3.6)       # slide switch body: length, width, height (measure!)
USB = (9.4, 3.6)               # USB-C opening in the end cap
TAPER = 15.0                   # collar below the pod that tapers into the stick
END_T = 2.0                    # end cap plate


def rbox(lo, hi, r, seg=32):
    """Hull of spheres: a box lo..hi grown by r with fully rounded edges."""
    pts = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return Manifold.batch_hull([Manifold.sphere(r, seg).translate(p) for p in pts])


def build():
    """A smooth pod: one convex hull round the board bay, the battery and the stick's end, so
    the outline tapers from the board down into the stick with no steps. The battery lies
    behind the board (+y) and runs down beside the stick; both drop in from the top, then the
    domed END CAP (cut from the same hull, so the outline carries on) closes it."""
    R = (STICK_D + FIT) / 2
    bx, bl, bt = BATT
    bay_w, bay_t, bay_l = BOARD[0] + 0.4, TOP_H + BOARD[2] + BOT_H + 0.4, BOARD[1] + 0.6
    sock_l = bl - 4.0
    yb0 = R + 0.4                                   # battery's inner face, clear of the stick
    batt_lo, batt_hi = (-bx / 2, yb0, -bl + 6.0), (bx / 2, yb0 + bt, 6.0)
    yc = (yb0 + bt + (-R)) / 2                      # board bay centred over stick + battery
    bay_lo = (-bay_w / 2, yc - bay_t / 2 - 0.0, 6.5)
    bay_hi = (bay_w / 2, yc + bay_t / 2, 6.5 + bay_l)
    if bay_lo[1] < batt_hi[1] and bay_hi[1] > batt_lo[1]:
        pass                                        # they share a cavity above the stick: fine
    r = WALL + 1.0
    ins = lambda lo, hi: ([a + 1.0 for a in lo], [b - 1.0 for b in hi])
    outer = Manifold.batch_hull([
        rbox(*ins(bay_lo, bay_hi), r),
        rbox(*ins(batt_lo, batt_hi), r),
        Manifold.cylinder(0.01, R + 1.0, R + 1.0, 96).translate((0, 0, -sock_l - TAPER)),   # ferrule taper
        Manifold.cylinder(0.01, R + WALL, R + WALL, 96).translate((0, 0, -sock_l + 6.0)),
    ])
    cav = (Manifold.cylinder(sock_l + TAPER + 0.01, R, R, 96).translate((0, 0, -sock_l - TAPER - 0.01))
           + Manifold.cube(np.subtract(batt_hi, batt_lo)).translate(batt_lo)
           + Manifold.cube(np.subtract(bay_hi, bay_lo) + (0, 0, 5)).translate(bay_lo)
           + Manifold.cube((bx, batt_hi[1] - bay_lo[1], 2.0)).translate((-bx / 2, bay_lo[1], 5.0)))   # wires
    zc = bay_hi[2] - 1.0                            # the cap is the domed top of the hull
    top = Manifold.cube((80, 80, 40)).translate((-40, -40, zc))
    body = (outer - top) - cav
    sl, sw, sh = SWITCH                             # switch lever slot, side wall beside the board
    body = body - Manifold.cube((20.0, sw, sl)).translate((-bay_w / 2 - 10.0 - 4.0, yc - sw / 2, 9.0))
    cap = outer ^ top
    cap = cap + Manifold.cube((bay_w - 0.3, bay_t - 0.3, 2.0)).translate((-(bay_w - 0.3) / 2, yc - (bay_t - 0.3) / 2, zc - 2.0))
    yusb = yc - bay_t / 2 + BOT_H + BOARD[2] + USB[1] / 2 + 0.1
    cap = cap - Manifold.cube((USB[0], USB[1], 40.0), True).translate((0, yusb, zc + 10))
    cap = cap - Manifold.cube((USB[0] - 2, USB[1] + 1, 4.0), True).translate((0, yusb, zc - 1))   # lip clears the plug
    cap = cap - Manifold.cylinder(30.0, 1.0, 1.0, 24).translate((5.5, yc, zc - 5.0))               # LED
    return body, cap


def main():
    import trimesh
    body, cap = build()
    for m, name in ((body, "stick_cap.stl"), (cap, "stick_cap_end.stl")):
        g = m.to_mesh()
        trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts)).export(os.path.join(HERE, name))
    lo, hi = np.array(body.bounding_box()[:3]), np.array(body.bounding_box()[3:])
    print(f"stick_cap: {hi[0]-lo[0]:.1f} x {hi[1]-lo[1]:.1f} mm across, {hi[2]-lo[2]:.1f} mm long, "
          f"{body.volume()/1000:.1f} cm3; parts {len(body.decompose())}")
    render(body, cap)


def render(body, cap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(14, 7))
    light = np.array([0.5, -0.6, 0.6]); light /= np.linalg.norm(light)
    R = (STICK_D + FIT) / 2
    stick = Manifold.cylinder(60.0, STICK_D / 2, STICK_D / 2, 48).translate((0, 0, -60.0))
    for i, (el, az, title) in enumerate([(15, -60, "on the stick: board at the end, battery behind it"),
                                         (15, 120, "from the other side: switch slot, battery side")]):
        ax = fig.add_subplot(1, 2, 1 + i, projection="3d")
        for m, col, alpha in ((stick, (0.65, 0.45, 0.25), 1.0), (body, (0.88, 0.86, 0.80), 1.0), (cap, (0.55, 0.65, 0.85), 1.0)):
            g = m.refine_to_length(1.5).to_mesh()
            V = np.asarray(g.vert_properties)[:, :3]; F = np.asarray(g.tri_verts)
            T = V[F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            k = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
            pc = Poly3DCollection(T, facecolors=[(*(np.array(col) * kk), alpha) for kk in k], edgecolors="none")
            pc.set_zsort("average")
            ax.add_collection3d(pc)
        ax.set_xlim(-25, 25); ax.set_ylim(-25, 25); ax.set_zlim(-60, 30); ax.set_box_aspect((50, 50, 90))
        ax.view_init(el, az); ax.set_axis_off(); ax.set_title(title, fontsize=10)
    fig.suptitle(f"Stick cap for the XIAO and battery (stick {STICK_D} mm, battery {BATT[0]} x {BATT[1]} x {BATT[2]} mm: measure and edit)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "stick_cap.png"), dpi=100)
    print("wrote stick_cap.png")


if __name__ == "__main__":
    main()
