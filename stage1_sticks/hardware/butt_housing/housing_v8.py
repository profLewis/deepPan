#!/usr/bin/env python3
"""Stick butt-end housing v8 (14 Dec 2026): OVAL body, small tenon, battery in a SLIT in the stick.

Owner, 14 Dec: the 9.5 mm axial bore left the wood too thin. Instead cut a slit across the
centre of the stick, lay the battery in it, and run its leads through a small end hole (7 mm)
into the housing. The housing stays much as v7 (cradle + cover + magnetic flat cap + TPU
tether), but its tenon goes into the 7 mm hole and the body is an oval, flatter across the board.

Axes as v7: z along the stick, z = 0 on the housing's rear face, +z toward the wood;
x across the board's width, y square to it (+y = the component side).

  * Oval 18.6 (x) x 15.0 (y), centred 0.2 above the axis: a superellipse (exponent 2.5), so it
    keeps its width beside the USB-C and the switch, where the magnets are. A true ellipse that
    flat left only 0.3-0.4 mm round the cover's magnets.
  * Tenon 6.8 x 12 for a 7.0 mm hole (0.1 a side for epoxy), wire bore 3.5.
  * Switch raised to just under the board (SW_Y -3.05, was -4.7): the oval's bottom needs it.
  * Cover magnets moved beside the USB-C (+-6.3, 2.6): above it the oval is too thin now.
  * Cover pins and joint magnet moved back (z 26.5 / 26.7) where the cover is thicker.
  * Tether groove and cap groove have 45 deg sides; no bead groove (the v7 cap has no snap).
  * The slit: through the stick across its width, PARALLEL TO THE BOARD, so its open edges face
    sideways when playing: 89 % of the wood's bending stiffness kept (36 % if turned 90 deg).

Outputs, next to this file: housing_v8_part1.stl (cradle, stand on rear face),
housing_v8_part2.stl (cover, stand on rear face), housing_v8_part3.stl (cap, flat end down),
housing_v8_part4.stl (TPU tether, flat), housing_v8_sections.png.
Usage: python housing_v8.py
"""
import math
import os

import numpy as np
import trimesh
from manifold3d import CrossSection, JoinType, Manifold

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = 192

# --- oval ---
A, B, YC = 9.3, 7.5, 0.2          # semi-axes (x, y), centre y
N = 2.5                           # superellipse exponent: 2 = ellipse, larger = squarer
WALL = 0.9

# --- board (full-width XIAO) ---
PCB_W, PCB_T, PCB_L = 17.8, 1.6, 21.0
POCKET_W = PCB_W + 0.2
USB_OVER, USB_Y, USB_SH = 1.48, 2.3, 3.2
PCB_TOP = USB_Y - USB_SH / 2      # 0.7
PCB_BOT = PCB_TOP - PCB_T         # -0.9
SPLIT = PCB_TOP
RAIL = 0.8

# --- along the axis ---
BULK, CRADLE = 2.2, 21.2
Z_CR1 = BULK + CRADLE             # 23.4 shoulder starts
SHOULDER = 8.0
Z_SH1 = Z_CR1 + SHOULDER          # 31.4 against the wood
WOOD_R = 12.7 / 2
TENON_D, TENON_L = 6.8, 12.0      # into a 7.0 mm hole
BORE = 3.5                        # wire bore (2 x 30 AWG)

# --- rear: spigot, tether groove ---
SPIG_L, SPIG_IN, CHAMF = 1.5, 0.9, 0.9
TG_Z0, TG_W, TG_D = SPIG_L + CHAMF + 0.4, 3.2, 0.3

# --- cover pins (on the 45 deg face, square to it) and joint magnet ---
SP_X, SP_Z, SP_D, SP_L, SP_CH, SP_CL = 3.75, 26.5, 1.6, 1.5, 0.3, 0.1
JM_Z, MAG_BOSS = 26.7, 0.6

# --- magnets 2 x 1 mm ---
MAG = (2.15, 1.1)
MAG_P1 = [(-6.1, -2.6), (6.1, -2.6)]      # part 1's rear face, clear of the switch recess
MAG_P2 = [(-6.4, 2.5), (6.4, 2.5)]        # the cover's rear face, beside the USB-C

# --- bulkhead openings ---
USB_CUT = (9.2 + 0.25, 3.4 + 0.25)
SW_Y = -3.05
SW_BODY = (8.7, 3.7, 3.8)
SW_KNOB = (1.6, 1.6, 2.2)
SW_RECESS = (SW_BODY[0] + 0.2, SW_BODY[1] + 0.2, 0.8)
SW_SLOT = (4.6, 2.1)

# --- cap and tether ---
CAP_T, CAP_FIL, CAP_FIT = 4.5, 2.0, 0.15
CAP_KNOB = (5.4, 2.9, 2.6)
CAP_GROOVE = (1.1, 1.6, 0.5)              # centre behind the face, flat width, depth
STRAP = (2.5, 0.8, 28.0)
RING_W, RING_T = 3.0, 0.8
RING2_W = CAP_GROOVE[1] - 0.2

# --- the stick (for the drawing and the jig) ---
SLIT = 5.5                                # slit width: battery 4.8 + Kapton + slack
HOLE = 7.0                                # end hole for the tenon and the leads
X1, X2 = 15.0, 55.0                       # cross-hole centres, from the stick's end
HOLE_DEPTH = 16.0                         # end hole: reaches the first cross hole
BATT = (7.6, 4.8, 38.8)                   # 500839: x (across the slit), y, length


# ---------------------------------------------------------------- helpers
def oval(inset=0.0):
    t = np.linspace(0, 2 * math.pi, SEG, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    cs = CrossSection([np.c_[A * np.sign(c) * np.abs(c) ** (2 / N), YC + B * np.sign(s) * np.abs(s) ** (2 / N)]])
    return cs if inset == 0 else cs.offset(-inset, JoinType.Round, 2.0, SEG)


def circle(r, x=0.0, y=0.0):
    return CrossSection.circle(r, SEG).translate((x, y))


def slab(cs, z):
    return cs.extrude(0.001).translate((0, 0, z))


def loft(stations):
    """stations: [(z, CrossSection)], all convex: union of hulls of neighbours."""
    return Manifold.batch_boolean([Manifold.batch_hull([slab(a, za), slab(b, zb)])
                                   for (za, a), (zb, b) in zip(stations, stations[1:])], 0)


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def cyl(r, z0, z1, x=0.0, y=0.0):
    return Manifold.cylinder(z1 - z0, r, r, SEG).translate((x, y, z0))


def stadium(w, h):
    return CrossSection.batch_hull([circle(h / 2, s * (w - h) / 2) for s in (-1, 1)])


def union(parts):
    return Manifold.batch_boolean(list(parts), 0)


# ---------------------------------------------------------------- housing
def outer_body():
    st = [(0, oval(SPIG_IN)), (SPIG_L, oval(SPIG_IN)), (SPIG_L + CHAMF, oval()),
          (TG_Z0, oval()), (TG_Z0 + TG_D, oval(TG_D)), (TG_Z0 + TG_W - TG_D, oval(TG_D)),
          (TG_Z0 + TG_W, oval()), (Z_CR1, oval()), (Z_SH1, circle(WOOD_R))]
    tenon = loft([(Z_SH1 - 0.01, circle(TENON_D / 2)), (Z_SH1 + TENON_L - 0.5, circle(TENON_D / 2)),
                  (Z_SH1 + TENON_L, circle(TENON_D / 2 - 0.5))])
    return loft(st) + tenon


def usb_switch_cuts():
    usb = stadium(*USB_CUT).extrude(BULK + 1.2).translate((0, USB_Y, -1))
    rec = box(-SW_RECESS[0] / 2, SW_RECESS[0] / 2, SW_Y - SW_RECESS[1] / 2, SW_Y + SW_RECESS[1] / 2,
              BULK - SW_RECESS[2], BULK + 0.5)
    slot = box(-SW_SLOT[0] / 2, SW_SLOT[0] / 2, SW_Y - SW_SLOT[1] / 2, SW_Y + SW_SLOT[1] / 2, -1, BULK + 1)
    return usb + rec + slot


def interior():
    zf = USB_OVER + PCB_L + 0.25
    pocket = Manifold.batch_hull([
        box(-POCKET_W / 2, POCKET_W / 2, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, zf),
        box(-BORE / 2, BORE / 2, PCB_BOT, SPLIT + 0.01, zf + (POCKET_W - BORE) / 2, zf + (POCKET_W - BORE) / 2 + 0.01)])
    xr = POCKET_W / 2 - RAIL
    cav = Manifold.batch_hull([oval(WALL).extrude(CRADLE - 2).translate((0, 0, BULK)),
                               slab(circle(BORE / 2), Z_CR1 - 2 + (xr - BORE / 2))])
    cav = cav ^ box(-xr, xr, -20, PCB_BOT + 0.01, 0, 60)
    bore = cyl(BORE / 2, Z_CR1 - 3, Z_SH1 + TENON_L + 1)
    win = union(box(s * (POCKET_W / 2 - 0.05), s * 20, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05,
                    USB_OVER + PCB_L + 0.3) if s > 0 else
                box(-20, -(POCKET_W / 2 - 0.05), PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, USB_OVER + PCB_L + 0.3)
                for s in (-1, 1))
    return pocket + cav + bore + usb_switch_cuts() + win


def cover_region():
    return Manifold.batch_hull([box(-20, 20, SPLIT, SPLIT + 0.01, -1, Z_CR1),
                                box(-20, 20, SPLIT + 20, SPLIT + 20.01, -1, Z_CR1 + 20)])


def face_frame(m, x, z):
    """m built along +z from the origin -> on the 45 deg face at (x, z), +z square into part 1."""
    return m.rotate((45, 0, 0)).translate((x, SPLIT + z - Z_CR1, z))


def pins():
    p = (Manifold.cylinder(SP_L - SP_CH + 0.4, SP_D / 2, SP_D / 2, 48).translate((0, 0, -0.4))
         + Manifold.cylinder(SP_CH, SP_D / 2, SP_D / 2 - SP_CH, 48).translate((0, 0, SP_L - SP_CH)))
    return union(face_frame(p, s * SP_X, SP_Z) for s in (-1, 1))


def pin_holes():
    h = Manifold.cylinder(SP_L + 0.25, SP_D / 2 + SP_CL, SP_D / 2 + SP_CL, 48).translate((0, 0, -0.05))
    return union(face_frame(h, s * SP_X, SP_Z) for s in (-1, 1))


def jm_pocket(into_part1):
    p = Manifold.cylinder(MAG[1] + 0.05, MAG[0] / 2, MAG[0] / 2, 48).translate((0, 0, -0.05))
    return face_frame(p if into_part1 else p.rotate((180, 0, 0)), 0, JM_Z)


def jm_boss():
    c = Manifold.cylinder(MAG[1] + MAG_BOSS, MAG[0] / 2 + MAG_BOSS, MAG[0] / 2 + MAG_BOSS, 64).translate((0, 0, 0.02))
    c = face_frame(c.rotate((180, 0, 0)), 0, JM_Z)
    b = Manifold.batch_hull([c, c.translate((0, 3.4, -3.4))]) ^ outer_body()
    return b - cyl(BORE / 2 + 0.3, 15, 60)


def mag_pockets(pts):
    return union(cyl(MAG[0] / 2, -0.05, MAG[1], x, y) for x, y in pts)


def part1():
    return outer_body() - interior() - cover_region() - pin_holes() - mag_pockets(MAG_P1) - jm_pocket(True)


def part2():
    dz = max(A, B) - WALL - BORE / 2
    hollow = Manifold.batch_hull([oval(WALL).extrude(CRADLE).translate((0, 0, BULK - 0.01)),
                                  slab(circle(BORE / 2), Z_CR1 + dz)])
    keep_wall = cyl(30, TG_Z0 + TG_W + 0.4, 60) + oval(TG_D + 0.8).extrude(60)
    hollow = hollow ^ box(-20, 20, SPLIT - 0.01, 20, 0, 60) ^ keep_wall
    shell = (outer_body() ^ cover_region()) - interior() - mag_pockets(MAG_P2) - hollow
    return (shell + pins() + jm_boss()) - jm_pocket(False)


def cap_world():
    zc = -CAP_T + CAP_FIL
    st = [(-CAP_T, oval(2 * CAP_FIL - math.sqrt(2) * CAP_FIL))]
    for a in np.linspace(-45, 0, 12):
        st.append((zc + CAP_FIL * math.sin(math.radians(a)), oval(CAP_FIL * (1 - math.cos(math.radians(a))) + 1e-4)))
    zg, w, d = -CAP_GROOVE[0], CAP_GROOVE[1], CAP_GROOVE[2]
    st += [(zg - w / 2 - d, oval()), (zg - w / 2, oval(d)), (zg + w / 2, oval(d)), (zg + w / 2 + d, oval()),
           (SPIG_L - 0.1, oval())]
    body = loft(st)
    skirt = oval(SPIG_IN - CAP_FIT).extrude(SPIG_L + 0.2)
    knob = box(-CAP_KNOB[0] / 2, CAP_KNOB[0] / 2, SW_Y - CAP_KNOB[1] / 2, SW_Y + CAP_KNOB[1] / 2, -CAP_KNOB[2], 0.1)
    mags = union(cyl(MAG[0] / 2, -MAG[1], 0.05, x, y) for x, y in MAG_P1 + MAG_P2)
    return body - skirt - knob - mags


def part3():
    return cap_world().translate((0, 0, CAP_T))


def ring(inset, w):
    return (oval(inset - RING_T) - oval(inset)).extrude(w)


def part4():
    r1 = ring(TG_D - 0.05, RING_W)                    # housing ring, in the tether groove
    r2 = ring(CAP_GROOVE[2] - 0.05, RING2_W)          # cap ring, in the cap's groove
    ra = A - (TG_D - 0.05 - RING_T)                   # its half-width
    rb = A - (CAP_GROOVE[2] - 0.05 - RING_T)
    strap = box(ra - 0.4, ra + STRAP[2] + 0.4, YC - STRAP[0] / 2, YC + STRAP[0] / 2, 0, STRAP[1])
    return r1 + strap + r2.translate((ra + STRAP[2] + rb, 0, 0))


# ---------------------------------------------------------------- stick, board (drawing only)
def stick(length=90.0):
    z0 = Z_SH1
    s = cyl(WOOD_R, z0, z0 + length)
    s -= cyl(HOLE / 2, z0 - 1, z0 + HOLE_DEPTH)
    slot = Manifold.batch_hull([Manifold.cylinder(30, SLIT / 2, SLIT / 2, 64).rotate((0, 90, 0))
                                .translate((-15, 0, z0 + zc)) for zc in (X1, X2)])
    return s - slot


def battery():
    z = Z_SH1 + X1 - 1.0
    return box(-BATT[0] / 2, BATT[0] / 2, -BATT[1] / 2, BATT[1] / 2, z, z + BATT[2])


def board():
    return (box(-PCB_W / 2, PCB_W / 2, PCB_BOT, PCB_TOP, USB_OVER, USB_OVER + PCB_L)
            + stadium(8.9, USB_SH).extrude(7.3).translate((0, USB_Y, 0))
            + box(-6.5, 6.5, PCB_TOP, PCB_TOP + 2.4, 9, 21))


def switch():
    return (box(-SW_BODY[0] / 2, SW_BODY[0] / 2, SW_Y - SW_BODY[1] / 2, SW_Y + SW_BODY[1] / 2, BULK - 0.8, BULK - 0.8 + SW_BODY[2])
            + box(-SW_KNOB[0] / 2, SW_KNOB[0] / 2, SW_Y - SW_KNOB[1] / 2, SW_Y + SW_KNOB[1] / 2, BULK - 0.8 - SW_KNOB[2], BULK - 0.8))


# ---------------------------------------------------------------- output
def save(m, name):
    mesh = m.to_mesh()
    trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts).export(os.path.join(HERE, name))
    bb = m.bounding_box()
    print(f"{name}: {bb[3]-bb[0]:.1f} x {bb[4]-bb[1]:.1f} x {bb[5]-bb[2]:.1f} mm, "
          f"{m.volume():.0f} mm3, genus {m.genus()}, pieces {len(m.decompose())}")


def draw(parts):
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
        ax.add_patch(PathPatch(Path(verts, codes), fc=col, ec="k", lw=0.4, alpha=0.85))

    zs = [0.5, 12.0, 26.6, Z_SH1 + 8, Z_SH1 + 35]
    fig = plt.figure(figsize=(15, 8.5))
    ax = fig.add_axes([0.04, 0.47, 0.92, 0.5])
    for name, m, col in parts:
        patch(ax, m.rotate((0, 90, 0)).slice(0.0).to_polygons(), col)   # plane x = 0: (x', y) = (z, y)
    for z in zs:
        ax.axvline(z, color="r", lw=0.6, ls="--")
    ax.set_xlim(-6, Z_SH1 + 92); ax.set_ylim(-11, 11); ax.set_aspect("equal")
    ax.set_title("v8: section on the stick's centre plane x = 0 (board and slit seen edge on); red: cross-sections below")
    ax.set_xlabel("z, mm from the housing's rear face"); ax.set_ylabel("y")
    for i, z in enumerate(zs):
        a2 = fig.add_axes([0.04 + i * 0.19, 0.04, 0.17, 0.36])
        for name, m, col in parts:
            patch(a2, m.slice(z).to_polygons(), col)
        a2.set_xlim(-10.5, 10.5); a2.set_ylim(-9, 9); a2.set_aspect("equal")
        a2.set_title(f"z = {z:.1f}", fontsize=9); a2.tick_params(labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for _, _, c in parts]
    ax.legend(handles, [n for n, _, _ in parts], loc="upper right", fontsize=8, ncol=3)
    fig.savefig(os.path.join(HERE, "housing_v8_sections.png"), dpi=130)
    print("housing_v8_sections.png")


def checks(p1, p2, p3):
    print("overlaps (mm3): part1/part2 %.3f, part1/cap %.3f, part2/cap %.3f" % (
        (p1 ^ p2).volume(), (p1 ^ cap_world()).volume(), (p2 ^ cap_world()).volume()))
    # magnet pockets: >= 0.6 mm of plastic round each, on the rear face
    for name, pts, solid in (("part1", MAG_P1, p1), ("cover", MAG_P2, p2)):
        sec = solid.slice(0.5) + mag_pockets(pts).slice(0.5)
        for x, y in pts:
            m = 0.0
            while m < 1.5 and (circle(MAG[0] / 2 + m + 0.05, x, y) - sec).area() < 1e-3:
                m += 0.05
            print(f"  {name} magnet ({x}, {y}): {m:.2f} mm of plastic round it at the rear face")
    print("  wood beside the end hole %.2f mm; above and below the slit, at most %.2f mm" % (
        WOOD_R - HOLE / 2, WOOD_R - SLIT / 2))


if __name__ == "__main__":
    p1, p2, p3, p4 = part1(), part2(), part3(), part4()
    for m, n in ((p1, "housing_v8_part1.stl"), (p2, "housing_v8_part2.stl"),
                 (p3, "housing_v8_part3.stl"), (p4, "housing_v8_part4.stl")):
        save(m, n)
    checks(p1, p2, p3)
    draw([("part 1", p1, "dimgray"), ("cover", p2, "lightsteelblue"), ("cap", cap_world(), "steelblue"),
          ("board", board(), "forestgreen"), ("switch", switch(), "gold"),
          ("stick", stick(), "burlywood"), ("battery", battery(), "royalblue")])
