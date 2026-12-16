#!/usr/bin/env python3
"""Wall and rim (P5, option B): 8 printable segments round the solid bowl.

Drum frame: y up, the wall's axis is the y axis; angles are theta = atan2(z, x).

Profile, from the scan (r, y): the wall is a cylinder r 244.5-249.7 from y = -116 (the scan's
skirt) up to y = 36; the rim lip bulges out to r 254.8 and tops out at y = 51.7. Here the bulge
is made with 45 deg chamfers and the inside face stays at r 244.5 all the way up, so nothing
overhangs and the bowl and TPU fill (out to carrier.R_OUT = 244.3) meet it with 0.2 clearance.

Each segment carries:
  * a LEDGE inside, under the bowl's outer edge: its top follows the bowl's common underside
    (carrier.bottom_depth), so the bowl sits on it; a 45 deg chamfer underneath so it prints
    upright. 2 M3 clearance holes per outer bowl piece: screws come up from below into heat-set
    inserts in the bowl piece's underside (carrier.py cuts the insert holes from wall_screws.json).
  * 3 mm PIN holes in both joint faces (4 per joint, 4 mm deep each side, the owner's 3 x 6
    dowel pins); the joints are also epoxied.
  * the 2 HANGING STRAPS where the stand's hooks go over the rim (measured from the scan;
    decided 4 Dec): a stainless mending plate (STRAP, 150 x 25 x 2) stands upright in a closed
    slot at mid-thickness, in a pad that thickens the wall out to the rim lip (RIM_OUT) from the
    bottom edge up. The print pauses at the slot's top layer (printed below) to drop the plate
    in. The hook goes through an 8 mm teardrop hole in the PLA and the plate's top hole,
    drilled to 7 mm, so it bears on steel. 2 M4 bolts through the plate's foot hold the wall to
    it: the bowl's weight goes down the wall in compression to the bolts, up the steel to the
    hook, and never pulls the PLA across its layers. The bowl gets a pocket for the hook tip
    (carrier.py, HOOK_POCKETS).
  * the CONTROL BOX opening, a notch up from the bottom edge at CTRL_THETA: the box slides in
    on 2 printed rails screwed inside the wall, its front (display, knob, USB, lead socket)
    flush with the outside; it slides out to sit beside the drum on its lead.

Every segment prints upright on its bottom edge: vertical faces and 45 deg chamfers only.

Writes print/wall/wall_<k>.3mf, print/wall/rail_<side>.3mf, wall_screws.json and
renders/wall_profile.png.  Usage:  python wall.py
"""
import json
import os
import sys

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

WALL_IN, WALL_OUT = 244.5, 249.7
Y_BOT, Y_RIM = -116.0, 51.7
RIM_OUT = 254.8
N_SEG = 8
JOIN0 = 22.5                    # joins at 22.5 + 45 k deg: both hooks fall mid-segment
LEDGE_IN = 230.0                # ledge from here out to the wall
LEDGE_T = 6.0                   # ledge thickness at its inner edge
PIN = (3.2, 4.0)                # pin hole: diameter, depth each side
HOOK_THETA = (-4.6, -175.4)     # from the scan: where the stand's hooks cross the rim
HOOK_Y = 32.7                   # hole centre (19 mm below the rim top; the scan's holes are 17-21 mm)
HOOK_HOLE = 8.0                 # in the PLA: clear of the ~6 mm hook, which bears on the plate's 7 mm hole
STRAP = (25.0, 150.0, 2.0)      # mending plate: width, length, thickness. MEASURE YOURS before printing
STRAP_TOP_HOLE = 12.5           # plate's top hole centre, down from its top end (lines up with HOOK_Y)
STRAP_BOLTS = (12.5, 50.0)      # plate's foot holes used for the M4 bolts, up from its bottom end
STRAP_SLOT = (0.6, 0.4, 1.0)    # slot clearance: width, thickness, length
STRAP_PAD_W = 40.0              # wall pad round the strap: tangential width (out to RIM_OUT, bottom edge up)
M4_CLEAR = 4.5
CTRL_THETA = 90.0               # control box, a quarter turn from the hooks (player's side, assumed)
CTRL_OPEN = (112.0, 49.0)       # opening: width (box + 2), height up from the bottom edge
CTRL_BOX = (110.0, 45.0, 70.0)  # box: width, height, depth (make_view.py)
SCREW_R = 238.0                 # bowl-to-ledge screws, plan radius
INSERT = (4.0, 6.0)             # M3 heat-set insert hole in the bowl piece: diameter, depth
CLEAR = 3.4                     # M3 clearance


def revolve(pts, seg=360):
    """Revolve an (r, y) polygon about the drum axis: a solid with y up."""
    m = CrossSection([pts]).revolve(seg)        # manifold: about the cross-section's y, result z up
    return m.rotate((-90.0, 0.0, 0.0))          # z up -> y up


def wedge(a0, a1, R=400.0):
    """Prism over the plan sector a0..a1 (deg, theta = atan2(z, x)), all heights."""
    th = np.radians(np.linspace(a0, a1, 64))
    poly = [(0.0, 0.0)] + [(R * np.cos(t), R * np.sin(t)) for t in th]
    # extrude along z, then turn so the cross-section's y becomes drum z
    m = CrossSection([poly]).extrude(600.0).translate((0, 0, -300.0))
    return m.rotate((90.0, 0.0, 0.0))            # cross-section y -> drum z (a rotation, not a mirror)


def at(theta, r, y):
    t = np.radians(theta)
    return np.array([r * np.cos(t), y, r * np.sin(t)])


def radial_cyl(theta, y, r0, r1, d, seg=32, teardrop=False):
    """Horizontal cylinder along the radius at theta, from r0 to r1."""
    c = Manifold.cylinder(r1 - r0, d / 2, d / 2, seg)                 # along z
    if teardrop:                    # a square on its corner on top: the hole peaks at 45 deg
        c = c + Manifold.cube((d / 2, d / 2, r1 - r0)).rotate((0, 0, 45))
    c = c.rotate((0, 90, 0))                                          # along x, point still up
    return c.translate((r0, y, 0)).rotate((0, -theta, 0))


def bowl_underside():
    """y of the bowl's common underside at (x, z): the same function carrier.py uses."""
    import make_tiles as MT
    import carrier as CR
    tiles = json.load(open(os.path.join(HERE, "tiles3d.json")))
    sizes = MT.disc_sizes()
    plans = {t["pad"]: MT.plan_tile(t, sizes) for t in tiles}
    seat = {p: -(plans[p]["H"] + CR.TPU_T) for p in plans}
    Dfn, surf = CR.bottom_depth(tiles, plans, seat)
    return CR.underside(surf, Dfn), tiles


def screw_points(tiles):
    """2 bowl-to-ledge screws per outer bowl piece, at the piece's plan centre angle +- 9 deg."""
    import carrier as CR
    cells = CR.plan_cells()
    pts = []
    for t in tiles:
        if t["ring"] != "outer":
            continue
        c = cells[t["pad"]].centroid
        th = np.degrees(np.arctan2(-c.y, c.x))         # plan (x, -z): theta = atan2(z, x)
        for d in (-9.0, 9.0):
            pts.append({"pad": t["pad"], "theta": round(float(th + d), 2)})
    return pts


STRAP_R = (WALL_IN + RIM_OUT) / 2          # plate at mid-thickness of the pad


def strap_ys():
    """y of the plate's top and bottom ends."""
    top = HOOK_Y + STRAP_TOP_HOLE
    return top, top - STRAP[1]


def strap_bolt_ys():
    return [strap_ys()[1] + d for d in STRAP_BOLTS]


def strap_pad():
    """The wall thickened out to the rim lip round the strap, from the bottom edge to under the
    lip's top chamfer: vertical faces only, so the segment still prints upright."""
    x0, y1 = WALL_IN + 0.5, 48.5   # 0.1 below the chamfer's foot (48.6): not edge to edge with the rim
    return Manifold.cube((RIM_OUT - x0, y1 - Y_BOT, STRAP_PAD_W)).translate((x0, Y_BOT, -STRAP_PAD_W / 2))


def strap_slot():
    """Closed slot for the plate (at theta = 0): its 2.4 mm-wide top is the only bridge."""
    top, bot = strap_ys()
    w, t, l = STRAP[0] + STRAP_SLOT[0], STRAP[2] + STRAP_SLOT[1], STRAP[1] + STRAP_SLOT[2]
    return Manifold.cube((t, l, w), True).translate((STRAP_R, (top + bot) / 2, 0))


def build():
    under, tiles = bowl_underside()
    shell = revolve([(WALL_IN, Y_BOT), (WALL_OUT, Y_BOT), (WALL_OUT, 36.0), (RIM_OUT, 36.0 + RIM_OUT - WALL_OUT),
                     (RIM_OUT, 48.6), (RIM_OUT - 3.1, Y_RIM), (WALL_IN, Y_RIM)])
    # ledge: profile with its top at y = 0, then each vertex lifted onto the bowl's underside
    drop = WALL_IN + 0.3 - LEDGE_IN
    ledge = revolve([(LEDGE_IN, -LEDGE_T), (WALL_IN + 0.3, -LEDGE_T - drop), (WALL_IN + 0.3, 0.0), (LEDGE_IN, 0.0)])
    # turned 0.25 deg first: refining splits each 1 deg step in two, and a vertex on a join plane
    # (22.5 + 45 k deg) leaves the cut segment touching itself there (non-manifold in a slicer)
    ledge = ledge.rotate((0.0, 0.25, 0.0)).refine_to_length(4.0).warp_batch(lambda V: np.c_[V[:, 0], V[:, 1] + under(V[:, 0], V[:, 2]), V[:, 2]])
    ring = shell + ledge
    # bottom lip (16 Dec, owner: electronics on a bottom plate with doors, hub_deck.py): the ring
    # plate rests on it, M3 bolts + nuts up through both. Built up from the bottom edge (flat top),
    # so the segment still prints upright; cut away beside the control box (its rails' flanges).
    import hub_deck as HD
    lip = revolve([(HD.LIP_IN, Y_BOT), (WALL_IN + 0.3, Y_BOT), (WALL_IN + 0.3, Y_BOT + HD.LIP_H), (HD.LIP_IN, Y_BOT + HD.LIP_H)])
    lip = lip - Manifold.cube((40.0, HD.LIP_H + 2.0, 2 * HD.CTRL_CUT[0]), True).translate((WALL_IN, Y_BOT + HD.LIP_H / 2, 0)).rotate((0, -CTRL_THETA, 0))
    for th in HD.lip_thetas():
        p_ = at(th, HD.LIP_BOLT_R, 0.0)
        lip = lip - Manifold.cylinder(HD.LIP_H + 2.0, CLEAR / 2, CLEAR / 2, 20).rotate((-90, 0, 0)).translate((p_[0], Y_BOT - 1.0, p_[2]))
    ring = ring + lip
    # hanging straps: pad, closed slot for the plate, hook hole, foot bolt holes
    for th in HOOK_THETA:
        ring = ring + strap_pad().rotate((0, -th, 0))
        ring = ring - strap_slot().rotate((0, -th, 0))
        ring = ring - radial_cyl(th, HOOK_Y, WALL_IN - 5, RIM_OUT + 5, HOOK_HOLE, 48, teardrop=True)
        for yb in strap_bolt_ys():
            ring = ring - radial_cyl(th, yb, WALL_IN - 5, RIM_OUT + 5, M4_CLEAR, 24, teardrop=True)
    # control box opening: a notch up from the bottom edge
    W, Hc = CTRL_BOX[0] + 2.0, CTRL_OPEN[1]
    notch = Manifold.cube((40.0, Hc + 1.0, W), True).translate((WALL_OUT, Y_BOT - 1.0 + (Hc + 1.0) / 2, 0))
    ring = ring - notch.rotate((0, -CTRL_THETA, 0))
    # bowl-to-ledge screws: clearance holes up through the ledge
    scr = screw_points(tiles)
    holes = []
    for s in scr:
        p = at(s["theta"], SCREW_R, 0.0)
        yt = float(under(np.array([p[0]]), np.array([p[2]]))[0])
        s["xyz"] = [round(float(p[0]), 2), round(yt, 2), round(float(p[2]), 2)]
        holes.append(Manifold.cylinder(60.0, CLEAR / 2, CLEAR / 2, 24).rotate((-90, 0, 0)).translate((p[0], yt - 59.0, p[2])))
    ring = ring - Manifold.batch_boolean(holes, OpType.Add)
    # segments and pin holes
    segs = []
    pins = []
    for k in range(N_SEG):
        a = JOIN0 + 45.0 * k
        for (r, y) in ((WALL_IN + 2.6, -100.0), (WALL_IN + 2.6, -40.0), (WALL_IN + 2.6, 20.0), (WALL_OUT + 2.5, 44.0)):
            c = Manifold.cylinder(2 * PIN[1], PIN[0] / 2, PIN[0] / 2, 24).translate((0, 0, -PIN[1]))
            pins.append(c.translate((r, y, 0)).rotate((0, -a, 0)))
    pin_all = Manifold.batch_boolean(pins, OpType.Add)
    for k in range(N_SEG):
        a0 = JOIN0 + 45.0 * (k - 1)
        seg = (ring ^ wedge(a0, a0 + 45.0)) - pin_all
        segs.append(seg)
    # rails: 2 L-bars the box slides on, screwed to the wall's inside either side of the opening
    rails = []
    for side in (-1, 1):
        L_ = CTRL_BOX[2] + 6.0
        zc = side * CTRL_BOX[0] / 2
        bar = (Manifold.cube((L_, 3.0, 10.0), True).translate((0, 0, zc + side * 0.5))        # under the box edge
               + Manifold.cube((L_, 8.0, 3.0), True).translate((0, 2.5, zc + side * 2.5)))    # lip outside it
        bar = bar.translate((WALL_IN - L_ / 2, Y_BOT + 1.5, 0))
        # flange against the wall's inside face beside the opening, 2 M3 screws into inserts
        fl = Manifold.cube((3.0, 40.0, 22.0), True).translate((WALL_IN - 1.6, Y_BOT + 20.0, zc + side * 12.0))
        for yy in (Y_BOT + 10.0, Y_BOT + 32.0):
            fl = fl - Manifold.cylinder(10.0, CLEAR / 2, CLEAR / 2, 16).rotate((0, 90, 0)).translate((WALL_IN - 6.0, yy, zc + side * 15.0))
        bar = bar + fl
        rails.append(bar.rotate((0, -CTRL_THETA, 0)))
    return segs, rails, scr


def main():
    from make_tiles import to_trimesh, print_pose
    segs, rails, scr = build()
    out = os.path.join(HERE, "print", "wall")
    os.makedirs(out, exist_ok=True)
    for k, s in enumerate(segs):
        a = JOIN0 + 45.0 * (k - 1) + 22.5
        m = s.rotate((0, a, 0))                                  # segment centred on +x
        m = m.warp_batch(lambda V: np.c_[V[:, 0], -V[:, 2], V[:, 1]])   # y up -> z up
        bb = m.bounding_box()
        m = m.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]))
        bb = m.bounding_box()
        parts = len(s.decompose())
        to_trimesh(m).export(os.path.join(out, f"wall_{k}.3mf"))
        print(f"wall_{k}: {bb[3]-bb[0]:.0f} x {bb[4]-bb[1]:.0f} x {bb[5]-bb[2]:.0f} mm, {s.volume()/1000:.0f} cm3, {parts} part(s)")
    for side, r in zip(("left", "right"), rails):
        to_trimesh(r).export(os.path.join(out, f"rail_{side}.3mf"))
    json.dump(scr, open(os.path.join(HERE, "wall_screws.json"), "w"), indent=1)
    world = Manifold.batch_boolean(segs, OpType.Add)
    to_trimesh(world).export(os.path.join(out, "wall_world.glb"))
    to_trimesh(Manifold.batch_boolean(rails, OpType.Add)).export(os.path.join(out, "rails_world.glb"))
    print(f"{len(scr)} bowl-to-ledge screws -> wall_screws.json; rails and world meshes in print/wall/")
    top, bot = strap_ys()
    z_pause = top + STRAP_SLOT[2] / 2 - Y_BOT
    print(f"straps: plate y {bot:.1f} to {top:.1f} at r {STRAP_R:.1f}; slot {STRAP[2] + STRAP_SLOT[1]:.1f} mm, "
          f"{Y_RIM - top - STRAP_SLOT[2] / 2:.1f} mm of PLA above, {bot - STRAP_SLOT[2] / 2 - Y_BOT:.1f} below; "
          f"foot bolts at y {', '.join(f'{y:.1f}' for y in strap_bolt_ys())}")
    print(f"  in the segments holding a hook: PAUSE the print at z = {z_pause:.1f} mm (the slot's top) and drop the plate in")


if __name__ == "__main__":
    main()
