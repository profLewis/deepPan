#!/usr/bin/env python3
"""Stick handle v13 (15 Dec 2026): v12 plus one M3 screw clamping the cover down at the USB end.

Owner, 15 Dec: the v12 print is still loose at the USB end; the cover can flap up (only the cap
and magnets hold it there; the front pin holds the other end). A plain vertical pin can't stop
that (the cover lifts along it), so: ONE M3 x 12 COUNTERSUNK MACHINE SCREW (owner's kit) into an
M3 x 4 x 5 mm BRASS HEAT-SET INSERT (owner's), straight down the middle between the board and the
battery:
  * the insert is pressed (soldering iron) into part 1's post from the split face: 4.1 mm hole,
    5 mm deep (1 mm for melt), then a clearance hole on below for the screw's tip;
  * head countersunk into the top of the cover, 1 mm below the surface (under the tape);
  * a post round the screw through the wire chamber; the battery leads pass either side of it.
The wire chamber grows from 3.0 to about 7.5 mm, so the handle is about 4.5 mm longer; everything
from the stick's end forward (pins, half-lap, battery bay, collar) keeps its position relative to
the stick, so lap_jig.stl and pins_v12.stl still fit. Printed front-end down as v12: the post's
underside (in print) is a 45 deg teardrop, the screw hole a teardrop, the post's undersides are
full 45 deg teardrops (a flat there was a floating cantilever).
Usage: python housing_v13.py
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

import housing_v8 as v8
from housing_v8 import (BULK, MAG_P2, PCB_BOT, PCB_L, POCKET_W, RAIL, SPLIT, TG_D, TG_W,
                        TG_Z0, USB_OVER, WALL, box, circle, cyl, loft, oval, slab)
from housing_v9 import draw

HERE = os.path.dirname(os.path.abspath(__file__))

BATT = (13.0, 4.8, 38.8)          # battery width (x), thickness (y), length: MEASURE and edit
BATT_CL, TOP_CL = 0.2, 0.4        # round the battery; over it (foam tape)
FLAT = -0.5                       # the half-lap's flat = the battery's underside
CH_R = 6.45                       # stick bore (6.35 + 0.1)

Z_BE = USB_OVER + PCB_L + 0.25    # 22.73 board pocket ends
# M3 screw at the USB end (v13): axis along y at (x = 0, z = SCREW_Z), into a heat-set insert
M3_CLEAR, M3_HEAD, M3_LEN = 3.3, 6.0, 12.0     # clearance hole; countersunk head dia (90 deg); length incl. head
INS_HOLE, INS_L = 4.1, 4.0                     # M3 x 4 long x 5 OD brass insert (owner's): 4.1 hole
INS_EXTRA = 1.0                                # hole deeper than the insert, for melt
FLARE_R = 4.3                                  # post radius under the roof: head recess (3.1) + 1.2
HEAD_SINK = 1.0                                # head top below the cover's surface
POST_R1 = INS_HOLE / 2 + 1.0                   # part 1's post round the insert
POST_R2 = 2.8                                  # the cover's post round the screw
TEAR_CUT = POST_R1 * 0.415                     # teardrops (45 deg undersides in print) run to a point: a flat
                                               # there was a floating cantilever (Bambu's check)
WEB_TOP = -3.0                                 # top of the web across part 1's floor at the post
SCREW_Z = USB_OVER + PCB_L + 0.1 + POST_R1     # 25.83: the post starts at the board stops
Z_ST = SCREW_Z + POST_R1 + TEAR_CUT + 0.2      # the stick's end face
BATT_Z0 = Z_ST + 0.5              # battery's rear end
Z_LAP = BATT_Z0 + BATT[2] + 1.0   # the half-lap's shoulder = the bay's front end
COLLAR_OVAL, COLLAR_TAPER = 6.0, 8.0
LIP_R = CH_R + 0.85               # collar tip: 0.85 mm wall, it stands on the bed (v11: 0.45)
Z_END = Z_LAP + COLLAR_OVAL + COLLAR_TAPER

# cross pins along x: (z, y). Holes 3.1 in the plastic, 3.0 in the wood (lap jig).
XPIN_D, XPIN_HOLE = 3.0, 3.1
REAR_PIN = (Z_ST + 6.5, -3.0)     # through part 1 and the half-lapped wood, under the battery
FRONT_PIN = (Z_LAP + 3.0, 1.5)    # through the cover's lugs and the full-round stick
# First print (15 Dec): the rear faces print on the bed, so the 2.15 mm magnet holes closed up
# and the flared first layer stopped the cap going over the spigot. 2 x 1 mm magnets in 2.4 mm
# holes with a lead-in (0.15 mm housing, 0.3 mm cap) (3 mm magnets don't fit beside the USB-C and switch), a 0.4 mm
# chamfer on the spigot's bed edge, and 0.25 mm cap clearance (was 0.15).
MAG_HOLE, MAG_DEPTH, MAG_LEAD = 2.4, 1.15, 0.3      # 2 x 1 mm magnets (cover)
MAG3_HOLE = 3.3                                     # 3 x 1 mm magnets (part 1: room now the switch is gone)
MAG_P1 = [(-3.7, -3.3), (3.7, -3.3)]                # 0.7 mm wall round 3.3 holes
SPIG_CHAMF, CAP_FIT = 0.4, 0.25


def mag_holes(pts, z0=0.0, sign=1, lead=MAG_LEAD, hole=MAG_HOLE):
    """Magnet pockets opening at z0 and going in along sign*z, with a 45 deg lead-in at the mouth."""
    r = hole / 2
    one = (Manifold.cylinder(MAG_DEPTH + 0.05, r, r, 48).translate((0, 0, -0.05))
           + Manifold.cylinder(lead + 0.05, r + lead + 0.05, r, 48).translate((0, 0, -0.05)))
    if sign < 0:
        one = one.rotate((180, 0, 0))
    return v8.union(one.translate((x, y, z0)) for x, y in pts)


def mag_pockets(pts, hole=MAG_HOLE):
    # housing faces: a shallower lead-in, or it meets the spigot chamfer at the face
    return mag_holes(pts, lead=0.15, hole=hole)


def usb_cut():
    """The USB-C opening only (v11 also cut the switch recess and slot)."""
    return v8.stadium(*v8.USB_CUT).extrude(BULK + 1.2).translate((0, v8.USB_Y, -1))


def cap_world():
    """v8's cap without the switch-knob pocket, looser skirt, holes for 3 mm (part 1) and 2 mm
    (cover) magnets."""
    import math
    zc = -v8.CAP_T + v8.CAP_FIL
    st = [(-v8.CAP_T, oval(2 * v8.CAP_FIL - math.sqrt(2) * v8.CAP_FIL))]
    for a in np.linspace(-45, 0, 12):
        st.append((zc + v8.CAP_FIL * math.sin(math.radians(a)),
                   oval(v8.CAP_FIL * (1 - math.cos(math.radians(a))) + 1e-4)))
    zg, w, d = -v8.CAP_GROOVE[0], v8.CAP_GROOVE[1], v8.CAP_GROOVE[2]
    st += [(zg - w / 2 - d, oval()), (zg - w / 2, oval(d)), (zg + w / 2, oval(d)), (zg + w / 2 + d, oval()),
           (v8.SPIG_L - 0.1, oval())]
    skirt = oval(v8.SPIG_IN - CAP_FIT).extrude(v8.SPIG_L + 0.2)
    cap = (loft(st) - skirt - mag_holes(MAG_P1, 0.0, -1, hole=MAG3_HOLE)
           - mag_holes(MAG_P2, 0.0, -1))
    return cap + cap_key() - cap_text()


# ---------------------------------------------------------------- cap key and lettering (owner, 15 Dec)
KEY_W, KEY_H, KEY_CL = 2.0, 0.6, 0.2     # notch in part 1's spigot (bottom centre); rib on the cap's skirt


def cap_key():
    """A rib inside the cap's skirt at the bottom, so the cap only goes on one way up (upside down
    its 3 mm magnet holes would meet the cover's 2 mm magnets, repelling)."""
    yb = bottom_y(0) + v8.SPIG_IN                # the spigot's bottom surface at x = 0
    w = KEY_W - 2 * KEY_CL
    rib = box(-w / 2, w / 2, yb - CAP_FIT - 0.5, yb + KEY_H - KEY_CL, 0.0, v8.SPIG_L)
    return rib ^ oval().extrude(v8.SPIG_L)


def key_notch():
    yb = bottom_y(0) + v8.SPIG_IN
    return box(-KEY_W / 2, KEY_W / 2, yb - 2, yb + KEY_H, -1, v8.SPIG_L + 0.05)


TEXT = [("\u00a9 2027", 5.0), ("Timbaloo", 2.4), ("Ltd", -0.1)]   # line, centre y (x size / 2)
TEXT_SIZE, TEXT_DEPTH = 1.8, 0.3


def cap_text():
    """Engraved on the cap's inner face (z = 0, read looking at it from the housing side), between
    the magnets; on top when the cap prints."""
    from manifold3d import FillRule
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    out = []
    for line, yc in TEXT:
        polys = [p for p in TextPath((0, 0), line, size=TEXT_SIZE, prop=fp).to_polygons() if len(p) > 2]
        cs = CrossSection(polys, FillRule.EvenOdd)
        b = cs.bounds()
        out.append(cs.translate((-(b[0] + b[2]) / 2, yc * TEXT_SIZE / 2 - (b[1] + b[3]) / 2)))
    t = out[0]
    for c in out[1:]:
        t = t + c
    return t.extrude(TEXT_DEPTH + 0.05).translate((0, 0, -TEXT_DEPTH))


def part3():
    return cap_world().translate((0, 0, v8.CAP_T))


LUG = (8.0, -1.5)                 # the cover's lugs: length along z, how far down they reach (y)


def bay_profile():
    bw = BATT[0] / 2 + BATT_CL
    bay = CrossSection.square((2 * bw, BATT[1] + BATT_CL + TOP_CL + 0.1)).translate((-bw, FLAT - 0.1))
    lower = circle(CH_R) ^ CrossSection.square((20, 20)).translate((-10, FLAT - 20 + 0.01))
    return lower + bay


def outer_body():
    st = [(0, oval(v8.SPIG_IN + SPIG_CHAMF)), (SPIG_CHAMF, oval(v8.SPIG_IN)), (v8.SPIG_L, oval(v8.SPIG_IN)), (v8.SPIG_L + v8.CHAMF, oval()),
          (TG_Z0, oval()), (TG_Z0 + TG_D, oval(TG_D)), (TG_Z0 + TG_W - TG_D, oval(TG_D)),
          (TG_Z0 + TG_W, oval()), (Z_LAP + COLLAR_OVAL, oval()), (Z_END, circle(LIP_R))]
    return loft(st)


PCB_FRONT = USB_OVER + PCB_L       # 22.48: the board's front edge
STOP_X = 6.6                       # board stops: inner x edge (the middle stays clear for the leads)


def board_stops():
    """A block at each front corner of the board pocket (part 1), from below the rails to the
    split, so the USB plug can't push the board forward: it bears on the board's front edge for
    |x| from 6.6 to 8.9. Ends before the stick's end face. Its far face (down, when printed -z up)
    slopes about 45 deg from the side wall."""
    z0, z1 = PCB_FRONT + 0.1, Z_ST - 0.1
    y0, y1 = PCB_BOT - 1.2, SPLIT - 0.01
    xw = 9.5
    right = Manifold.batch_hull([box(xw - 0.01, xw, y0, y1, z0, z1),
                                 box(STOP_X, STOP_X + 0.01, y0, y1, z0, z0 + 0.3)])
    return right + right.mirror((1, 0, 0))


def top_y(x=0.0):
    """The outer oval's top at x (superellipse)."""
    t = abs(x) / v8.A
    return v8.YC + v8.B * (1 - t ** v8.N) ** (1 / v8.N)


def bottom_y(x=0.0):
    t = abs(x) / v8.A
    return v8.YC - v8.B * (1 - t ** v8.N) ** (1 / v8.N)


def _tear(r, z, cut):
    """Circle r at (0, z) in (x, z), with a 45 deg point toward +z (down when printed -z up),
    cut flat at z + r + cut."""
    t = CrossSection.batch_hull([circle(r, 0, z),
                                 CrossSection.square((0.02, 0.02)).translate((-0.01, z + r * 1.414 - 0.02))])
    return t ^ CrossSection.square((2 * r + 2, 2 * r + cut + 1)).translate((-r - 1, z - r - 1))


def _along_y(cs, y0, y1):
    """A cross-section in (x, z) extruded along y from y0 to y1."""
    return cs.extrude(y1 - y0).rotate((90, 0, 0)).translate((0, y1, 0))


def screw_post():
    """Solid kept inside the wire chamber: part 1's post (bottom wall up to the split, round the
    insert) and the cover's post (split up to the top, round the screw). The battery leads pass
    either side."""
    z = SCREW_Z
    p1 = _along_y(_tear(POST_R1, z, TEAR_CUT), -10, SPLIT + 0.01)
    p2 = _along_y(_tear(POST_R2, z, TEAR_CUT), SPLIT - 0.01, 10)
    # a web across part 1's floor ties the post to both side walls: printed -z up its underside is a
    # bridge from wall to wall, so the post isn't a 7 mm peg off the floor (Bambu: floating
    # cantilever). The leads pass above it (y > WEB_TOP).
    web = box(-20, 20, -20, WEB_TOP, z - POST_R1, z + POST_R1 + TEAR_CUT)
    # 16 Dec (first print): the head's recess (6.2 mm) was wider than the 5.6 mm post and cut the
    # ~1 mm roof right through, leaving the post joined to the cover by a sliver: the screw clamped
    # the post, not the cover. The post now flares at 45 deg to FLARE_R under the roof, so the
    # recess and countersink sit in solid plastic merged with the roof (teardrops, so it prints).
    y_top = top_y(0)
    y0 = y_top - HEAD_SINK - (M3_HEAD / 2 + 0.1 - M3_CLEAR / 2) - (FLARE_R - POST_R2) - 0.4
    slab_at = lambda r, y: _along_y(_tear(r, z, r * 0.415), y, y + 0.02)
    flare = Manifold.batch_hull([slab_at(POST_R2, y0), slab_at(FLARE_R, y0 + (FLARE_R - POST_R2))])
    flare += _along_y(_tear(FLARE_R, z, FLARE_R * 0.415), y0 + (FLARE_R - POST_R2), 10)
    flare -= box(-BATT[0] / 2 - 0.3, BATT[0] / 2 + 0.3, FLAT - 1, FLAT + BATT[1] + 0.3, BATT_Z0 - 0.3, BATT_Z0 + BATT[2])
    return p1 + p2 + web + flare


def screw_cuts():
    """Insert hole from the split face down into part 1; clearance hole (teardrop toward -z, up in
    print) through the cover and on below the insert for the screw's tip; countersink and head
    recess in the cover's top."""
    z = SCREW_Z
    yt = top_y(0) - HEAD_SINK                   # head's top
    r = M3_CLEAR / 2
    hole2d = CrossSection.batch_hull([circle(r, 0, z),
                                      CrossSection.square((0.02, 0.02)).translate((-0.01, z - r * 1.414))])
    y_tip = yt - M3_LEN
    hole = _along_y(hole2d, y_tip - 0.4, 15)
    ins = _along_y(circle(INS_HOLE / 2, 0, z), SPLIT - INS_L - INS_EXTRA, SPLIT + 0.01)
    hr = M3_HEAD / 2 + 0.1
    sink = (Manifold.cylinder(hr - r + 0.01, r, hr, 48).translate((0, 0, -(hr - r)))      # cone, wide at top
            + Manifold.cylinder(5, hr, hr, 48))                                           # recess above
    sink = sink.rotate((-90, 0, 0)).translate((0, yt, z))        # axis +z -> +y
    return hole + ins + sink


def interior():
    inner = oval(WALL)
    prof = bay_profile()
    hprof = CrossSection.batch_hull([prof])
    xr = POCKET_W / 2 - RAIL
    pcb = box(-POCKET_W / 2, POCKET_W / 2, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE)
    win = (box(POCKET_W / 2 - 0.05, 20, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE + 0.1)
           + box(-20, -(POCKET_W / 2 - 0.05), PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE + 0.1))
    # cavity under the board; its rear end slopes 45 deg (printed -z up it would be a 16 mm bridge)
    u = inner ^ CrossSection.square((2 * xr, 20)).translate((-xr, PCB_BOT + 0.01 - 20))
    u_top = u ^ CrossSection.square((2 * xr, 0.5)).translate((-xr, PCB_BOT + 0.01 - 0.5))
    depth = PCB_BOT - u.bounds()[1]
    under = (Manifold.batch_hull([slab(u_top, BULK), slab(u, BULK + depth)])
             + u.extrude(Z_BE - BULK - depth).translate((0, 0, BULK + depth)))
    keep_wall = cyl(30, TG_Z0 + TG_W + 0.4, 199) + oval(TG_D + 0.8).extrude(199)
    over = inner.extrude(Z_ST - BULK).translate((0, 0, BULK)) ^ box(-20, 20, SPLIT - 0.01, 20, 0, 99) ^ keep_wall
    chamber = inner.extrude(Z_ST - Z_BE).translate((0, 0, Z_BE))
    to_bay = Manifold.batch_hull([slab(inner, Z_ST - 0.01), slab(hprof, Z_ST + 2.4)])   # 45 deg roof
    bay = prof.extrude(Z_LAP - Z_ST + 0.01).translate((0, 0, Z_ST))
    to_stick = Manifold.batch_hull([slab(hprof, Z_LAP), slab(circle(CH_R), Z_LAP + 2.4)])
    # the bay's ceiling ramps up to the round bore before the shoulder (no flat step, printed -z up);
    # the battery ends 1 mm before the shoulder, so the ramp clears it
    ramp = Manifold.batch_hull([slab(hprof, Z_LAP - 1.7), slab(CrossSection.batch_hull([hprof, circle(CH_R)]), Z_LAP + 0.01)])
    bore = cyl(CH_R, Z_LAP, Z_END + 1)
    usb_drop = box(-v8.USB_CUT[0] / 2, v8.USB_CUT[0] / 2, SPLIT - 0.01, v8.USB_Y, -1, BULK + 0.2)
    return (pcb + win + under + over + chamber + to_bay + bay + to_stick + ramp + bore + usb_cut() + usb_drop) - board_stops() - screw_post()


def xpin(zy, d, length=30.0, tear=False):
    """A pin (or its hole) along x. tear: teardrop hole, tip toward -z (up when printed front-end down)."""
    z, y = zy
    c = Manifold.cylinder(length, d / 2, d / 2, 48).rotate((0, 90, 0)).translate((-length / 2, y, z))
    if tear:
        tip = box(-length / 2, length / 2, y - 0.01, y + 0.01, z - d / 2 * 1.414 - 0.01, z - d / 2 * 1.414)
        c = Manifold.batch_hull([c, tip])
    return c


LUG_CL = 0.2        # clearance round the lug in part 1's notch (first print: zero, and it jammed)


def lug_solid(grow=0.0):
    """The two lugs, ends at 45 deg so neither the lug's front end (on the cover) nor the roof of
    part 1's notch is a flat overhang when the parts print front-end down (-z up). grow: offset
    for the notch."""
    z, _ = FRONT_PIN
    d = SPLIT - LUG[1]
    z0, z1 = z - LUG[0] / 2 + d / 2, z + LUG[0] / 2 + d / 2
    prof = CrossSection([[(z0, LUG[1]), (z1 - d, LUG[1]), (z1, SPLIT + 0.01), (z0 - d, SPLIT + 0.01)]])
    if grow:
        prof = prof.offset(grow, v8.JoinType.Miter)
    pts = [(x, y, zz) for zz, y in prof.to_polygons()[0] for x in (CH_R + 0.05, 20)]
    right = Manifold.hull_points(pts)
    return right + right.mirror((1, 0, 0))


def cover_zone(grow=0.0):
    """Above the split; plus a lug each side of the stick round the front pin (vertical inner
    faces just outside the stick, so the cover still drops straight down)."""
    return box(-20, 20, SPLIT, 20, -1, Z_END + 1) + lug_solid(grow)


def part1():
    return (outer_body() - interior() - screw_cuts() - key_notch() - cover_zone(LUG_CL) - mag_pockets(MAG_P1, MAG3_HOLE)
            - xpin(REAR_PIN, XPIN_HOLE, tear=True))


def part2():
    return ((outer_body() ^ cover_zone()) - interior() - screw_cuts() - mag_pockets(MAG_P2)
            - xpin(FRONT_PIN, XPIN_HOLE, tear=True))


# ---------------------------------------------------------------- stick, battery, pins (drawing)
def stick(length=80.0):
    s = cyl(v8.WOOD_R, Z_ST, Z_ST + length)
    return s - box(-10, 10, FLAT, 10, Z_ST - 1, Z_LAP) - xpin(REAR_PIN, XPIN_D) - xpin(FRONT_PIN, XPIN_D)


def battery():
    return box(-BATT[0] / 2, BATT[0] / 2, FLAT, FLAT + BATT[1], BATT_Z0, BATT_Z0 + BATT[2])


def pin_length(zy):
    """The outer body's width along the pin's line: the pin's length to sit flush."""
    sec = outer_body().slice(zy[0])
    probe = CrossSection.square((40, 0.05)).translate((-20, zy[1] - 0.025))
    return (sec ^ probe).area() / 0.05


def pins():
    return xpin(REAR_PIN, XPIN_D, pin_length(REAR_PIN)) + xpin(FRONT_PIN, XPIN_D, pin_length(FRONT_PIN))


def checks(p1, p2):
    cap = cap_world()
    print("overlaps (mm3): halves %.3f; cap %.3f %.3f; stick %.3f; battery %.3f; board %.3f" % (
        (p1 ^ p2).volume(), (p1 ^ cap).volume(), (p2 ^ cap).volume(),
        ((p1 + p2) ^ stick()).volume(), ((p1 + p2) ^ battery()).volume(), ((p1 + p2) ^ v8.board()).volume()))
    things = p1 + v8.board() + battery() + stick()
    worst = max((p2.translate((0, d, 0)) ^ things).volume() for d in np.linspace(0, 10, 41))
    print(f"cover lifted straight 0-10 mm (no pin): worst overlap {worst:.3f} mm3 (0 = drops straight on)")
    for name, zy, part in (("rear", REAR_PIN, p1), ("front", FRONT_PIN, p2)):
        z, y = zy
        # plastic the pin bears in, each side: along its top and bottom lines (the oval's flank
        # curves in, so the pin comes out through a sloping face)
        sec = part.slice(z)
        bear = []
        for dy in (-XPIN_HOLE / 2 - 0.05, XPIN_HOLE / 2 + 0.05):
            line = CrossSection.square((20, 0.02)).translate((0, y + dy - 0.01))
            bear.append((sec ^ line).area() / 0.02)
        wood = (v8.WOOD_R - abs(y) - XPIN_D / 2) if name == "front" else FLAT - (y + XPIN_D / 2)
        print(f"  {name} pin: length {pin_length(zy):.1f} mm; bears in {min(bear):.1f}-{max(bear):.1f} mm of plastic "
              f"each side; wood between it and the {'stick top' if name == 'front' else 'flat'} {wood:.2f} mm")
    print(f"handle: rear face to battery front {Z_LAP:.1f} mm, overall {Z_END:.1f} + cap {v8.CAP_T}; "
          f"half-lap {Z_LAP - Z_ST:.1f} mm; pins {REAR_PIN[0] - Z_ST:.1f} and {FRONT_PIN[0] - Z_ST:.1f} mm "
          f"from the stick's end, at y = {REAR_PIN[1]} and {FRONT_PIN[1]}")


def print_pose(m):
    """Front end down on the bed, rear face up: rotate 180 deg about x (y and z flip), z from 0."""
    r = m.rotate((180, 0, 0))
    return r.translate((0, 0, -r.bounding_box()[2]))


if __name__ == "__main__":
    p1, p2 = part1(), part2()
    for m, n in ((p1, "housing_v13_part1.stl"), (p2, "housing_v13_part2.stl"),
                 (part3(), "housing_v13_part3.stl"), (v8.part4(), "housing_v13_part4.stl")):
        v8.save(m, n)
    # what goes to the printer: each half front-end down on a seat ring and domed posts
    import print_base
    v8.save(print_base.with_ring_base(print_pose(p1)), "housing_v13_part1_print.stl")
    v8.save(print_base.with_ring_base(print_pose(p2)), "housing_v13_part2_print.stl")
    checks(p1, p2)
    draw([("part 1", p1, "dimgray"), ("cover", p2, "lightsteelblue"), ("cap", cap_world(), "steelblue"),
          ("board", v8.board(), "forestgreen"),
          ("stick", stick(), "burlywood"), ("battery", battery(), "royalblue"), ("pins", pins(), "red")],
         [0.5, 12.0, SCREW_Z, REAR_PIN[0], Z_ST + 25, FRONT_PIN[0]], "housing_v13_sections.png", "v13")
