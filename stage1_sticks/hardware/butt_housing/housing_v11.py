#!/usr/bin/env python3
"""Stick handle v11 (15 Dec 2026): v10's oval handle and half-lapped stick, held by 2 METAL CROSS PINS.

Owner, 15 Dec: not keen on the TPU bands; a pin into the wood at the front; the small printed pins
(v7) didn't print well: what else closes the two halves? A bigger pin, fitted somehow.

A pin square to the joint (straight down through the cover) can't stop the cover lifting: it
lifts along the pin. So both pins here run ACROSS the handle (along x, parallel to the joint),
through the plastic and the wood, and lifting would have to shear them:
  * REAR PIN, 3 mm, through part 1's side walls and the half-lapped wood, just behind the battery
    (y = -3.0): fixes part 1 to the stick.
  * FRONT PIN, 3 mm, through the cover and the full-round stick at the front (y = +1.5). There
    the cover reaches down past the joint at each side in a lug, to y = -1.5, so the pin has
    plastic all round: fixes the cover to the stick.
  * The cap's skirt clamps both halves at the rear, as before.
Pins: 3 mm steel dowel pins or 3 mm rod cut flush (lengths printed below); an M3 bolt + nyloc
works too. The lap jig guides both holes. No printed pins, no bands, no glue: push the pins out
to open it.

Changes from v10: bands, band grooves and the 2 vertical filament pins removed; the cover covers
the collar's whole top (no 45 deg lip) and drops straight down; the collar's oval is 6 mm (was 3)
so the front pin sits in the oval. Battery bay, wire chamber, board, cap, tether, magnets: as v10.
Usage: python housing_v11.py
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

import housing_v8 as v8
from housing_v8 import (BULK, MAG_P1, MAG_P2, PCB_BOT, PCB_L, POCKET_W, RAIL, SPLIT, TG_D, TG_W,
                        TG_Z0, USB_OVER, WALL, box, circle, cyl, loft, oval, slab,
                        usb_switch_cuts)
from housing_v9 import draw

HERE = os.path.dirname(os.path.abspath(__file__))

BATT = (13.0, 4.8, 38.8)          # battery width (x), thickness (y), length: MEASURE and edit
BATT_CL, TOP_CL = 0.2, 0.4        # round the battery; over it (foam tape)
FLAT = -0.5                       # the half-lap's flat = the battery's underside
CH_R = 6.45                       # stick bore (6.35 + 0.1)

Z_BE = USB_OVER + PCB_L + 0.25    # 22.73 board pocket ends
Z_ST = Z_BE + 3.0                 # 25.73 the stick's end face (wire chamber in front of the board)
BATT_Z0 = Z_ST + 0.5              # battery's rear end
Z_LAP = BATT_Z0 + BATT[2] + 1.0   # the half-lap's shoulder = the bay's front end
COLLAR_OVAL, COLLAR_TAPER = 6.0, 8.0
LIP_R = CH_R + 0.45
Z_END = Z_LAP + COLLAR_OVAL + COLLAR_TAPER

# cross pins along x: (z, y). Holes 3.1 in the plastic, 3.0 in the wood (lap jig).
XPIN_D, XPIN_HOLE = 3.0, 3.1
REAR_PIN = (Z_ST + 6.5, -3.0)     # through part 1 and the half-lapped wood, under the battery
FRONT_PIN = (Z_LAP + 3.0, 1.5)    # through the cover's lugs and the full-round stick
# First print (15 Dec): the rear faces print on the bed, so the 2.15 mm magnet holes closed up
# and the flared first layer stopped the cap going over the spigot. 2 x 1 mm magnets in 2.4 mm
# holes with a lead-in (0.15 mm housing, 0.3 mm cap) (3 mm magnets don't fit beside the USB-C and switch), a 0.4 mm
# chamfer on the spigot's bed edge, and 0.25 mm cap clearance (was 0.15).
MAG_HOLE, MAG_DEPTH, MAG_LEAD = 2.4, 1.15, 0.3
SPIG_CHAMF, CAP_FIT = 0.4, 0.25


def mag_holes(pts, z0=0.0, sign=1, lead=MAG_LEAD):
    """Magnet pockets opening at z0 and going in along sign*z, with a 45 deg lead-in at the mouth."""
    r = MAG_HOLE / 2
    one = (Manifold.cylinder(MAG_DEPTH + 0.05, r, r, 48).translate((0, 0, -0.05))
           + Manifold.cylinder(lead + 0.05, r + lead + 0.05, r, 48).translate((0, 0, -0.05)))
    if sign < 0:
        one = one.rotate((180, 0, 0))
    return v8.union(one.translate((x, y, z0)) for x, y in pts)


def mag_pockets(pts):
    # housing faces: a shallower lead-in, or it meets the spigot chamfer at the face
    return mag_holes(pts, lead=0.15)


def cap_world():
    """v8's cap with the looser skirt and the bigger magnet holes."""
    skirt = oval(v8.SPIG_IN - CAP_FIT).extrude(v8.SPIG_L + 0.2)
    return v8.cap_world() - skirt - mag_holes(MAG_P1 + MAG_P2, 0.0, -1)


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


def interior():
    inner = oval(WALL)
    prof = bay_profile()
    hprof = CrossSection.batch_hull([prof])
    xr = POCKET_W / 2 - RAIL
    pcb = box(-POCKET_W / 2, POCKET_W / 2, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE)
    win = (box(POCKET_W / 2 - 0.05, 20, PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE + 0.1)
           + box(-20, -(POCKET_W / 2 - 0.05), PCB_BOT, SPLIT + 0.01, USB_OVER - 0.05, Z_BE + 0.1))
    under = inner.extrude(Z_BE - BULK).translate((0, 0, BULK)) ^ box(-xr, xr, -20, PCB_BOT + 0.01, 0, 99)
    keep_wall = cyl(30, TG_Z0 + TG_W + 0.4, 199) + oval(TG_D + 0.8).extrude(199)
    over = inner.extrude(Z_ST - BULK).translate((0, 0, BULK)) ^ box(-20, 20, SPLIT - 0.01, 20, 0, 99) ^ keep_wall
    chamber = inner.extrude(Z_ST - Z_BE).translate((0, 0, Z_BE))
    to_bay = Manifold.batch_hull([slab(inner, Z_ST - 0.01), slab(hprof, Z_ST + 2.4)])   # 45 deg roof
    bay = prof.extrude(Z_LAP - Z_ST + 0.01).translate((0, 0, Z_ST))
    to_stick = Manifold.batch_hull([slab(hprof, Z_LAP), slab(circle(CH_R), Z_LAP + 2.4)])
    bore = cyl(CH_R, Z_LAP, Z_END + 1)
    usb_drop = box(-v8.USB_CUT[0] / 2, v8.USB_CUT[0] / 2, SPLIT - 0.01, v8.USB_Y, -1, BULK + 0.2)
    return pcb + win + under + over + chamber + to_bay + bay + to_stick + bore + usb_switch_cuts() + usb_drop


def xpin(zy, d, length=30.0):
    z, y = zy
    return Manifold.cylinder(length, d / 2, d / 2, 48).rotate((0, 90, 0)).translate((-length / 2, y, z))


LUG_CL = 0.2        # clearance round the lug in part 1's notch (first print: zero, and it jammed)


def lug_solid(grow=0.0):
    """The two lugs, ends at 45 deg so neither the lug's rear end (on the cover) nor the roof of
    part 1's notch is a flat overhang when the parts print standing up. grow: offset for the notch."""
    z, _ = FRONT_PIN
    z0, z1, d = z - LUG[0] / 2, z + LUG[0] / 2, SPLIT - LUG[1]
    prof = CrossSection([[(z0, SPLIT + 0.01), (z0 + d, LUG[1]), (z1, LUG[1]), (z1 + d, SPLIT + 0.01)]])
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
    return (outer_body() - interior() - cover_zone(LUG_CL) - mag_pockets(MAG_P1)
            - xpin(REAR_PIN, XPIN_HOLE))


def part2():
    return (outer_body() ^ cover_zone()) - interior() - mag_pockets(MAG_P2) - xpin(FRONT_PIN, XPIN_HOLE)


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
    things = p1 + v8.board() + v8.switch() + battery() + stick()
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


if __name__ == "__main__":
    p1, p2 = part1(), part2()
    for m, n in ((p1, "housing_v11_part1.stl"), (p2, "housing_v11_part2.stl"),
                 (part3(), "housing_v11_part3.stl"), (v8.part4(), "housing_v11_part4.stl")):
        v8.save(m, n)
    # what goes to the printer: the halves lifted onto a raft, ribs and snap-off posts (print_base.py)
    import print_base
    v8.save(print_base.with_base(p1), "housing_v11_part1_print.stl")
    v8.save(print_base.with_base(p2), "housing_v11_part2_print.stl")
    checks(p1, p2)
    draw([("part 1", p1, "dimgray"), ("cover", p2, "lightsteelblue"), ("cap", cap_world(), "steelblue"),
          ("board", v8.board(), "forestgreen"), ("switch", v8.switch(), "gold"),
          ("stick", stick(), "burlywood"), ("battery", battery(), "royalblue"), ("pins", pins(), "red")],
         [0.5, 12.0, REAR_PIN[0], Z_ST + 25, FRONT_PIN[0]], "housing_v11_sections.png", "v11")
