#!/usr/bin/env python3
"""Stick handle v10 (14 Dec 2026): oval cradle over board AND battery; stick half-lapped; banded cover.

Owner, 14 Dec: rather than a slit, cut half the stick away for the battery (as version B); make
the end piece a handle of the oval shape running on to the end of the battery compartment
(covered in tape); battery and board firmly held; a few pins into the wood; close the upper
shell to the lower firmly with suitable parts (the v7 pins didn't work).

  * Oval 18.6 x 15.0 (as v8) from the rear face to past the battery, then a collar round the
    full stick tapering to a lip.
  * Stick half-lapped to a flat 0.5 mm below its axis for the battery's length; its end face
    3 mm in front of the board (a wire chamber: the leads drop from the battery's end to the
    space under the board). It goes in through the collar from the front.
  * STICK TO PART 1: 2 pins of 1.75 mm filament, up through part 1's floor and the wood to the
    flat (under the battery, which keeps them in). `lap_jig.stl` guides their holes.
  * BATTERY: bay = battery + 0.2 a side; 0.4 mm over it for a strip of foam tape, so the cover
    presses it down. BOARD: on part 1's ledges, the cover's split face on its top edges.
  * COVER TO PART 1: the cover's front goes under a 45 deg lip on the collar (it goes on
    diagonally, forward and down, and can't lift there); two TPU bands (part 5), 0.4 mm
    undersize, in grooves round the battery section; the cap's skirt at the rear. No pins.
  * Cap, tether, magnets, bulkhead, switch: as v8 (imported).

Print parts 1 and 2 standing on the rear face, cap flat end down, tether and bands flat (TPU).
Usage: python housing_v10.py
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

import housing_v8 as v8
from housing_v8 import (A, BULK, MAG_P1, MAG_P2, PCB_BOT, PCB_L, POCKET_W, RAIL, SPLIT, TG_D, TG_W,
                        TG_Z0, USB_OVER, WALL, YC, box, circle, cyl, loft, mag_pockets, oval, slab,
                        usb_switch_cuts)
from housing_v9 import draw

HERE = os.path.dirname(os.path.abspath(__file__))

BATT = (13.0, 4.8, 38.8)          # battery width (x), thickness (y), length: MEASURE and edit
BATT_CL, TOP_CL = 0.2, 0.4        # round the battery; over it (foam tape)
FLAT = -0.5                       # the half-lap's flat = the battery's underside
CH_R = 6.45                       # stick bore (6.35 + 0.1)

Z_BE = USB_OVER + PCB_L + 0.25    # 22.73 board pocket ends
Z_ST = Z_BE + 3.0                 # 25.73 the stick's end face
BATT_Z0 = Z_ST + 0.5              # battery's rear end
Z_LAP = BATT_Z0 + BATT[2] + 1.0   # the half-lap's shoulder = the bay's front end (1 mm: the cover goes on clear)
COLLAR_OVAL, COLLAR_TAPER = 3.0, 8.0
LIP_R = CH_R + 0.45
Z_END = Z_LAP + COLLAR_OVAL + COLLAR_TAPER
COVER_TIP = 5.0                   # the cover's 45 deg front face stops this far past Z_LAP

PIN_D = 1.95                      # 1.75 filament pins, holes in part 1
PIN_S = (6.0, Z_LAP - Z_ST - 6.0) # pin positions from the stick's end
BAND_W, BAND_D, BAND_T, BAND_SQ = 3.2, 0.25, 1.0, 0.4   # groove width, depth; band thickness, undersize
BAND_Z = (BATT_Z0 + 9.0, Z_LAP - 9.0)


def bay_profile():
    """Battery-section bore: lower half of the stick's circle + the battery bay."""
    bw = BATT[0] / 2 + BATT_CL
    bay = CrossSection.square((2 * bw, BATT[1] + BATT_CL + TOP_CL + 0.1)).translate((-bw, FLAT - 0.1))
    lower = circle(CH_R) ^ CrossSection.square((20, 20)).translate((-10, FLAT - 20 + 0.01))
    return lower + bay


def outer_body():
    st = [(0, oval(v8.SPIG_IN)), (v8.SPIG_L, oval(v8.SPIG_IN)), (v8.SPIG_L + v8.CHAMF, oval()),
          (TG_Z0, oval()), (TG_Z0 + TG_D, oval(TG_D)), (TG_Z0 + TG_W - TG_D, oval(TG_D)),
          (TG_Z0 + TG_W, oval())]
    for zb in BAND_Z:                                      # band grooves, 45 deg sides
        z0 = zb - BAND_W / 2
        st += [(z0 - BAND_D, oval()), (z0, oval(BAND_D)), (z0 + BAND_W, oval(BAND_D)), (z0 + BAND_W + BAND_D, oval())]
    st += [(Z_LAP + COLLAR_OVAL, oval()), (Z_END, circle(LIP_R))]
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
    keep_wall = cyl(30, TG_Z0 + TG_W + 0.4, 99) + oval(TG_D + 0.8).extrude(99)
    over = inner.extrude(Z_ST - BULK).translate((0, 0, BULK)) ^ box(-20, 20, SPLIT - 0.01, 20, 0, 99) ^ keep_wall
    chamber = inner.extrude(Z_ST - Z_BE).translate((0, 0, Z_BE))
    to_bay = Manifold.batch_hull([slab(inner, Z_ST - 0.01), slab(hprof, Z_ST + 2.4)])   # 45 deg roof
    bay = prof.extrude(Z_LAP - Z_ST + 0.01).translate((0, 0, Z_ST))
    to_stick = Manifold.batch_hull([slab(hprof, Z_LAP), slab(circle(CH_R), Z_LAP + 2.4)])
    bore = cyl(CH_R, Z_LAP, Z_END + 1)
    # the cover's USB-C opening runs straight down to the split, so the cover drops on over the plug
    usb_drop = box(-v8.USB_CUT[0] / 2, v8.USB_CUT[0] / 2, SPLIT - 0.01, v8.USB_Y, -1, BULK + 0.2)
    return pcb + win + under + over + chamber + to_bay + bay + to_stick + bore + usb_switch_cuts() + usb_drop


def cover_zone():
    """Above the split, ending in a 45 deg face that leans BACK as it rises: the collar's lip comes
    over the cover's front, so the cover goes on diagonally (forward and down) and can't lift there."""
    return Manifold.batch_hull([box(-20, 20, SPLIT, SPLIT + 0.01, -1, Z_LAP + COVER_TIP),
                                box(-20, 20, SPLIT + 12, SPLIT + 12.01, -1, Z_LAP + COVER_TIP - 12)])


def part1():
    return outer_body() - interior() - cover_zone() - mag_pockets(MAG_P1) - pins_vertical()


def part2():
    # the cover's front fingers (under the collar's lip) stay outside the bay's width, so they
    # pass clear of the battery's corners as the cover goes on diagonally
    bw = BATT[0] / 2 + BATT_CL
    trim = box(-bw, bw, SPLIT - 1, 20, Z_LAP - 0.01, Z_LAP + COVER_TIP + 1)
    return (outer_body() ^ cover_zone()) - interior() - mag_pockets(MAG_P2) - trim


def pins_vertical(r=PIN_D / 2, y0=-20.0, y1=FLAT + 0.01):
    return Manifold.batch_boolean([Manifold.cylinder(y1 - y0, r, r, 32).rotate((-90, 0, 0))
                                   .translate((0, y0, Z_ST + s)) for s in PIN_S], 0)


def band(squeeze=BAND_SQ):
    """TPU band for a groove: oval ring, inside = groove floor less `squeeze`."""
    ins = BAND_D + squeeze
    return (oval(ins - BAND_T) - oval(ins)).extrude(BAND_W - 0.2)


def part5():
    """Both bands side by side, flat."""
    b = band()
    return b + b.translate((2 * A + 3, 0, 0))


# ---------------------------------------------------------------- stick, battery (drawing)
def stick(length=80.0):
    s = cyl(v8.WOOD_R, Z_ST, Z_ST + length)
    return s - box(-10, 10, FLAT, 10, Z_ST - 1, Z_LAP) - pins_vertical(1.0, -10, FLAT + 0.01)


def battery():
    return box(-BATT[0] / 2, BATT[0] / 2, FLAT, FLAT + BATT[1], BATT_Z0, BATT_Z0 + BATT[2])


def pins():
    return pins_vertical(0.875, YC - 7.3, FLAT)


def bands_world():
    return Manifold.batch_boolean([band(0).translate((0, 0, zb - (BAND_W - 0.2) / 2)) for zb in BAND_Z], 0)


def checks(p1, p2):
    cap = v8.cap_world()
    print("overlaps (mm3): halves %.3f; cap %.3f %.3f; stick %.3f; battery %.3f; board %.3f" % (
        (p1 ^ p2).volume(), (p1 ^ cap).volume(), (p2 ^ cap).volume(),
        ((p1 + p2) ^ stick()).volume(), ((p1 + p2) ^ battery()).volume(), ((p1 + p2) ^ v8.board()).volume()))
    # the cover goes on diagonally: back it out along (0, 1, -1) and check it meets nothing
    things = p1 + v8.board() + v8.switch() + battery() + stick()
    worst = max((p2.translate((0, d, -d)) ^ things).volume() for d in np.linspace(0, 8, 33))
    lift = (p2.translate((0, 0.3, 0)) ^ p1).volume()
    print(f"cover backed out diagonally 0-8 mm: worst overlap {worst:.3f} mm3; "
          f"lifted straight 0.3 mm it hits the collar's lip: {lift:.2f} mm3 (> 0 = locked)")
    # thinnest plastic: under the stick, beside the bay, under the band grooves
    for z, what in ((Z_ST + 20, "battery section"), (BAND_Z[0], "under a band groove")):
        sec = (p1 + p2).slice(z)
        for name, probe in (("below the stick", CrossSection.square((0.2, 3)).translate((-0.1, YC - 7.6))),
                            ("beside the bay", CrossSection.square((3, 0.2)).translate((BATT[0] / 2 + BATT_CL, SPLIT - 0.1)))):
            print(f"  {what}: plastic {name} {(sec ^ probe).area() / 0.2:.2f} mm")
    print(f"handle: rear face to battery front {Z_LAP:.1f} mm, overall {Z_END:.1f} + cap {v8.CAP_T}; "
          f"half-lap {Z_LAP - Z_ST:.1f} mm long, pins {PIN_S[0]:.0f} and {PIN_S[1]:.1f} mm from the stick's end")


if __name__ == "__main__":
    p1, p2 = part1(), part2()
    for m, n in ((p1, "housing_v10_part1.stl"), (p2, "housing_v10_part2.stl"),
                 (v8.part3(), "housing_v10_part3.stl"), (v8.part4(), "housing_v10_part4.stl"),
                 (part5(), "housing_v10_part5_bands.stl")):
        v8.save(m, n)
    checks(p1, p2)
    draw([("part 1", p1, "dimgray"), ("cover", p2, "lightsteelblue"), ("cap", v8.cap_world(), "steelblue"),
          ("board", v8.board(), "forestgreen"), ("switch", v8.switch(), "gold"),
          ("stick", stick(), "burlywood"), ("battery", battery(), "royalblue"), ("pins", pins(), "red"),
          ("bands", bands_world(), "orange")],
         [0.5, 12.0, Z_ST + 0.3, BAND_Z[0], Z_LAP + 1.5], "housing_v10_sections.png", "v10")
