#!/usr/bin/env python3
"""Printed cross pins for handle v12 (owner, 15 Dec: the metal dowel pins are no good).

Printed LYING DOWN so the layers run along the pin: a sideways load (the cover trying to lift)
then has to break the strands, not split layers apart. Each end is cut by the handle's own outer
surface, so it sits flush with the curved oval; that makes each pin one way up, so it prints the
way up it goes in, and the 0.35 mm flat it stands on marks its UNDERSIDE (flat side down).

Flush lengths come from housing_v12 (the handle's width along each pin's line). Three diameters,
because a printed pin comes out a little off size: try 3.0 first, then 3.1 if loose in the wood
(drilled 3.0) or 2.9 if it won't go. Layout on the plate, rows front to back:
    row 1: rear pins  (17.7 mm), d 2.9, 3.0, 3.1
    row 2: front pins (18.5 mm), d 2.9, 3.0, 3.1
    rows 3-4: the same again (spares)
Usage: python pins_v12.py   -> pins_v12.stl (lying flat), pins_v12_angled.stl (45 deg, with supports)
"""
import os

import numpy as np
from manifold3d import Manifold, OpType

import housing_v12 as h
from housing_v8 import save

HERE = os.path.dirname(os.path.abspath(__file__))
DIAMS = (2.9, 3.0, 3.1)
FLAT = 0.35          # lying flat: the bed side; angled: 0.2, the "this side down" mark
TILT = 45.0          # angled plate: pin axis 45 deg up from the bed


def pin(d, zy):
    """The pin at its place in the handle (along x at height y, position z), cut by the handle's
    outer surface so both ends sit flush with the curved oval, then laid down for printing the
    same way up as it goes in: assembled y becomes print z, so the flat (the bed side) is the
    pin's UNDERSIDE in the handle."""
    z, y = zy
    r = d / 2
    c = h.xpin(zy, d, 40.0) ^ h.outer_body()
    c = c - h.box(-30, 30, y - r - 1, y - r + FLAT, z - 5, z + 5)      # the flat, underneath
    c = c.translate((0, -y, -z)).rotate((90, 0, 0))                    # y -> z (up), z -> -y
    bb = c.bounding_box()
    return c.translate((-bb[0], -bb[1], -bb[2]))


def plate():
    lengths = (round(h.pin_length(h.REAR_PIN), 1), round(h.pin_length(h.FRONT_PIN), 1))
    parts = []
    for row, zy in enumerate((h.REAR_PIN, h.FRONT_PIN) * 2):
        for col, d in enumerate(DIAMS):
            parts.append(pin(d, zy).translate((col * 23, row * 6, 0)))
    return Manifold.batch_boolean(parts, OpType.Add), lengths


def angled_plate(tilt=TILT, flat=0.2):
    """The same 12 pins tilted (axis 45 deg up from the bed) for printing with supports: rounder
    than lying flat, and the layers cross the pin at 45 deg, so still strong against the cover
    lifting. Each pin rests on its lower end; the small flat (assembly underside) faces down."""
    global FLAT
    keep, FLAT = FLAT, flat
    parts = []
    try:
        for row, zy in enumerate((h.REAR_PIN, h.FRONT_PIN) * 2):
            for col, d in enumerate(DIAMS):
                p = pin(d, zy).rotate((0, -tilt, 0))
                b = p.bounding_box()
                parts.append(p.translate((-b[0] + col * 18, -b[1] + row * 9, -b[2])))
    finally:
        FLAT = keep
    return Manifold.batch_boolean(parts, OpType.Add)


if __name__ == "__main__":
    save(angled_plate(), "pins_v12_angled.stl")
    m, lengths = plate()
    save(m, "pins_v12.stl")
    print(f"rear pins {lengths[0]} mm, front pins {lengths[1]} mm (along their axes, ends curved); "
          f"diameters {DIAMS}; {len(m.decompose())} pins on the plate")
