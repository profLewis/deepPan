#!/usr/bin/env python3
"""Printed cross pins for handle v12 (owner, 15 Dec: the metal dowel pins are no good).

Printed LYING DOWN so the layers run along the pin: a sideways load (the cover trying to lift)
then has to break the strands, not split layers apart. A 0.35 mm flat underneath gives a footing on
the bed (it still fits the round hole); ends chamfered 0.4 mm to start the pin in its hole.

Flush lengths come from housing_v12 (the handle's width along each pin's line). Three diameters,
because a printed pin comes out a little off size: try 3.0 first, then 3.1 if loose in the wood
(drilled 3.0) or 2.9 if it won't go. Layout on the plate, rows front to back:
    row 1: rear pins  (17.7 mm), d 2.9, 3.0, 3.1
    row 2: front pins (18.5 mm), d 2.9, 3.0, 3.1
    rows 3-4: the same again (spares)
Usage: python pins_v12.py   -> pins_v12.stl (one plate)
"""
import os

import numpy as np
from manifold3d import Manifold, OpType

import housing_v12 as h
from housing_v8 import save

HERE = os.path.dirname(os.path.abspath(__file__))
DIAMS = (2.9, 3.0, 3.1)
FLAT, CHAMF = 0.35, 0.4


def pin(d, length):
    """Along x, lying on its flat at z = 0."""
    r = d / 2
    body = Manifold.cylinder(length - 2 * CHAMF + 0.02, r, r, 64).translate((0, 0, CHAMF - 0.01))
    ends = (Manifold.cylinder(CHAMF, r - CHAMF, r, 64)
            + Manifold.cylinder(CHAMF, r, r - CHAMF, 64).translate((0, 0, length - CHAMF)))
    p = (body + ends).rotate((0, 90, 0))                 # axis along x
    p = p.translate((-p.bounding_box()[0], 0, 0))        # from x = 0 to length
    p = p - Manifold.cube((length + 2, d + 2, 2)).translate((-1, -d / 2 - 1, -r - 2 + FLAT))
    return p.translate((0, 0, r - FLAT))


def plate():
    lengths = (round(h.pin_length(h.REAR_PIN), 1), round(h.pin_length(h.FRONT_PIN), 1))
    parts, rows = [], []
    for row, L in enumerate(lengths * 2):
        for col, d in enumerate(DIAMS):
            parts.append(pin(d, L).translate((col * (L + 4), row * 6, 0)))
        rows.append(L)
    return Manifold.batch_boolean(parts, OpType.Add), lengths


if __name__ == "__main__":
    m, lengths = plate()
    save(m, "pins_v12.stl")
    one = pin(3.0, lengths[0])
    print(f"rear pins {lengths[0]} mm, front pins {lengths[1]} mm; diameters {DIAMS}; "
          f"one 3.0 pin: {one.volume():.1f} mm3, {len(m.decompose())} pins on the plate")
