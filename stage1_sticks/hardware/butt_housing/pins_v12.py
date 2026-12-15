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
Usage: python pins_v12.py   -> pins_v12.stl (lying flat), pins_v12_angled.stl (45 deg, slicer supports),
       pins_v12_supported.stl (45 deg on our own raft, fins and domed snap-off posts)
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


# ---------------------------------------------------------------- our own supports for the 45 deg pins
SUP_LIFT = 2.0            # the pin's lowest point above the bed
SUP_RAFT = 0.92           # raft: 0.2 first layer + 6 x 0.12
SUP_GAP = 0.3             # fin top below the pin (vertical): under a 45 deg underside 0.2 fused (owner, 15 Dec);
                          # ~wheat's CONTACT_ZGAP_SLOPE (0.24) plus margin: the fin steadies, never bonds
FIN_W = 0.6               # fin: thin wall under each pin's lowest line
POST_D = 1.0              # post below its neck
NECK_D, NECK_L, NECK_IN = 0.42, 0.5, 0.1   # wheat's point contact (tools/kit_towers.py): a neck one extrusion line
                          # across (thinner is dropped by the slicer), 0.5 mm long, 0.1 mm into the pin: ~0.14 mm2
                          # bonded, the break in the neck. The 0.85 mm domes (~0.6 mm2) wouldn't come off.
N_POSTS = 3


def _underside(p, yc, xs):
    """The pin's lowest z at each x, along its centre line y = yc."""
    out = []
    for x in xs:
        col = p ^ Manifold.cube((0.1, 0.1, 50)).translate((x - 0.05, yc - 0.05, -1))
        out.append(col.bounding_box()[2] if not col.is_empty() else None)
    return out


def supported_plate(tilt=TILT, flat=0.2):
    """The 12 pins at 45 deg lifted onto a raft, each on a fin (0.3 mm below it, never bonded) and 3
    posts ending in wheat's point contact (a 0.42 mm neck, 0.1 mm into the pin): no slicer supports
    or brim."""
    global FLAT
    keep, FLAT = FLAT, flat
    pins, sup = [], []
    try:
        for row, zy in enumerate((h.REAR_PIN, h.FRONT_PIN) * 2):
            for col, d in enumerate(DIAMS):
                p = pin(d, zy).rotate((0, -tilt, 0))
                b = p.bounding_box()
                x0, y0 = col * 18.0, row * 9.0
                p = p.translate((-b[0] + x0, -b[1] + y0, -b[2] + SUP_LIFT))
                b = p.bounding_box()
                yc = (b[1] + b[4]) / 2
                xs = np.linspace(b[0] + 0.15, b[3] - 0.15, 40)
                zl = _underside(p, yc, xs)
                pts = [(x, z) for x, z in zip(xs, zl) if z is not None]
                # fin: polygon in (x, z) under the pin's lowest line, extruded FIN_W in y
                top = [(x, z - SUP_GAP) for x, z in pts]
                poly = [(top[0][0], SUP_RAFT - 0.01)] + top + [(top[-1][0], SUP_RAFT - 0.01)]
                from manifold3d import CrossSection
                fin = CrossSection([poly[::-1]]).extrude(FIN_W).rotate((90, 0, 0)).translate((0, yc + FIN_W / 2, 0))
                # posts: at the lowest point, a third and two thirds along
                i_low = int(np.argmin([z for _, z in pts]))
                picks = sorted({i_low, len(pts) // 3, 2 * len(pts) // 3})[:N_POSTS]
                r, rn = POST_D / 2, NECK_D / 2
                for i in picks:
                    x, z = pts[i]
                    z_tip = z + NECK_IN                 # the neck's top, 0.1 mm into the pin
                    z_n = z_tip - NECK_IN - NECK_L      # the neck's foot
                    z_c = z_n - 0.4                     # the cone's foot
                    post = (Manifold.cylinder(z_c - SUP_RAFT + 0.01, r, r, 24).translate((x, yc, SUP_RAFT - 0.01))
                            + Manifold.cylinder(0.41, r, rn, 24).translate((x, yc, z_c - 0.01))
                            + Manifold.cylinder(z_tip - z_n + 0.01, rn, rn, 16).translate((x, yc, z_n - 0.01)))
                    sup.append(post)
                sup.append(fin)
                pins.append(p)
    finally:
        FLAT = keep
    allp = Manifold.batch_boolean(pins, OpType.Add)
    bb = allp.bounding_box()
    raft = Manifold.cube((bb[3] - bb[0] + 6, bb[4] - bb[1] + 6, SUP_RAFT)).translate((bb[0] - 3, bb[1] - 3, 0))
    return allp + Manifold.batch_boolean([raft] + sup, OpType.Add)


if __name__ == "__main__":
    save(supported_plate(), "pins_v12_supported.stl")
    save(angled_plate(), "pins_v12_angled.stl")
    m, lengths = plate()
    save(m, "pins_v12.stl")
    print(f"rear pins {lengths[0]} mm, front pins {lengths[1]} mm (along their axes, ends curved); "
          f"diameters {DIAMS}; {len(m.decompose())} pins on the plate")
