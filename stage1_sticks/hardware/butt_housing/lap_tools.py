#!/usr/bin/env python3
"""Tools for the half-lapped stick (positions from housing_v11.py).

  lap_jig.stl    a cradle for the stick's butt end. Its top face is at the flat's height (0.5 mm
                 below the stick's axis) for the half-lap's length: saw the shoulder down along
                 the fence, saw off the half, then sand flush with the jig's top (a sanding block
                 riding on it). Prints on its base.
                 v11: two 3 mm teardrop guides across the jig for the cross pins' holes: lay the
                 jig on its side (flat side faces) on the drill press and drill right through.
  (pin_guide.stl, for v10's vertical filament pins, is no longer made.)
Usage: python lap_tools.py
"""
import os

from manifold3d import CrossSection, Manifold

import housing_v11 as h
from housing_v8 import box, save

HERE = os.path.dirname(os.path.abspath(__file__))
R = 6.4                       # channel 12.8: prints ~0.1 small, so snug on the 12.7 mm stick
LAP = h.Z_LAP - h.Z_ST        # half-lap length
FLAT = h.FLAT
W = 15.0                      # jig half-width
BASE = -6.35 - 8.0            # jig underside
FENCE = 20.0                  # length of the fence part past the shoulder
STOP = 5.0                    # end stop
XBIT = 3.0 + 0.2                  # cross guides (horizontal holes print a little small)


def channel(z0, z1, r=R):
    return Manifold.cylinder(z1 - z0, r, r, 128).translate((0, 0, z0))


def lap_jig():
    low = box(-W, W, BASE, FLAT, -STOP, LAP)                                # top = the flat
    high = box(-W, W, BASE, 6.35 + 2.0, LAP, LAP + FENCE)                   # fence: its face at the shoulder
    body = low + high
    cut = channel(0, LAP + FENCE + 1) + box(-R, R, 0, 20, LAP, LAP + FENCE + 1)   # stick drops in
    r = XBIT / 2
    tear = CrossSection.batch_hull([CrossSection.circle(r, 48),
                                    CrossSection.square((0.01, 0.01), True).translate((0, r * 1.414))])
    guides = [tear.extrude(40).rotate((90, 0, 90)).rotate((-90, 0, 0)).translate((-20, y, zp - h.Z_ST))
              for zp, y in (h.REAR_PIN, h.FRONT_PIN)]
    return body - cut - Manifold.batch_boolean(guides, 0)


if __name__ == "__main__":
    save(lap_jig().rotate((90, 0, 0)).translate((0, 0, -BASE)), "lap_jig.stl")     # base on the bed
    print(f"half-lap {LAP:.1f} mm long, flat {-FLAT:.1f} mm below the axis (6.85 mm of 12.7 cut away); "
          f"cross-pin holes {h.REAR_PIN[0] - h.Z_ST:.1f} mm (y {h.REAR_PIN[1]}) and {h.FRONT_PIN[0] - h.Z_ST:.1f} mm (y {h.FRONT_PIN[1]}) from the stick's end")
