#!/usr/bin/env python3
"""Tools for v10's half-lapped stick (positions from housing_v10.py).

  lap_jig.stl    a cradle for the stick's butt end. Its top face is at the flat's height (0.5 mm
                 below the stick's axis) for the half-lap's length: saw the shoulder down along
                 the fence, saw off the half, then sand flush with the jig's top (a sanding block
                 riding on it). Prints on its base.
  pin_guide.stl  a saddle that sits on the cut flat, its front end against the shoulder, skirts
                 hugging the stick: drill the two 2 mm pin holes right through the wood.
                 Prints top face down.
Usage: python lap_tools.py
"""
import os

from manifold3d import Manifold

import housing_v10 as h
from housing_v8 import box, save

HERE = os.path.dirname(os.path.abspath(__file__))
R = 6.4                       # channel 12.8: prints ~0.1 small, so snug on the 12.7 mm stick
LAP = h.Z_LAP - h.Z_ST        # half-lap length
FLAT = h.FLAT
W = 15.0                      # jig half-width
BASE = -6.35 - 8.0            # jig underside
FENCE = 20.0                  # length of the fence part past the shoulder
STOP = 5.0                    # end stop
PIN_BIT = 2.0 + 0.2


def channel(z0, z1, r=R):
    return Manifold.cylinder(z1 - z0, r, r, 128).translate((0, 0, z0))


def lap_jig():
    low = box(-W, W, BASE, FLAT, -STOP, LAP)                                # top = the flat
    high = box(-W, W, BASE, 6.35 + 2.0, LAP, LAP + FENCE)                   # fence: its face at the shoulder
    body = low + high
    cut = channel(0, LAP + FENCE + 1) + box(-R, R, 0, 20, LAP, LAP + FENCE + 1)   # stick drops in
    return body - cut


def pin_guide():
    top = FLAT + 8.0
    block = box(-9, 9, FLAT, top, 0, LAP)
    skirts = box(-9, 9, -4.0, FLAT + 0.01, 0, LAP) - channel(-1, LAP + 1, 6.45)
    holes = Manifold.batch_boolean([Manifold.cylinder(30, PIN_BIT / 2, PIN_BIT / 2, 48).rotate((-90, 0, 0))
                                    .translate((0, -10, s)) for s in h.PIN_S], 0)
    g = block + skirts - holes
    return g.rotate((-90, 0, 0)).translate((0, 0, top))         # top face on the bed


if __name__ == "__main__":
    save(lap_jig().rotate((90, 0, 0)).translate((0, 0, -BASE)), "lap_jig.stl")     # base on the bed
    save(pin_guide(), "pin_guide.stl")
    print(f"half-lap {LAP:.1f} mm long, flat {-FLAT:.1f} mm below the axis (6.85 mm of 12.7 cut away); "
          f"pin holes {h.PIN_S[0]:.1f} and {h.PIN_S[1]:.1f} mm from the stick's end")
