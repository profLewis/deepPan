#!/usr/bin/env python3
"""Test pieces for the Hall sensor hole (16 Dec 2026), with the same numbers as make_tiles.py:

  skin_4, skin_10  skin samples 4 and 10 mm thick (a thin and a thick spot on a real skin): the
                   sensor pocket in the flat underside (round counterbore, rectangular seat,
                   HALL_COVER of PLA over the sensor) and 2 M2 pilots. Print underside down.
  tile             tile sample 6 mm tall: the wire hole under the sensor and 2 M2 x 6 clearance
                   holes with head counterbores. Print skin face down (top on the bed).

Glue a TO-92 Hall sensor (DRV5055A1 or SS49E) into a skin sample, branded face up against the
seat's ceiling, bend the leads down, screw the tile sample on, and hold the stick's tip magnet
over it: this is the bench test (HALL.md, step H1).

Usage:  python hall_test.py     # print/hall_test/hall_test.3mf (all three on one plate)
"""
import os
from manifold3d import Manifold
import make_tiles as MT
from make_tiles import slab, cs_circle, cs_rect, text_cs, to_trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "print", "hall_test")
W, D = 34.0, 22.0
SX = 11.5                     # screws at +-SX from the sensor
BITE = 3.0


def block(h):
    return slab(cs_rect((0, 0), W, D, 0), 0, h)


def skin(t):
    m = block(t)
    ceil = t - MT.HALL_COVER
    m -= slab(cs_rect((0, 0), *MT.HALL_SEAT[:2], 0), -1, ceil)
    m -= slab(cs_circle((0, 0), MT.HALL_POCKET_R, 48), -1, max(ceil - MT.HALL_SEAT[2], 0.4))
    for x in (-SX, SX):
        m -= slab(cs_circle((x, 0), MT.SCREW_PILOT_D / 2, 16), -1, BITE + 0.3)
    m -= slab(text_cs(f"{t:g}", 4.0, (0, -7.5), 0, mirror=False), t - 0.5, t + 1)   # thickness on the face
    return m


def tile():
    H = MT.H_BESIDE
    m = block(H)
    m -= slab(cs_circle((0, 0), MT.HALL_HOLE_R, 32), -1, H + 1)
    for x in (-SX, SX):
        m -= slab(cs_circle((x, 0), MT.SCREW_CLEAR / 2, 24), -1, H + 1)
        m -= slab(cs_circle((x, 0), MT.SCREW_HEAD / 2, 32), -1, H - (MT.SCREW_L - BITE))
    return m.rotate((180, 0, 0)).translate((0, 0, H))     # skin face on the bed


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = [skin(4.0).translate((-40, 0, 0)), skin(10.0), tile().translate((40, 0, 0))]
    plate = Manifold.batch_boolean(parts, MT.OpType.Add)
    to_trimesh(plate).export(os.path.join(OUT, "hall_test.3mf"))
    for name, p in zip(("skin_4", "skin_10", "tile"), parts):
        to_trimesh(p).export(os.path.join(OUT, f"hall_test_{name}.stl"))
    print(f"wrote {os.path.relpath(OUT, HERE)}: {plate.volume() / 1000 * 1.24:.1f} g PLA, "
          f"seat {MT.HALL_SEAT[0]} x {MT.HALL_SEAT[1]} x {MT.HALL_SEAT[2]} mm under {MT.HALL_COVER} mm of PLA")
