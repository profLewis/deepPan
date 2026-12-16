#!/usr/bin/env python3
"""Test pieces for the Hall sensor hole (16 Dec 2026), with the same numbers as make_tiles.py:

  skin_4, skin_10  skin samples 4 and 10 mm thick (a thin and a thick spot on a real skin): the
                   sensor pocket in the flat underside (rectangular seat full depth, leg slot on
                   one side, HALL_COVER of PLA over the sensor) and 2 M2 pilots. Print underside down.
  tile             tile sample 6 mm tall: solid under the sensor, the wire slot under the legs, and
                   2 M2 x 6 clearance holes with head counterbores. Print skin face down.
  keeper_4, keeper_10  (16 Dec) the TPU keepers for the two skins: print in TPU.

Bend the sensor's legs down 90 deg about 1 mm from the body, put it in a skin sample branded face
up with the legs in the slot, push the keeper in under it, screw the tile sample on: the keeper
is squeezed KEEP_PRELOAD and clamps the sensor. Check it can't rattle, then hold the stick's tip
magnet over it: this is the bench test (HALL.md, step H1).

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
    g = MT.hall_geom((0, 0), 0)
    m -= slab(g["seat"], -1, ceil)
    m -= slab(g["slot"], -1, ceil)
    for x in (-SX, SX):
        m -= slab(cs_circle((x, 0), MT.SCREW_PILOT_D / 2, 16), -1, BITE + 0.3)
    m -= slab(text_cs(f"{t:g}", 4.0, (0, -7.5), 0, mirror=False), t - 0.5, t + 1)   # thickness on the face
    return m


def tile():
    H = MT.H_BESIDE
    m = block(H)
    m -= slab(MT.hall_geom((0, 0), 0)["hole"], -1, H + 1)
    for x in (-SX, SX):
        m -= slab(cs_circle((x, 0), MT.SCREW_CLEAR / 2, 24), -1, H + 1)
        m -= slab(cs_circle((x, 0), MT.SCREW_HEAD / 2, 32), -1, H - (MT.SCREW_L - BITE))
    return m.rotate((180, 0, 0)).translate((0, 0, H))     # skin face on the bed


def keeper(t):
    return slab(MT.hall_geom((0, 0), 0)["keep"], 0, t - MT.HALL_COVER - MT.HALL_BODY[2] + MT.KEEP_PRELOAD)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = [skin(4.0).translate((-40, 0, 0)), skin(10.0), tile().translate((40, 0, 0))]
    plate = Manifold.batch_boolean(parts, MT.OpType.Add)
    to_trimesh(plate).export(os.path.join(OUT, "hall_test.3mf"))
    for name, p in zip(("skin_4", "skin_10", "tile"), parts):
        to_trimesh(p).export(os.path.join(OUT, f"hall_test_{name}.stl"))
    for t in (4.0, 10.0):
        to_trimesh(keeper(t)).export(os.path.join(OUT, f"hall_test_keeper_{t:g}.stl"))
        print(f"keeper for the {t:g} mm skin: {keeper(t).bounding_box()[5]:.1f} mm tall")
    print(f"wrote {os.path.relpath(OUT, HERE)}: {plate.volume() / 1000 * 1.24:.1f} g PLA, "
          f"seat {MT.HALL_SEAT[0]} x {MT.HALL_SEAT[1]} x {MT.HALL_SEAT[2]} mm under {MT.HALL_COVER} mm of PLA")
