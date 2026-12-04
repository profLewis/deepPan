#!/usr/bin/env python3
"""Fit-test strip: print it first and check every fit before the real parts.

Prints flat in PLA, no supports. Left to right, each feature engraved with its size:

  * piezo seats: 27 mm disc (27.6 seat, 0.2 deep, 22 mm hole) and 20 mm disc (20.6, 16)
    -> the disc's brass rim should drop in and sit just proud of the top
  * magnet pockets 6.1 / 6.2 / 6.3 / 6.4 x 2.1 deep (top face)
    -> the tiles and skins use 6.3: a 6 x 2 magnet should push in by thumb and sit flush
  * pin holes 3.2 / 3.3 / 3.4 / 3.5 x 2.4 deep, opening on the BED face (as in the skins),
    and 2 pins 3.0 x 2.0 on top (as on the tiles) -> the skins use 3.4: snug, no wobble
  * M2 pilot holes 1.6 / 1.7 / 1.8 from the bed face in 5.2 mm columns (as the lid bosses)
    -> the tiles use 1.7: an M2 x 6 self-tapper should bite without splitting the column
  * M3 heat-set insert holes 4.0 / 4.2 x 5.5 deep in 9 mm columns
  * upright fin with 3 horizontal teardrop holes 10.0 / 10.2 / 10.4, printed the way the
    wall's hanging bosses will be -> the wall uses 10.2 for the 10 mm sleeve: a press fit

Writes print/first_batch/fit_test.3mf.
"""
import os

import numpy as np
from manifold3d import CrossSection, Manifold

from make_tiles import slab, cs_circle, cs_rect, text_cs, to_trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "print", "first_batch")
T = 4.0          # plate thickness
TXT = 3.2        # label size


def label(s, x, y):
    return slab(text_cs(s, TXT, (x, y), 0, mirror=False), T - 0.5, T + 1)


def teardrop(r, length):
    """Horizontal hole along y, point up (45 deg roof: prints without support)."""
    c = CrossSection.circle(r, 72) + cs_circle((0, r * np.sqrt(2)), 0.01, 8)
    return c.hull().extrude(length).rotate((90, 0, 0))      # 2D +y -> up; extruded along -y


def build():
    plate = slab(cs_rect((4, 0), 140, 36, 0), 0, T)
    m = plate
    # piezo seats
    for x, (disc, hole) in ((-46, (27.6, 22.0)), (-15, (20.6, 16.0))):
        m = m - slab(cs_circle((x, 0), disc / 2), T - 0.2, T + 1) - slab(cs_circle((x, 0), hole / 2), -1, T + 1)
        m = m - label(f"{disc:.1f}", x, 15.9)
    # magnet pockets (top) and pin holes (bed face)
    for i, (dm, dp) in enumerate(zip((6.1, 6.2, 6.3, 6.4), (3.2, 3.3, 3.4, 3.5))):
        x = 6 + 10 * i
        m = m - slab(cs_circle((x, 8), dm / 2, 48), T - 2.1, T + 1) - label(f"{dm:.1f}"[1:], x, 14.6)
        m = m - slab(cs_circle((x, -6), dp / 2, 32), -1, 2.4) - label(f"{dp:.1f}"[1:], x, -1.5)
    m = m + slab(cs_circle((6, -13), 1.5, 32), T - 0.01, T + 2) + slab(cs_circle((36, -13), 1.5, 32), T - 0.01, T + 2)
    # M2 pilots from the bed face, in 5.2 columns (like the lid bosses)
    for i, d in enumerate((1.6, 1.7, 1.8)):
        x = 50 + 8 * i
        m = m + slab(cs_circle((x, 9), 2.6, 32), T - 0.01, 8)
        m = m - slab(cs_circle((x, 9), d / 2, 16), -1, 7.0) - label(f"{d:.1f}"[1:], x, 2.5)
    # M3 heat-set inserts from the top
    for i, d in enumerate((4.0, 4.2)):
        x = 54 + 12 * i
        m = m + slab(cs_circle((x, -10), 4.5, 48), T - 0.01, 9)
        m = m - slab(cs_circle((x, -10), d / 2, 32), 9 - 5.5, 10) - label(f"{d:.1f}", x, -16.2)
    # upright fin with teardrop holes (sleeve fit), standing on the bed beside the plate
    fin = slab(cs_rect((-24, 23), 54, 10, 0), 0, 22)
    for x, d in ((-42, 10.0), (-24, 10.2), (-6, 10.4)):
        fin = fin - teardrop(d / 2, 12).translate((x, 29, 11))
        fin = fin - slab(text_cs(f"{d:.1f}", TXT, (x, 23), 0, mirror=False), 21.5, 23)   # size on the fin's top
    m = m + fin
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    m = build()
    t = to_trimesh(m)
    lo, hi = t.bounds
    t.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    t.export(os.path.join(OUT, "fit_test.3mf"))
    print(f"fit_test.3mf: {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} x {hi[2] - lo[2]:.0f} mm, "
          f"{m.volume() / 1000:.1f} cm3, status {m.status()}")


if __name__ == "__main__":
    main()
