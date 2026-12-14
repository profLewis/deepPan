#!/usr/bin/env python3
"""Drill guides for version A's battery bore: 10 mm (or 9.5) x 65 mm down the axis of the
12.7 mm stick. A 10 mm hole leaves 1.35 mm of wood, so the bit must stay on the axis.

  drill_pilot.stl         sleeve over the stick's butt end + an 18 mm long 3.3 mm bore: the pilot.
  drill_guide_<bit>.stl   sleeve + a 50 mm long guide bore (5 x the bit) for each bit in BITS.

Each sleeve pushes over the stick's end: 3 crush ribs centre it, the stick's end face stops on
a 3 mm floor. All print standing on the bore end: no overhangs.

How to drill (a standard 10 mm jobber bit is ~133 mm long, a 3 mm one ~61 mm):
  1. Pilot jig: 3 mm bit, 20 mm deep. Tape at PILOT_L + 20 = 38 mm from the tip.
  2. Guide: the big bit, 30 mm deep. Tape at GUIDE_L + 30 = 80 mm from the tip. With 9 and 10 mm
     bits, go 9 then 10, each through its own guide.
  3. Guide off: carry on to 65 mm in the bit's own straight hole. Tape at 65 mm.
BITS: the battery (500839, ~9.0 mm diagonal) needs 10 mm, or 9.5; 9 is only a middle step.

v8 (14 Dec): the bore is replaced by a SLIT. slit_jig.stl does the whole stick in one jig:
  a 7 mm guide tube on the end (the tenon's hole, 16 mm deep: tape at 30 + 16 = 46 mm), then a
  sleeve with two 5.5 mm cross guides through bosses (hole centres 15 and 55 mm from the stick's
  end) and a 5.5 mm window through both walls between them. Drill the end hole (jig standing),
  then each cross hole (jig lying on its two flat boss faces, drill press), then saw along both
  window edges with a coping saw blade threaded through a cross hole, and pare/file to the edges.
  The slit is parallel to the housing's board (glue the tenon in with the board flat to it).
Usage: python drill_guide.py   (writes the STLs next to this file)
"""
import os

import trimesh
from manifold3d import CrossSection, Manifold

HERE = os.path.dirname(os.path.abspath(__file__))
FN = 96

OD = 19.0             # sleeve outside
TUBE_OD = 24.0        # guide tube outside: stiffer, and a wider foot on the bed
FLOOR_T = 3.0         # the stick's end stops on it
GUIDE_L = 50.0        # guide bore length, floor included (5 x the bit)
PILOT_L = 18.0        # pilot bore length, floor included
SLEEVE_L = 40.0       # over the stick
BITS = (9.0, 9.5, 10.0)
BORE_PLUS = 0.2       # guide bore = bit + this (vertical holes print ~0.1 small)
PILOT = 3.3           # for a 3 mm bit
SLEEVE_ID = 13.4      # clear of the stick; the ribs grip
RIB_R = 6.35          # ribs' inner face = the stick's radius (holes print ~0.1 small: a light press)
RIB_W = 1.6
LEAD = 1.5            # 45 deg lead-in at the sleeve's mouth
EF = 0.4              # chamfer at the bed edge (elephant's foot)


def cyl(r, h, z0=0.0, r2=None):
    return Manifold.cylinder(h, r, r if r2 is None else r2, FN).translate((0, 0, z0))


def jig(bore_d, bore_l):
    """Guide tube (bore_l long, on the bed), 45 deg step in to the sleeve, sleeve with ribs."""
    tube_r = TUBE_OD / 2 if bore_l > 30 else OD / 2
    step = tube_r - OD / 2                                       # 45 deg: as tall as it is wide
    H = bore_l + SLEEVE_L
    body = (cyl(tube_r - EF, EF, 0, tube_r) + cyl(tube_r, bore_l - step - EF, EF)
            + cyl(tube_r, step + 0.01, bore_l - step, OD / 2) + cyl(OD / 2, SLEEVE_L, bore_l))
    bore = cyl(bore_d / 2 + EF, EF + 0.01, -0.01, bore_d / 2) + cyl(bore_d / 2, bore_l + 0.2, 0)
    cavity = cyl(SLEEVE_ID / 2, SLEEVE_L + 0.1, bore_l)
    ribs = [Manifold.cube((SLEEVE_ID / 2 - RIB_R + 0.2, RIB_W, SLEEVE_L), True)
            .translate(((RIB_R + SLEEVE_ID / 2 + 0.2) / 2, 0, bore_l + SLEEVE_L / 2)).rotate((0, 0, 120.0 * k))
            for k in range(3)]
    mouth = cyl(RIB_R, LEAD + 0.01, H - LEAD, RIB_R + LEAD + 0.6)
    return body - bore - cavity + Manifold.batch_boolean(ribs, 0) - mouth


# v8 slit jig
SLIT = 5.5            # cross bit and slit width (battery 4.8 thick + Kapton + slack)
END_BIT = 7.0         # tenon hole
END_GUIDE = 30.0      # guide tube length, floor included
X1, X2 = 15.0, 55.0   # cross-hole centres from the stick's end
SLIT_SLEEVE = 66.0
BOSS = (28.0, 12.0, 12.0)   # boss across x (flat faces at +-14), y, z: the jig lies on two faces


def slit_jig():
    tube_r = TUBE_OD / 2
    step = tube_r - OD / 2
    z_end = END_GUIDE                                            # the stick's end face
    H = z_end + SLIT_SLEEVE
    body = (cyl(tube_r - EF, EF, 0, tube_r) + cyl(tube_r, z_end - step - EF, EF)
            + cyl(tube_r, step + 0.01, z_end - step, OD / 2) + cyl(OD / 2, SLIT_SLEEVE, z_end))
    for zc in (X1, X2):
        body += Manifold.cube(BOSS, True).translate((0, 0, z_end + zc))
    bore_d = END_BIT + BORE_PLUS
    bore = cyl(bore_d / 2 + EF, EF + 0.01, -0.01, bore_d / 2) + cyl(bore_d / 2, z_end + 0.2, 0)
    cavity = cyl(SLEEVE_ID / 2, SLIT_SLEEVE + 0.1, z_end)
    ribs = [Manifold.cube((SLEEVE_ID / 2 - RIB_R + 0.2, RIB_W, SLIT_SLEEVE), True)
            .translate(((RIB_R + SLEEVE_ID / 2 + 0.2) / 2, 0, z_end + SLIT_SLEEVE / 2)).rotate((0, 0, 45.0 + 90.0 * k))
            for k in range(4)]                                   # on the diagonals, clear of the window
    mouth = cyl(RIB_R, LEAD + 0.01, H - LEAD, RIB_R + LEAD + 0.6)
    # cross holes along x, teardrop (point up: the jig prints standing), and the window between them
    r = (SLIT + BORE_PLUS) / 2
    tear = CrossSection.batch_hull([CrossSection.circle(r, FN),
                                    CrossSection.square((0.01, 0.01), True).translate((0, r * 1.414))])
    holes = [tear.extrude(40).rotate((90, 0, 90)).translate((-20, 0, z_end + zc)) for zc in (X1, X2)]
    window = Manifold.cube((40, SLIT, X2 - X1), True).translate((0, 0, z_end + (X1 + X2) / 2))
    return (body - bore - cavity + Manifold.batch_boolean(ribs, 0) - mouth
            - Manifold.batch_boolean(holes, 0) - window)


def save(m, name):
    mesh = m.to_mesh()
    trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts).export(os.path.join(HERE, name))
    bb = m.bounding_box()
    print(f"{name}: {bb[3]-bb[0]:.1f} x {bb[4]-bb[1]:.1f} x {bb[5]-bb[2]:.1f} mm, {m.volume()/1000:.1f} cm3")


if __name__ == "__main__":
    save(jig(PILOT, PILOT_L), "drill_pilot.stl")
    for bit in BITS:
        save(jig(bit + BORE_PLUS, GUIDE_L), f"drill_guide_{bit:g}.stl")
    save(slit_jig(), "slit_jig.stl")
    print(f"tape: pilot at {PILOT_L + 20:.0f} mm; big bit at {GUIDE_L + 30:.0f} mm (with the guide), then 65 mm (without)")
