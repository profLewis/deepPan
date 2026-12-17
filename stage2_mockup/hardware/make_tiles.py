#!/usr/bin/env python3
"""Printable tessellated tiles for the stage 2 pan: one per pad, under its printed skin.

Each tile is the pad's groove cell from tiles.json (tessellate.py), built as a light frame:

  * RIM     2.4 mm wide, full height, along the groove line round the pad: the glue line.
            Neighbouring tiles are 2 mm apart and never touch (less crosstalk).
  * HUB     holds the bare piezo disc: a 0.2 mm seat for the brass rim at the skin face,
            a free hole under the ceramic, a notch for the black wire's joint. The magnets pull the
            skin down, pinching the rim between hub and skin.
  * SPOKES  hub to rim, full height (the stiff PLA skin doesn't need a relief gap).
  * CAVITY  36 x 13 x 4.4 mm, opening downward in use, plain ceiling. Beside the
            piezo on 22 tiles (wire channel from the ceramic hole to the IN end, strain-relief
            post); under it on C5, C10, I0-I4 (wire hole through the floor). SIG and GND exits
            in the OUT end wall. Closed by a per-pad lid that carries the circuit: the
            piezo_module.scad layout (part troughs, solder wells, signal and GND-bus grooves) on
            its top, 2 M2 x 6 self-tappers into bosses beside the cavity.
  * FIXINGS magnet columns (6 x 2 mm, every ~30 mm of rim plus 2 clamping the piezo) and 2
            dowel holes that locate the skin (loose 3 x 6 mm dowels); skins for the inner pads from the scan (surface.npz).

Coordinates: z = 0 is the underside, z = H the skin face. Tiles PRINT FLIPPED, skin face
on the bed and the cavity opening upward (4 Dec: the first ePLA-LW tile printed underside
down and its 13 mm cavity-ceiling bridge sagged). Then nothing in a beside-tile is a
bridge; the under-tiles (C5, C10, I0-I4) keep one round bridge over the ceramic pocket.
No supports anywhere.

Disc sizes come from the two lines at the top of piezo_mount.scad.

Usage:  python make_tiles.py            # all 29 tiles + lids + renders
        python make_tiles.py O0 C5      # just these
Writes print/tiles/tile_<pad>.3mf and print/tiles/lids/lid_<pad>.3mf (3MF keeps the mesh
topology, so the files are watertight; Bambu Studio opens them directly),
renders/tiles_layout.png and renders/tile_sections.png, and prints a table (size, mass).
"""
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from manifold3d import CrossSection, FillRule, JoinType, Manifold, OpType
import trimesh
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.affinity import rotate as srotate, translate as stranslate
from shapely.ops import nearest_points

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "print", "tiles")

# ---------------- design parameters (mm) ----------------
GAP_EXTRA = 0.4     # extra shrink per side on top of tessellate.py's 0.6: 2.0 mm between tiles
RIM_W = 2.4         # glue land
SPOKE_W = 2.0
HUB_W = 2.4         # hub wall round the piezo seat
RECESS = 0.0        # spokes / cavity box stop this far below the skin (0: full height, so the tile prints skin face down)
SEAT_CLEAR = 0.6    # seat diameter = disc + this
SEAT_DEPTH = 0.2    # less than the brass (~0.25-0.3), so gluing the tile down pinches the rim
CERAMIC_CLEAR = 2.0 # hole under the ceramic = ceramic + this (the ceramic must flex freely)
MAX_OFFSET = 4.0    # a disc may sit up to this far off the pad centre to fit the bigger size
SEAT_MARGIN = 1.0   # minimum material between the piezo seat and the rim's inner edge
JOINT = (6.0, 1.6)  # notch for the black wire's solder joint on the brass rim: width, depth
CAV = (36.0, 13.0)  # cavity interior, same as piezo_module.scad
# 17 Dec: the inner pads (1200-1400 mm2) can't hold piezo + 36 mm circuit cavity + centre Hall
# sensor + skin screws (I0 had no screws or lid bosses, I4 one screw). With Hall sensors their
# peak-hold circuit moves to the hub's P-I card, and the tile keeps only a JUNCTION cavity where
# the 10-way ribbon is spliced to the piezo and sensor wires (12.7 mm ribbon lies flat in it).
CAV_JUNCTION = (24.0, 14.0)
JUNCTION_RINGS = ("inner",)
RIBBON_NOTCH = 13.6           # junction tiles: ribbon exit notch at the OUT end, width
CAV_WALL = 1.6
CAV_DEPTH = 4.4     # parts lie <= 3 mm tall
CEIL = 1.6          # cavity ceiling: parts troughs / solder wells sink up to 0.8 into it
POCKET = 2.0        # under-tiles: ceramic + joints pocket above the cavity floor
WIRE = (3.2, 2.6)   # wire channel / exit notch: width, height from the underside
SPOKES = {"outer": 8, "central": 6, "inner": 4}
LABEL_TAB = (16.0, 8.0, 1.2)   # w, h, thickness of the label tab (on the bed)
LABEL_DEPTH = 0.6
BED = 250.0         # P1S bed 256 mm, less a margin
PLA_DENSITY = 1.24  # g/cm3 (solid PLA); foaming PLA prints at roughly half that

H_BESIDE = RECESS + CEIL + CAV_DEPTH                     # 6.0
H_UNDER = POCKET + CEIL + CAV_DEPTH                      # 8.0 (unchanged)

# Circuit layout in the cavity's own frame (u along it, IN end at -u; v across), copied
# from piezo_module.scad: signal row v=+4.5, GND bus v=-4.5.
SIG_V, GND_V = 4.5, -4.5
X_IN, X_A, X_B, X_OUT = -16.0, -4.0, 7.0, 16.0
# (u, v, length along u, width along v, sink) rectangles; parts lie in shallow troughs
TROUGHS = [((X_IN + X_A) / 2, SIG_V, 6.5, 2.9, 0.5),    # R1 1k
           ((X_A + X_B) / 2, SIG_V, 4.2, 2.4, 0.5),     # D1 1N4148
           (X_A, 0.0, 3.2, 5.4, 0.5),                   # Z1 1N4728, sig row to GND row
           (X_B - 1.5, 0.0, 2.9, 6.5, 0.5),             # R2 1M
           (0.0, SIG_V, 34.0, 1.0, 0.4),                # signal-row lead groove
           (0.0, GND_V, 38.0, 1.2, 0.6)]                # GND bus groove (bare tinned wire)
CAP = (X_B + 4, 0.0, 5.8, 0.6)                          # C1 10 nF disc lying flat: u, v, d, sink
WELLS = [(X_IN, SIG_V), (X_A, SIG_V), (X_B, SIG_V), (X_OUT, SIG_V),
         (X_A, GND_V), (X_B - 1.5, GND_V), (X_B + 4, GND_V)]   # 3 x 3 mm, 0.8 deep
POST = (-13.0, 0.0, 2.2)                                # strain-relief post between the input wires
# 17 Dec, Hall lids (step H3): the 10-way ribbon comes in through the OUT-end notch and fans out:
# pin 1 3V3H -> this well (a short tinned wire in it; every sensor's VCC joins it), pins 2, 8, 10
# -> the GND bus (every sensor's GND joins it), pin 9 PZ -> the X_OUT well (node B), H0-H4 spliced
# to the sensors' OUT wires (heatshrink).
V3H_WELL = (16.2, -0.8, 3.4, 5.0)                       # u, v, length along u, width along v (0.8 deep)
IN_HOLE_U = -16.3                                       # under-tiles: wire hole at the IN end (3.5 mm)
TOP_GROOVE = (3.2, 2.0)                                 # under-tiles: pocket-to-hole groove in the top face: width, depth

# fixings (PLAN.md, "What holds what"): magnets hold each skin on (gravity helps), 2 pins
# locate it, the cavity lid hangs underneath so it is screwed (M2 x 6 self-tappers)
MAG = (6.3, 2.1)        # magnet pocket: diameter, depth (6 x 2 mm N35 discs, superglued)
MAG_BOSS_R = 4.2        # round column under each tile magnet (the rim is only 2.4 wide)
MAG_SMALL = (4.3, 2.1)  # inner pads (5 Dec): 4 x 2 mm N35 discs, so the small pads get both piezo
MAG_SMALL_BOSS_R = 3.2  # clamps and 3-6 rim magnets (6 x 2 left I0 with 2 rim magnets, no clamps)
SMALL_MAG_RINGS = ("inner",)
MAG_PITCH = 30.0        # one rim magnet about every 30 mm of rim ...
MAG_MIN = 6             # ... and at least 6, plus 2 clamping the piezo
DOWEL_HOLE = (3.2, 4.0) # dowel hole in the tile top: diameter (press fit on a 3 mm dowel), depth
PIN = (3.0, 6.0)        # the loose locating dowel: diameter, length (steel, or printed)
PIN_HOLE = (3.4, 2.4)   # its hole in the skin underside: diameter (slip fit), depth
PIN_BOSS_R = 3.0
LID_BOSS = (5.2, 1.7, 6.0)   # lid screw boss: diameter, M2 pilot diameter, pilot depth
LID_T = 2.0             # lid plate thickness: the circuit layout is sunk up to 0.8 into its top
SKIN_MIN = 3.0          # skin thickness at its thinnest (a magnet pocket is 2.1 deep)
OVERLAY_CLEAR = 0.0     # TPU top layer runs to the skin edge (the groove fill clears both)
SKIN_GROOVE_CUT = False # vertical groove-wall skin edges: rejected 5 Dec (see build_skin3d)
GROOVE = 1.5            # groove between neighbouring skins, measured across, the same at every height
SKIN_OVERHANG = 15.0    # the skin is built this much beyond the tile outline, then cut by the groove walls
PIEZO_COVER = 2.0      # skin left over the piezo, which is glued into a pocket in the skin's underside
PIEZO_T = 0.6           # disc thickness, brass + ceramic (placeholder: measure)
PIEZO_CLEAR = 0.2       # pocket radius = disc radius + this (snug, for gluing)
SURFACE = os.path.join(HERE, "surface.npz")   # playing surface from scan_surface.py (drum frame)

# Hall sensors (16 Dec 2026, ../hall/HALL.md): where they go comes from hall_sensors.json
# (../hall/hall_layout.py). Each is a TO-92 Hall sensor (DRV5055A1, or SS49E) glued flat, branded
# face up, into a pocket in the skin's underside: a round counterbore for the bent leads, then a
# rectangular seat that fixes the sensor's position and leaves HALL_COVER of PLA over it (plus
# the TPU top layer). Its 3 wires drop through a hole in the tile to the cavity. With Hall sensors
# the skins carry NO magnets (they would offset the sensors and tug at the stick's tip magnet):
# each skin is screwed down from below, M2 x 6 self-tappers through the tile into the skin.
HALL_FILE = os.path.join(HERE, "hall_sensors.json")
HALL_POCKET_R = 3.7          # round counterbore, from the skin underside up to the seat
HALL_SEAT = (4.4, 3.4, 1.7)  # rectangular seat for the TO-92 body (4.0 x 3.0-3.15 x 1.5-1.6): L, W, depth
HALL_COVER = 1.0             # PLA left over the sensor's face
HALL_HOLE_R = 2.6            # wire hole through the tile under each sensor
HALL_BOSS_R = 4.4            # (old round column; now see hall_geom)
# 16 Dec (owner: "don't just rely on glue"): each sensor is CLAMPED. A soft TPU keeper under the
# sensor's back stands on the tile top and is squeezed KEEP_PRELOAD when the skin is screwed
# down, holding the sensor up in its seat (glue only locates it). So the tile is solid under the
# body, and the wire hole moves out under the bent legs, in a leg slot on ONE side of the seat
# (the sensor fits one way round and can't slide into the slot: it is narrower than the body).
# Each sensor's legs point whichever of 4 ways has most room (L["hall_ang"]).
HALL_BODY = (4.0, 3.0, 1.55)  # DRV5055 LPG body: along the leg row, across it, thick
LEG_SLOT = (3.4, 2.5)         # skin: slot for the bent legs beyond the seat: width, length
HALL_WIRE = (2.0, 3.2, 3.3)   # tile: wire hole, a stadium: length along the leg row, width, centre offset
HALL_COL = (5.0, 1.2)         # tile: column under body and hole: radius, centre offset toward the legs
KEEP = (4.2, 3.2)             # TPU keeper footprint (in the seat, under the body)
KEEP_PRELOAD = 0.3            # keeper squeeze when the skin is screwed down
SKIN_SCREWS = {"outer": 5, "central": 4, "inner": 3}
SCREW_BOSS_R = 3.6           # tile column under each skin screw
SCREW_CLEAR = 2.4            # clearance hole through the tile (M2)
SCREW_HEAD = 4.4             # head counterbore from the tile underside ...
SCREW_L = 6.0                # M2 x 6 pan-head self-tappers (in hand)
SCREW_BITE = (2.5, 4.0)      # thread into the skin: at least, at most. The tile's counterbore sets the
                             # floor under the head to SCREW_L - bite, so the tip stops ...
SCREW_SKIN_LEFT = 0.8        # ... this far under the playing face (thin central and inner skins)
SCREW_SKIN_LEFT_INNER = 0.5  # inner skins are 3.0-3.3 mm over most of their free area; the tip still
                             # has 0.5 mm of PLA plus the 1.5 mm TPU top over it (sensors have 1.0)
SCREW_PILOT_D = 1.6          # pilot in the skin's underside
SCREW_SENSOR_GAP = 7.0       # screws and dowels this far (centre to centre) from any Hall sensor: use
                             # A2 stainless (barely magnetic) or brass where you can; steel bends the field
SURF = None                  # the playing surface, set in main() (screws need the skin's thickness)


def disc_sizes():
    """[disc, ceramic] diameters for 'large' and 'small' from piezo_mount.scad."""
    src = open(os.path.join(HERE, "piezo_mount.scad")).read()
    out = {}
    for name in ("large", "small"):
        m = re.search(rf"^{name}\s*=\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", src, re.M)
        out[name] = (float(m.group(1)), float(m.group(2)))
    return out


# ---------------- 2D helpers ----------------
def cs_poly(shp):
    """shapely Polygon -> CrossSection."""
    rings = [list(shp.exterior.coords)[:-1]] + [list(r.coords)[:-1] for r in shp.interiors]
    return CrossSection(rings, FillRule.EvenOdd)


def cs_circle(c, r, n=96):
    return CrossSection.circle(r, n).translate(tuple(c))


def cs_rect(c, w, h, ang):
    return CrossSection.square((w, h), True).rotate(ang).translate(tuple(c))


def cs_seg(p, q, w):
    """Rectangle of width w from p to q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    return cs_rect((p + q) / 2, np.hypot(*d) + w, w, np.degrees(np.arctan2(d[1], d[0])))


def sh_rect(c, w, h, ang):
    return stranslate(srotate(box(-w / 2, -h / 2, w / 2, h / 2), ang, origin=(0, 0)), *c)


def slab(cs, z0, z1):
    if cs.is_empty():
        return Manifold()                      # extruding nothing is an invalid construction
    return cs.extrude(z1 - z0).translate((0, 0, z0))


def hall_geom(q, ang):
    """Plan shapes for one Hall sensor at q, legs toward -v rotated by ang (deg): seat, leg slot,
    keeper, tile wire hole, tile column (CrossSections) and the hole as a shapely shape."""
    q = np.asarray(q, float)
    a = np.radians(ang)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    at = lambda u, v: q + R @ np.array([u, v])
    hl, hw, _ = HALL_SEAT
    ls_w, ls_l = LEG_SLOT
    wl, ww, wo = HALL_WIRE
    seat = cs_rect(q, hl, hw, ang)
    slot = cs_rect(at(0, -(hw / 2 + ls_l / 2) + 0.01), ls_w, ls_l + 0.02, ang)
    keep = cs_rect(q, KEEP[0], KEEP[1], ang)
    hole = cs_seg(at(-wl / 2, -wo), at(wl / 2, -wo), ww)
    hole = hole.offset(0, JoinType.Round)  # (cs_seg is square-ended; good enough as a slot)
    col = cs_circle(at(0, -HALL_COL[1]), HALL_COL[0], 48)
    hole_sh = LineString([tuple(at(-wl / 2, -wo)), tuple(at(wl / 2, -wo))]).buffer(ww / 2)
    return dict(seat=seat, slot=slot, keep=keep, hole=hole, col=col, col_c=at(0, -HALL_COL[1]), hole_sh=hole_sh,
                body_sh=sh_rect(tuple(q), hl, hw, ang))


def hall_angles(L, lid):
    """Pick each sensor's leg direction (0/90/180/270): the wire hole as far as it can be from the
    cell edge, the piezo pocket, lid bosses and the other sensors."""
    cell, pz = L["cell"], np.asarray(L["pz"])
    pocket = Point(pz).buffer(L["disc_d"] / 2 + PIEZO_CLEAR)
    bosses = [Point(b).buffer(LID_BOSS[0] / 2) for b in lid]
    angs = []
    for i, q in enumerate(L["hall"]):
        others = [sh_rect(tuple(o), HALL_SEAT[0], HALL_SEAT[1], 0).buffer(1.0) for j, o in enumerate(L["hall"]) if j != i]
        best = None
        for ang in (0, 90, 180, 270):
            g = hall_geom(q, ang)
            h = g["hole_sh"].union(g["body_sh"])
            d = min([cell.exterior.distance(h) if cell.contains(h) else -1.0, pocket.distance(g["hole_sh"])]
                    + [b.distance(g["hole_sh"]) for b in bosses] + [o.distance(g["hole_sh"]) for o in others])
            if best is None or d > best[0] + 1e-6:
                best = (d, ang)
        angs.append(best[1])
        if best[0] < 0.8:
            L["warn"].append(f"Hall at ({q[0]:.0f}, {q[1]:.0f}): wire hole only {best[0]:.1f} mm clear")
    return angs


def text_cs(s, size, c, ang=0.0, mirror=True):
    """Text outline as a CrossSection, centred on c. mirror=True so it reads from below."""
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [p for p in tp.to_polygons() if len(p) >= 3]
    allp = np.vstack(polys)
    mid = (allp.min(0) + allp.max(0)) / 2
    polys = [(p - mid) * ([-1, 1] if mirror else [1, 1]) for p in polys]
    return CrossSection([p.tolist() for p in polys], FillRule.EvenOdd).rotate(ang).translate(tuple(c))


def seen_from_above(t):
    """tiles.json is in plan coordinates (x, z) of the drum frame. That frame is right-handed
    with y up, so (x, z) drawn with z up is the drum seen from BELOW. Parts print face up, so
    every outline is mapped to the view from above, (x, -z); without this every part is a
    mirror image of its pad."""
    t = dict(t)
    t["polygon"] = [[x, -z] for x, z in t["polygon"]]
    t["piezo"] = [t["piezo"][0], -t["piezo"][1]]
    p = dict(t["pose"])
    p["y"], p["angle"] = -p["y"], -p["angle"]
    t["pose"] = p
    return t


def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)


# ---------------- one tile ----------------
def plan_tile(t, sizes):
    """2D layout decisions for a tile, in pan coordinates (shapely)."""
    cell = Polygon(t["polygon"]).buffer(-GAP_EXTRA, join_style=2)
    if cell.geom_type != "Polygon":
        cell = max(cell.geoms, key=lambda g: g.area)
    # Biggest disc whose seat fits inside the rim with SEAT_MARGIN to spare, the disc moved
    # at most MAX_OFFSET from the pad centre if that helps (the hub may merge into the rim).
    pad_c = np.array(t["piezo"])
    inner_rim = cell.buffer(-RIM_W)
    size, pz = None, None
    for name in ((t["piezo_size"],) if "piezo_size" in t else ("large", "small")):
        seat = (sizes[name][0] + SEAT_CLEAR) / 2
        best = None
        for dx in np.arange(-MAX_OFFSET, MAX_OFFSET + 0.01, 0.5):
            for dy in np.arange(-MAX_OFFSET, MAX_OFFSET + 0.01, 0.5):
                if np.hypot(dx, dy) > MAX_OFFSET:
                    continue
                q = pad_c + (dx, dy)
                margin = inner_rim.exterior.distance(Point(q)) - seat if inner_rim.contains(Point(q)) else -1
                if margin >= SEAT_MARGIN and (best is None or np.hypot(dx, dy) < best[0]):
                    best = (np.hypot(dx, dy), q)
        if best is not None:
            size, pz = name, best[1]
            break
    if size is None:
        size, pz = "small", pad_c
    disc_d, ceramic_d = sizes[size]
    seat_r = (disc_d + SEAT_CLEAR) / 2
    hole_r = (ceramic_d + CERAMIC_CLEAR) / 2
    hub_r = seat_r + HUB_W
    p = t["pose"]
    under = p["layer"] == "under"
    c0 = np.array([p["x"], p["y"]])
    a = np.radians(p["angle"])
    eu = np.array([np.cos(a), np.sin(a)])
    if not under and np.dot(pz - c0, eu) > 0:      # beside: IN end (-u) towards the piezo
        eu = -eu
    hub = np.asarray(t.get("hub", (0.0, 0.0)))      # the pan axis: (0, 0) in plan, given in a pad's own frame
    if under and np.dot(hub - c0, eu) < 0:          # under: OUT end (+u) towards the pan centre (mux hub)
        eu = -eu
    ev = np.array([-eu[1], eu[0]])
    ang = np.degrees(np.arctan2(eu[1], eu[0]))
    to_pan = lambda u, v: c0 + u * eu + v * ev
    junction = bool(t.get("hall")) and t["ring"] in JUNCTION_RINGS
    cav = CAV_JUNCTION if junction else CAV
    cav_in = sh_rect(c0, cav[0], cav[1], ang)
    cav_out = cav_in.buffer(CAV_WALL, join_style=2)
    warn = []
    inner = cell.buffer(-RIM_W)
    if not inner.buffer(0.01).contains(Point(pz).buffer(seat_r)):
        warn.append("piezo seat cuts into the rim")
    if cav_in.distance(cell.exterior) < 1.0 or not cell.contains(cav_in):
        warn.append("cavity cuts into the rim")
    if not under and cav_in.distance(Point(pz)) < hole_r + 1.0:
        warn.append("cavity close to the ceramic hole")
    # input wires: beside -> channel from the ceramic hole to the IN end wall, round the outside;
    # under -> a hole in the floor, inside the ceramic pocket, clear of the parts, nearest the IN end
    wire_path, slot = None, None
    if not under:
        wire_path = [pz, to_pan(-cav[0] / 2 - CAV_WALL - WIRE[0], 0), to_pan(-cav[0] / 2 + 1.0, 0)]
    else:
        # wires leave the ceramic pocket along a groove in the top face (covered by the
        # skin) and drop through a hole at the IN end, beside the strain-relief post
        slot = to_pan(-cav[0] / 2 + (IN_HOLE_U + CAV[0] / 2), 0)
        wire_path = None
    # label tab: against the hub, away from the cavity, clear of the wire channel
    keep_out = cav_out.buffer(0.8)
    if wire_path is not None:
        from shapely.geometry import LineString
        keep_out = keep_out.union(LineString(wire_path).buffer(WIRE[0] / 2 + 0.8))
    away = np.degrees(np.arctan2(*(pz - c0)[::-1]))
    label = None
    for (lw, lh, tsize) in (LABEL_TAB[:2] + (4.6,), (11.0, 6.0, 3.4)):
        for da in [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]:
            aa = np.radians(away + da)
            for dr in (0, 2, 4, 6, 8, 10):
                c = pz + (hub_r + lh / 2 - 0.5 + dr) * np.array([np.cos(aa), np.sin(aa)])
                rect = sh_rect(c, lw, lh, np.degrees(aa) - 90)
                if inner.contains(rect) and not rect.intersects(keep_out):
                    label = (c, np.degrees(aa) - 90, lw, lh, tsize)
                    break
            if label:
                break
        if label:
            break
    # direction of the black-wire joint notch: towards the wires' way out
    jdir = (wire_path[1] if wire_path is not None else slot) - pz
    jdir = jdir / np.hypot(*jdir)
    if np.hypot(*(pz - pad_c)) > 0.01:
        warn.append(f"disc {np.hypot(*(pz - pad_c)):.1f} mm off centre")
    L = dict(size=size, disc_d=disc_d, ceramic_d=ceramic_d, cell=cell, pz=pz, seat_r=seat_r, hole_r=hole_r,
             hub_r=hub_r, under=under, cav_in=cav_in, cav_out=cav_out, pose=p, ang=ang, to_pan=to_pan,
             wire_path=wire_path, slot=slot, jdir=jdir, label=label, warn=warn,
             mag=MAG_SMALL if t["ring"] in SMALL_MAG_RINGS else MAG,
             mag_boss=MAG_SMALL_BOSS_R if t["ring"] in SMALL_MAG_RINGS else MAG_BOSS_R,
             H=H_UNDER if under else H_BESIDE,
             hall=[np.asarray(q, float) for q in t.get("hall", [])], ring=t["ring"], frame=t.get("frame"),
             cav=cav, junction=junction, cav_out_u=cav[0] / 2 + CAV_WALL, post_u=-cav[0] / 2 + (CAV[0] / 2 + POST[0]))
    L["fix"] = plan_fixings(L)
    return L


def _fix_score(L):
    """How well a plan's fixings came out: (lid screws, skin screws, pins), compared as a tuple.
    The lid first: without its screws it isn't held at all; a skin still has its others."""
    F = L["fix"]
    return (len(F["lid"]), min(len(F.get("screws", [])), SKIN_SCREWS[L["ring"]]), min(len(F["pins"]), 2))


def repose_under(t, sizes):
    """17 Dec: an UNDER tile's cavity was placed for the old, centred piezo. hall_layout.py moved
    the piezo off centre to make room for the centre sensor, so on the inner pads piezo and cavity
    ended up side by side and filled the tile (I0: no skin screws, no lid bosses; I4: 1 screw).
    If the tile is short of fixings, try cavity poses that keep the ceramic over the cavity and
    keep the one that fits the most. Deterministic, so make_tiles and make_view agree."""
    if t["pose"]["layer"] != "under" or not t.get("hall"):
        return t
    L0 = plan_tile(t, sizes)
    best = (_fix_score(L0), 0.0, t["pose"])
    full = (2, SKIN_SCREWS[t["ring"]], 2)
    if best[0] == full and not L0["warn"]:
        return t
    pz, cell = np.asarray(L0["pz"]), L0["cell"]
    for da in np.arange(0.0, 180.0, 15.0):
        a = t["pose"]["angle"] + da
        eu = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        ev = np.array([-eu[1], eu[0]])
        for du, dv in [(du, dv) for du in np.arange(-16.0, 16.01, 2.0) for dv in (-4.0, -2.0, 0.0, 2.0, 4.0)]:
            c0 = pz + du * eu + dv * ev
            cav = sh_rect(c0, L0["cav"][0], L0["cav"][1], a)     # cheap checks before a full plan
            if not cav.buffer(-2.0).contains(Point(pz)) or not cell.contains(cav.buffer(1.0, join_style=2)):
                continue
            pose = dict(t["pose"], x=float(c0[0]), y=float(c0[1]), angle=float(a))
            L = plan_tile(dict(t, pose=pose), sizes)
            if (not L["cav_in"].buffer(-2.0).contains(Point(L["pz"]))
                    or not L["cav_in"].contains(Point(L["slot"]))
                    or Point(L["pz"]).distance(Point(L["slot"])) < L["hole_r"] + 2.5):
                continue
            if any("cavity" in w or "rim" in w for w in L["warn"]):
                continue
            key = (_fix_score(L), -np.hypot(du, dv) - da / 90.0, pose)
            if key[:2] > best[:2]:
                best = key
    if best[2] is not t["pose"]:
        t = dict(t, pose=best[2])
    return t


def apply_hall(tiles, hall_file=None, sizes=None):
    """Copy each pad's Hall plan (moved piezo, disc, sensors) into its tile, and re-place the
    cavity of under tiles to match (repose_under). Shared by make_tiles and make_view."""
    hall = {h["pad"]: h for h in json.load(open(hall_file or HALL_FILE))}
    sizes = sizes or disc_sizes()
    out = []
    for t in tiles:
        h = hall[t["pad"]]
        t = dict(t, piezo=h["piezo"], piezo_size=h["disc"], hall=h["hall"])
        out.append(repose_under(t, sizes))
    return out, hall


def fps(cands, n, min_sep, fixed=()):
    """Farthest-point picks: up to n of the candidate points, each at least min_sep from the
    others and from the fixed points, spread as evenly as possible."""
    cands = np.asarray(cands, float).reshape(-1, 2)
    chosen = [np.asarray(q, float) for q in fixed]
    picked = []
    dmin = np.full(len(cands), np.inf)
    for q in chosen:
        dmin = np.minimum(dmin, np.hypot(*(cands - q).T))
    while len(picked) < n and len(cands):
        i = int(np.argmax(dmin)) if chosen else 0
        if dmin[i] < min_sep:
            break
        picked.append(cands[i])
        chosen.append(cands[i])
        dmin = np.minimum(dmin, np.hypot(*(cands - cands[i]).T))
    return picked


def grid_in(region, step=0.5):
    from shapely import contains_xy
    if region.is_empty:
        return np.zeros((0, 2))
    b = region.bounds
    gx, gy = np.meshgrid(np.arange(b[0], b[2] + step, step), np.arange(b[1], b[3] + step, step))
    G = np.c_[gx.ravel(), gy.ravel()]
    return G[contains_xy(region, G[:, 0], G[:, 1])]


def plan_fixings(L):
    """Where the lid screws, the piezo-clamp magnets, the rim magnets and the 2 pins go.
    A magnet pocket needs 0.8 mm of wall to the tile's edge and to the piezo seat; its
    column is clipped to the outline (it merges with the rim)."""
    from shapely.geometry import LineString
    cell, pz, tp = L["cell"], np.asarray(L["pz"]), L["to_pan"]
    keep = LineString([pz, pz + L["jdir"] * (L["seat_r"] + 0.8)]).buffer(JOINT[0] / 2 + 0.6)
    if L["wire_path"] is not None:
        keep = keep.union(LineString(L["wire_path"]).buffer(WIRE[0] / 2 + 0.6))
    if L["slot"] is not None:
        keep = keep.union(LineString([pz, L["slot"]]).buffer(TOP_GROOVE[0] / 2 + 0.6)).union(Point(L["slot"]).buffer(2.4))
    if L["label"] is not None:
        c, a, lw, lh, _ = L["label"]
        keep = keep.union(sh_rect(c, lw, lh, a).buffer(0.4))
    hole = Point(pz).buffer(L["hole_r"] + 0.6)      # ceramic through-hole (beside) or top pocket (under)
    # lid screw bosses touch the cavity box. Beside tiles: up to the top of the box. Under
    # tiles: they stop below the ceramic pocket, so they may sit under it.
    r = LID_BOSS[0] / 2
    cw, ch = L["cav"]
    ue, ve = cw / 2 + CAV_WALL + r - 0.4, ch / 2 + CAV_WALL + r - 0.4
    lid_h = (L["H"] - POCKET - 0.6) if L["under"] else (L["H"] - RECESS)
    lid_keep = keep if L["under"] else keep.union(hole)
    L["notch"] = None
    if L["hall"]:            # every Hall tile: the 10-way ribbon leaves through one wide notch at the OUT end
        L["notch"] = sh_rect(tp(L["cav"][0] / 2 + CAV_WALL / 2 + 1.0, 0.0), CAV_WALL + 4.0, RIBBON_NOTCH, L["ang"])
        lid_keep = lid_keep.union(L["notch"].buffer(0.4))
    lid_uv = None
    for pair in (((-ue, 4.8), (ue, 0.0)), ((-cw / 4, ve), (cw / 4, -ve)), ((-cw / 4, -ve), (cw / 4, ve)),
                 ((-ue + 3, ve - 1), (ue - 3, -ve + 1)), ((0, ve), (0, -ve)), ((-ue, 0.0), (ue, 0.0))):
        circ = [Point(*tp(u, v)).buffer(r) for u, v in pair]
        if all(cell.buffer(-0.3).contains(c) and not c.intersects(lid_keep) and not c.intersects(L["cav_in"].buffer(0.3))
               for c in circ):
            lid_uv = pair
            break
    if lid_uv is None:
        # 17 Dec: none of the usual pairs fits (small junction tiles): any 2 places round the
        # cavity wall, as far apart as possible
        okc = lambda c: (cell.buffer(-0.3).contains(c) and not c.intersects(lid_keep)
                         and not c.intersects(L["cav_in"].buffer(0.3)))
        ring_uv = [(u, v) for u in np.arange(-ue, ue + 0.01, 1.0) for v in (-ve, ve)] + \
                  [(u, v) for u in (-ue, ue) for v in np.arange(-ve, ve + 0.01, 1.0)]
        good = [uv for uv in ring_uv if okc(Point(*tp(*uv)).buffer(r))]
        best = max(((a, b) for i, a in enumerate(good) for b in good[i + 1:]),
                   key=lambda ab: np.hypot(ab[0][0] - ab[1][0], ab[0][1] - ab[1][1]), default=None)
        if best is not None and np.hypot(best[0][0] - best[1][0], best[0][1] - best[1][1]) >= ue:
            lid_uv = tuple((float(u), float(v)) for u, v in best)
    if lid_uv is None:
        L["warn"].append("no room for the lid screw bosses")
        lid_uv = ()
    lid = [np.asarray(tp(u, v)) for u, v in lid_uv]
    taken = L["cav_out"].buffer(0.4).union(keep).union(hole)
    for q in lid:
        taken = taken.union(Point(q).buffer(r + 0.4))
    if L["hall"]:
        return plan_fixings_hall(L, keep, hole, taken, lid, lid_uv, lid_h)
    MAG, MAG_BOSS_R = L["mag"], L["mag_boss"]
    pr = MAG[0] / 2 + 0.8                                            # pocket + wall
    ok_mag = cell.buffer(-pr).difference(Point(pz).buffer(L["seat_r"] + pr)).difference(taken.buffer(MAG_BOSS_R - pr + 0.4))
    # 2 clamp magnets as close to the seat as allowed, as far apart as possible
    ring = ok_mag.intersection(Point(pz).buffer(L["seat_r"] + pr + 1.5))
    clamps = fps(grid_in(ring), 2, 2 * MAG_BOSS_R + 0.8)
    if len(clamps) < 2:
        L["warn"].append(f"only {len(clamps)} piezo-clamp magnets fit")
    # 2 locating pins next, on their own columns, as far apart as possible: they come before the
    # rim magnets so a small pad never ends up with 1 (5 Dec: I0 did)
    taken2 = taken
    for q in clamps:
        taken2 = taken2.union(Point(q).buffer(MAG_BOSS_R + 0.4))
    ok_pin = cell.buffer(-(PIN[0] / 2 + 1.0)).difference(Point(pz).buffer(L["seat_r"] + PIN[0] / 2 + 0.8)).difference(taken2.buffer(PIN_BOSS_R - PIN[0] / 2))
    pins = fps(grid_in(ok_pin), 2, 10.0)
    # rim magnets: about every MAG_PITCH, at least MAG_MIN, near the edge and spread out
    for q in pins:
        ok_mag = ok_mag.difference(Point(q).buffer(PIN_BOSS_R + 0.4 + MAG_BOSS_R - pr))
    band = ok_mag.intersection(cell.exterior.buffer(pr + 3.0))
    n = max(MAG_MIN, int(np.ceil(cell.exterior.length / MAG_PITCH)))
    mags = fps(grid_in(band), n, 2 * MAG_BOSS_R + 0.8, fixed=clamps)
    if len(pins) < 2:
        L["warn"].append("fewer than 2 locating pins")
    return dict(lid=lid, lid_uv=lid_uv, lid_h=lid_h, clamps=clamps, mags=mags, pins=pins)


def plan_fixings_hall(L, keep, hole, taken, lid, lid_uv, lid_h):
    """Hall tiles: no magnets. Skin screws (SKIN_SCREWS per pad) where the skin is thick enough,
    spread out, clear of the sensors, the piezo and the cavity; then the 2 locating pins (print
    them, or use brass: steel is kept SCREW_SENSOR_GAP from the sensors too)."""
    cell, pz = L["cell"], np.asarray(L["pz"])
    sens = MultiPoint([tuple(q) for q in L["hall"]]) if L["hall"] else Point(1e6, 1e6)
    pocket = Point(pz).buffer(L["disc_d"] / 2 + PIEZO_CLEAR + 2.0)
    L["hall_ang"] = hall_angles(L, lid)
    holes_sh = [hall_geom(q, a)["hole_sh"] for q, a in zip(L["hall"], L["hall_ang"])]
    for q, h in zip(L["hall"], holes_sh):   # a hole may cross the wire channel or joint notch (both empty); not a lid boss
        if any(h.distance(Point(b)) < LID_BOSS[0] / 2 + 0.4 for b in lid):
            L["warn"].append(f"Hall hole at ({q[0]:.0f}, {q[1]:.0f}) cuts a lid screw boss")
    taken = taken.union(pocket).union(sens.buffer(SCREW_SENSOR_GAP))
    for h in holes_sh:
        taken = taken.union(h)
    ok = cell.buffer(-(SCREW_PILOT_D / 2 + 2.0)).difference(taken.buffer(SCREW_BOSS_R))
    cand = grid_in(ok, 1.0)
    th = np.full(len(cand), SKIN_MIN)
    if SURF is not None and L["frame"] is not None and len(cand):
        from surface_cells import height_on_normal, OVERLAY_T
        th = np.nan_to_num(height_on_normal(SURF, L["frame"], cand[:, 0], cand[:, 1]) - OVERLAY_T, nan=0.0)
    left = SCREW_SKIN_LEFT_INNER if L["ring"] == "inner" else SCREW_SKIN_LEFT
    keep_c = th >= SCREW_BITE[0] + left
    cand, th = cand[keep_c], th[keep_c]
    n = SKIN_SCREWS[L["ring"]]
    screws = fps(cand, n, 12.0 if L["ring"] != "inner" else 8.0)
    bite = [float(np.clip(th[np.argmin(np.hypot(*(cand - q).T))] - left, *SCREW_BITE)) for q in screws]
    if len(screws) < n:
        L["warn"].append(f"only {len(screws)} of {n} skin screws fit")
    taken2 = taken
    for q in screws:
        taken2 = taken2.union(Point(q).buffer(SCREW_BOSS_R + 0.4))
    ok_pin = cell.buffer(-(PIN[0] / 2 + 1.0)).difference(taken2.buffer(PIN_BOSS_R))
    pins = fps(grid_in(ok_pin), 2, 10.0)
    if len(pins) < 2:
        L["warn"].append("fewer than 2 locating pins")
    L["hall_routes"] = hall_routes(L, screws, pins, lid)
    return dict(lid=lid, lid_uv=lid_uv, lid_h=lid_h, clamps=[], mags=[], pins=pins, screws=screws, bite=bite)


def hall_routes(L, screws, pins, lid):
    """17 Dec: each sensor's 3 wires run in a WIRE-sized channel in the tile's underside from its
    wire hole to the cavity (crossing spokes, hub ring and cavity wall as notches), clear of the
    screw counterbores, pin holes, lid bosses and the rim. A straight run to the nearest reachable
    point of the cavity wall, else one bend. [] for a sensor whose hole opens into the cavity."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    hw = WIRE[0] / 2
    avoid = unary_union([Point(q).buffer(SCREW_HEAD / 2 + 0.6) for q in screws]
                        + [Point(q).buffer(DOWEL_HOLE[0] / 2 + 1.0) for q in pins]
                        + [Point(q).buffer(LID_BOSS[0] / 2 + 0.4) for q in lid]
                        + ([L["notch"]] if L.get("notch") is not None else []))
    inner = L["cell"].buffer(-RIM_W)
    cav = L["cav_in"]
    ring = cav.exterior
    targets = [ring.interpolate(d) for d in np.arange(0.0, ring.length, 1.0)]

    def ok(a, b):
        seg = LineString([a, b]).buffer(hw)
        return inner.contains(seg.difference(cav)) and not seg.intersects(avoid)
    routes = []
    for q, ang in zip(L["hall"], L["hall_ang"]):
        a = hall_geom(q, ang)["hole_sh"].centroid
        if hall_geom(q, ang)["hole_sh"].intersects(cav):
            routes.append([])
            continue
        tg = sorted(targets, key=lambda b: a.distance(b))
        best = next(([np.array(a.coords[0]), np.array(b.coords[0])] for b in tg if ok(a, b)), None)
        if best is None:
            mids = sorted((Point(m) for m in grid_in(inner, 2.0)), key=lambda m: a.distance(m) + m.distance(cav))
            for m in mids:
                if not ok(a, m):
                    continue
                b = next((b for b in sorted(targets, key=lambda b: m.distance(b)) if ok(m, b)), None)
                if b is not None:
                    best = [np.array(a.coords[0]), np.array(m.coords[0]), np.array(b.coords[0])]
                    break
        if best is None:
            L["warn"].append(f"no wire channel from the sensor at ({q[0]:.0f}, {q[1]:.0f}) to the cavity")
            best = []
        routes.append(best)
    return routes


def circuit_cuts(hall=False):
    """Part troughs, cap seat and solder wells, sunk into the lid's top face (cavity frame:
    u along the cavity, IN end at -u; v across). The lid prints flat, so these are plain
    recesses; in the cavity ceiling they made holes in a bridge (cantilevers, floating bits)."""
    top = LID_T
    cuts = Manifold()
    for (u, v, l, w, sink) in TROUGHS:
        cuts = cuts + slab(cs_rect((u, v), l, w, 0), top - sink, top + 1)
    cuts = cuts + slab(cs_circle((CAP[0], CAP[1]), CAP[2] / 2, 48), top - CAP[3], top + 1)
    for u, v in WELLS:
        cuts = cuts + slab(cs_rect((u, v), 3, 3, 0), top - 0.8, top + 1)
    if hall:
        u, v, l, w = V3H_WELL
        cuts = cuts + slab(cs_rect((u, v), l, w, 0), top - 0.8, top + 1)
    return cuts


def build_tile(t, L):
    H = L["H"]
    pz, ang, tp = L["pz"], L["ang"], L["to_pan"]
    cell = cs_poly(L["cell"])
    top = H - RECESS                                              # top of spokes / cavity box
    rim = cell - cell.offset(-RIM_W, JoinType.Miter)
    n = SPOKES[t["ring"]]
    spokes = CrossSection()
    for i in range(n):
        a = ang + i * 360.0 / n
        c = pz + 200 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        spokes = spokes + cs_rect(c, 400, SPOKE_W, a)
    hub = cs_circle(pz, L["hub_r"])
    cav_out = cs_poly(L["cav_out"])
    cav_in = cs_poly(L["cav_in"])
    F = L["fix"]
    cols = CrossSection()
    for q in F["mags"] + F["clamps"]:
        cols = cols + cs_circle(q, L["mag_boss"], 48)
    for q in F["pins"]:
        cols = cols + cs_circle(q, PIN_BOSS_R, 48)
    for q in F.get("screws", []):
        cols = cols + cs_circle(q, SCREW_BOSS_R, 48)
    for q, a in zip(L["hall"], L.get("hall_ang", [])):
        cols = cols + hall_geom(q, a)["col"]        # solid under the keeper (over the cavity: its ceiling)
    lidb = CrossSection()
    for q in F["lid"]:
        lidb = lidb + cs_circle(q, LID_BOSS[0] / 2, 48)
    # 16 Dec: a column standing clear of rim, spokes, hub and cavity wall printed as a loose ring;
    # tie each such column to the nearest of them with a spoke-wide strip
    frame_sh = Polygon()
    for pp in ((rim + spokes + hub + cav_out) ^ cell).to_polygons():   # contours, holes included: even-odd
        if len(pp) > 2:
            frame_sh = frame_sh.symmetric_difference(Polygon(pp).buffer(0))
    col_list = ([(q, L["mag_boss"]) for q in F["mags"] + F["clamps"]] + [(q, PIN_BOSS_R) for q in F["pins"]]
                + [(q, SCREW_BOSS_R) for q in F.get("screws", [])]
                + [(np.asarray(q) + hall_geom(q, a)["col_c"] - np.asarray(q), HALL_COL[0])
                   for q, a in zip(L["hall"], L.get("hall_ang", []))])
    for q, r in col_list:
        c = Point(*q)
        if not c.buffer(r).intersects(frame_sh):
            f = nearest_points(frame_sh, c)[0]
            d = np.array([f.x, f.y]) - np.asarray(q)
            e = np.asarray(q) + d * (1 + 0.6 / max(np.hypot(*d), 1e-6))     # 0.6 mm into the frame
            cols = cols + cs_seg(q, e, SPOKE_W)
    # each height band as one section, closed by +/-0.05 mm so features that only touch
    # (a column grazing a spoke) fuse into one clean outline; the bands overlap in z
    close = lambda cs: cs.offset(0.05, JoinType.Miter).offset(-0.05, JoinType.Miter) ^ cell
    lower = close(rim + ((spokes + hub + cav_out + cols + lidb) ^ cell))   # lid bosses: the under-tiles'
    upper = close(rim + ((hub + cols) ^ cell))                              # ceramic pocket is cut later
    # one extrusion of the whole footprint, then the lower areas cut down; each cut is grown
    # into empty space so no cut wall lands exactly on an outer wall (clean mesh for slicers)
    base = lower
    # no label tab: printed skin face down it would be a flange hanging in the air (the lid
    # carries the pad name)
    solid = slab(base, 0, H)
    if RECESS > 0:
        solid = solid - slab((lower - upper).offset(0.5, JoinType.Miter) - upper, top, H + 1)   # spokes, box stop short
    # piezo: seat for the brass rim at the skin face, free hole under the ceramic,
    # notch for the black wire's joint on the rim
    if "frame" not in t:      # true-surface tiles: the disc is glued into the skin, so no seat here
        solid = solid - slab(cs_circle(pz, L["seat_r"]), H - SEAT_DEPTH, H + 1)
    jd = L["jdir"]
    solid = solid - slab(cs_seg(pz, pz + jd * (L["seat_r"] + 0.8), JOINT[0]), H - JOINT[1], H + 1)
    # cavity, opening downward
    solid = solid - slab(cav_in, -1, CAV_DEPTH)                       # plain ceiling: one clean bridge
    if L["under"]:
        solid = solid - slab(cs_circle(pz, L["hole_r"]), H - POCKET, H + 1)          # ceramic + joints pocket
        solid = solid - slab(cs_circle(L["slot"], 1.75, 24), -1, H + 1)               # wires down into the cavity
        solid = solid - slab(cs_seg(pz, L["slot"], TOP_GROOVE[0]), H - TOP_GROOVE[1], H + 1)   # covered groove to it
    else:
        solid = solid - slab(cs_circle(pz, L["hole_r"]), -1, H + 1)                  # ceramic hole, wires drop out
        wp = L["wire_path"]
        solid = solid - slab(cs_seg(wp[0], wp[1], WIRE[0]) + cs_seg(wp[1], wp[2], WIRE[0]), -1, WIRE[1])
    solid = solid + slab(cs_circle(tp(L["post_u"], POST[1]), POST[2] / 2, 24), 0, CAV_DEPTH + 0.01)   # strain-relief post
    # output end: SIG notch on the signal row, GND / GND-OUT notch on the bus row (junction
    # tiles: one notch for the flat ribbon)
    cw = L["cav"][0]
    for v, w in (((0.0, RIBBON_NOTCH),) if L["hall"] else ((SIG_V, WIRE[0]), (GND_V, WIRE[0] + 1.0))):
        solid = solid - slab(cs_rect(tp(cw / 2 + CAV_WALL / 2, v), CAV_WALL + 2, w, ang), -1, WIRE[1])
    for q in F["mags"] + F["clamps"]:
        solid = solid - slab(cs_circle(q, L["mag"][0] / 2, 48), H - L["mag"][1], H + 1)
    for q in F["pins"]:
        solid = solid - slab(cs_circle(q, DOWEL_HOLE[0] / 2, 32), H - DOWEL_HOLE[1], H + 1)
    for q, b in zip(F.get("screws", []), F.get("bite", [])):
        solid = solid - slab(cs_circle(q, SCREW_CLEAR / 2, 24), -1, H + 1)
        solid = solid - slab(cs_circle(q, SCREW_HEAD / 2, 32), -1, H - (SCREW_L - b))   # floor = screw length - bite
    for q, a in zip(L["hall"], L.get("hall_ang", [])):
        solid = solid - slab(hall_geom(q, a)["hole"], -1, H + 1)       # wires (and the 100 nF) under the legs
    for path in L.get("hall_routes", []):                              # their channels to the cavity
        for a, b in zip(path[:-1], path[1:]):
            solid = solid - slab(cs_seg(a, b, WIRE[0]), -1, WIRE[1])
        for m in path[1:-1]:
            solid = solid - slab(cs_circle(m, WIRE[0] / 2, 24), -1, WIRE[1])
    for q in F["lid"]:
        solid = solid - slab(cs_circle(q, LID_BOSS[1] / 2, 24), -1, min(LID_BOSS[2], F["lid_h"] - 0.6))
    return solid


def build_lid(pad, L):
    """Cavity lid and circuit board in one: a plate over the cavity mouth carrying the
    piezo_module.scad layout (part troughs, solder wells, signal and GND-bus grooves) on
    its top, ears for 2 M2 x 6 self-tappers into the tile's lid bosses, pad name engraved
    underneath. The parts rest on it; unscrew it and the circuit comes out with it.
    Prints flat, face up, the way it goes on (u along x, v along y, seen from above)."""
    w, h = L["cav"]
    shape = CrossSection.square((w + 2 * CAV_WALL, h + 2 * CAV_WALL), True)
    for uv in L["fix"]["lid_uv"]:
        shape = shape + cs_circle(uv, LID_BOSS[0] / 2 + 0.8, 48)
    shape = shape.hull()
    m = slab(shape, 0, LID_T)
    if not L["junction"]:                       # junction lids: no circuit, the splices lie on a plain plate
        m = m - circuit_cuts(hall=bool(L["hall"]))
    m = m - slab(cs_circle((L["post_u"], POST[1]), POST[2] / 2 + 0.3, 24), LID_T - 0.6, LID_T + 1)   # strain-relief post seats here
    for uv in L["fix"]["lid_uv"]:
        m = m - slab(cs_circle(uv, 1.2, 24), -1, LID_T + 1)            # M2 clearance
    m = m - slab(text_cs(pad, 5, (0, 0), mirror=True), -1, 0.5)
    return m


def build_skin(t, L, surf):
    """The pad's skin: flat underside on the tile (magnet pockets, pin holes, pad name), top
    shaped like the drum's playing surface relative to the pad's best-fit plane (the frame
    takes the tilt), SKIN_MIN at its thinnest. Prints underside down: no supports.
    Uses the plan outline, so it is only right for near-flat pads (inner ring, tilt < 5 deg);
    central and outer skins wait for the outlines on the true surface (P2).
    With a tile from tiles3d.json (surface_cells.py) the outline is already in the pad's own
    plane and the thickness is measured along its normal, so this is right for every ring."""
    if "frame" in t:
        return build_skin3d(t, L, surf)
    from scipy.interpolate import RegularGridInterpolator
    x, z, Y = surf
    f = RegularGridInterpolator((z, x), Y, bounds_error=False, fill_value=np.nan)
    s = lambda P: f(np.c_[-P[:, 1], P[:, 0]])                       # seen from above: (X, Y) = (x, -z)
    cell = L["cell"]
    bx = cell.bounds
    gx, gy = np.meshgrid(np.arange(bx[0], bx[2], 0.5), np.arange(bx[1], bx[3], 0.5))
    G = np.c_[gx.ravel(), gy.ravel()]
    from shapely import contains_xy
    G = G[contains_xy(cell, G[:, 0], G[:, 1])]
    sg = s(G)
    ok = ~np.isnan(sg)
    A = np.c_[G[ok], np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(A, sg[ok], rcond=None)
    rel = sg[ok] - A @ coef
    lo = rel.min()
    tilt = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))

    def height(P):
        h = s(P) - (np.c_[P, np.ones(len(P))] @ coef) - lo
        h = np.where(np.isnan(h), 0.0, np.clip(h, 0, None))
        return SKIN_MIN + h

    m = slab(cs_poly(cell), 0, 1).refine_to_length(0.8)
    m = m.warp_batch(lambda V: np.c_[V[:, 0], V[:, 1], V[:, 2] * height(V[:, :2])])
    return skin_cuts(m, t, L), tilt, rel.max() - lo


def build_skin3d(t, L, surf):
    """Skin in the pad's own frame (tiles3d.json): z = 0 is the flat underside, the top is the
    playing surface measured along the plane normal (SKIN_MIN at its thinnest, by construction
    of the frame's origin in surface_cells.py)."""
    from surface_cells import height_on_normal, OVERLAY_T
    cell = L["cell"]

    def height(P):
        # the PLA stops OVERLAY_T below the playing surface; the TPU top layer makes up the rest
        h = height_on_normal(surf, t["frame"], P[:, 0], P[:, 1]) - OVERLAY_T
        return np.where(np.isnan(h), SKIN_MIN, np.clip(h, SKIN_MIN, None))

    L["skin_top"] = height
    # Edges square to the pad's plane. (Tried 5 Dec: cutting them by vertical walls along the
    # groove lines, for an even groove. On the 35 deg outer pads that moved the flat underside
    # 7 mm off its tile on one side and 11 mm past it on the other, losing magnets and clashing
    # with the central skins. The grooves are filled flush with TPU instead: carrier.py.)
    m = slab(cs_poly(cell), 0, 1).refine_to_length(1.0)
    m = m.warp_batch(lambda V: np.c_[V[:, 0], V[:, 1], V[:, 2] * height(V[:, :2])])
    if SKIN_GROOVE_CUT:
        m = slab(cs_poly(cell.buffer(SKIN_OVERHANG, join_style=2)), 0, 1).refine_to_length(1.0)
        m = m.warp_batch(lambda V: np.c_[V[:, 0], V[:, 1], V[:, 2] * height(V[:, :2])]) ^ groove_prism_local(t)
        L["skin_foot"] = section_polys(m, 0.05)        # the flat underside actually left
    hmax = m.bounding_box()[5]
    m = skin_cuts(m, t, L)
    # piezo glued into the skin (owner's idea, 5 Dec): a flat-roofed pocket in the underside
    # leaves PIEZO_COVER of skin over the disc wherever the skin is thicker, so a hit reaches
    # the disc through ~2 mm of PLA instead of the full skin. Brass side up, glued (thin epoxy
    # or CA); the ceramic faces the tile's free hole. Prints as a round bridge (skin face up).
    r = L["disc_d"] / 2 + PIEZO_CLEAR
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    ring = np.vstack([L["pz"]] + [L["pz"] + rr * np.c_[np.cos(ang), np.sin(ang)] for rr in (r / 2, r)])
    over = height(ring).min()                                   # thinnest skin over the disc
    depth = max(over - PIEZO_COVER, PIEZO_T + 0.1)
    m = m - slab(cs_circle(L["pz"], r), -1, depth)
    L["piezo_pocket"] = (depth, over - depth)
    return m, t["tilt_deg"], hmax - SKIN_MIN


def punch_marks(t, cell, top_h):
    """Owner's idea, 5 Dec: the nail-set punch marks along the grooves (groove_lines.py, from the
    scan's grooves), the ones that fall on this pad, as dents in the top face of its TPU top layer
    (flat, as printed: the face-up top, so no supports)."""
    import groove_lines as GL
    from surface_cells import frame_arrays
    O, e1, e2, n = frame_arrays(t["frame"])
    from shapely.geometry import Point as SPoint
    marks = []
    for p in GL.load():
        d = np.array([p["x"], p["y"], p["z"]]) - O
        a, b = float(d @ e1), float(d @ e2)
        if cell.distance(SPoint(a, b)) < p["r"] * 0.5:
            R = (p["r"] ** 2 + p["depth"] ** 2) / (2 * p["depth"])
            marks.append(Manifold.sphere(R, 20).translate((a, b, top_h + R - p["depth"])))
    return Manifold.batch_boolean(marks, OpType.Add) if marks else Manifold()


def build_overlay(t, L):
    """TPU top layer for a skin (5 Dec): OVERLAY_T thick, glued on. Returns the flat sheet to
    print (the skin's outline, OVERLAY_CLEAR inside its edge; Flex TPU Air bends onto the curve
    as it is glued, the curve's arc being < 1% longer than its chord) and the same sheet draped
    on the skin, in the pad frame, for the assembly."""
    from surface_cells import OVERLAY_T
    sheet = slab(cs_poly(L["cell"].buffer(-OVERLAY_CLEAR, join_style=2)), 0, OVERLAY_T)
    sheet = sheet - punch_marks(t, L["cell"], OVERLAY_T)
    top = L["skin_top"]
    draped = sheet.refine_to_length(2.0).warp_batch(lambda V: np.c_[V[:, 0], V[:, 1], top(V[:, :2]) + V[:, 2]])
    return sheet, draped


def skin_cover_note(L):
    """How well the skin's flat underside (cut by the groove walls) still covers its tile."""
    foot, cell = L["skin_foot"], L["cell"]
    pts = np.asarray(cell.exterior.coords)
    from shapely.geometry import Point as SPoint
    short = max(foot.distance(SPoint(p)) for p in pts)          # tile rim left uncovered, worst
    over = max(cell.distance(SPoint(p)) for p in np.asarray(
        (foot if foot.geom_type == "Polygon" else max(foot.geoms, key=lambda g: g.area)).exterior.coords))
    F = L["fix"]
    lost = sum(not foot.buffer(-0.8).contains(SPoint(q).buffer(L["mag"][0] / 2)) for q in F["mags"] + F["clamps"])
    lost += sum(not foot.buffer(-0.8).contains(SPoint(q).buffer(PIN_HOLE[0] / 2)) for q in F["pins"])
    return (f"; underside vs tile: up to {short:.1f} short, {over:.1f} beyond"
            + (f", {lost} FIXINGS OFF THE SKIN" if lost else ""))


def groove_prism_local(t):
    """The vertical prism over this pad's plan groove cell (clipped 2 mm inside the surface edge,
    shrunk by half a groove), in the pad's own frame."""
    from shapely.geometry import Point as SPoint
    from carrier import plan_prism, to_local_fn
    from surface_cells import EDGE_R
    rec = next(r for r in json.load(open(os.path.join(HERE, "tiles.json"))) if r["pad"] == t["pad"])
    c = Polygon(seen_from_above(rec)["polygon"]).buffer(0.6, join_style=2)
    c = c.intersection(SPoint(0, 0).buffer(EDGE_R, 256)).buffer(-GROOVE / 2, join_style=2)
    if c.geom_type != "Polygon":
        c = max(c.geoms, key=lambda g: g.area)
    f = to_local_fn(t)
    return plan_prism(c).refine_to_length(20.0).warp_batch(lambda V: f(V))


def skin_cuts(m, t, L):
    """Magnet pockets, dowel holes and the pad name in the skin's flat underside."""
    F = L["fix"]
    for q in F["mags"] + F["clamps"]:
        m = m - slab(cs_circle(q, L["mag"][0] / 2, 48), -1, L["mag"][1])
    for q in F["pins"]:
        m = m - slab(cs_circle(q, PIN_HOLE[0] / 2, 32), -1, PIN_HOLE[1])
    for q, b in zip(F.get("screws", []), F.get("bite", [])):
        m = m - slab(cs_circle(q, SCREW_PILOT_D / 2, 16), -1, b + 0.3)
    if L["hall"] and "skin_top" in L:
        hl, hw, hd = HALL_SEAT
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        L["hall_depth"] = []
        for q, a in zip(L["hall"], L["hall_ang"]):
            ring = np.vstack([q] + [q + HALL_POCKET_R * np.c_[np.cos(ang), np.sin(ang)]])
            top = float(np.min(L["skin_top"](ring)))               # PLA top over the pocket, thinnest
            ceil = top - HALL_COVER
            g = hall_geom(q, a)
            m = m - slab(g["seat"], -1, ceil)                      # seat, full depth: the keeper goes in under the sensor
            m = m - slab(g["slot"], -1, ceil)                      # leg slot on one side, narrower than the body
            L["hall_depth"].append(ceil)
            k = ceil - HALL_BODY[2] + KEEP_PRELOAD
            L.setdefault("keepers", []).append(k)
            if k < 0.6:
                L["warn"].append(f"Hall keeper at ({q[0]:.0f}, {q[1]:.0f}) only {k:.1f} mm tall")
    if L["label"] is not None:
        c, a, _, _, tsize = L["label"]
        m = m - slab(text_cs(t["pad"], tsize, c, a, mirror=True), -1, 0.4)
    return m


def print_pose_keep(m, ang):
    """Rotate by the tile's print angle (so skin and tile come out the same way round), centre on the bed."""
    m2 = m.rotate((0, 0, ang))
    lo, hi = np.array(m2.bounding_box()[:3]), np.array(m2.bounding_box()[3:])
    return m2.translate(tuple(-(lo + hi) / 2 * np.array([1, 1, 0]) - np.array([0, 0, lo[2]]))), hi - lo


def print_pose(m, with_angle=False):
    """Rotate about z so the footprint's long side runs along x, centre on the bed."""
    mt = to_trimesh(m)
    mrr = MultiPoint(mt.vertices[:, :2]).minimum_rotated_rectangle
    c = np.array(mrr.exterior.coords[:4])
    e = c[1] - c[0]
    if np.linalg.norm(c[2] - c[1]) > np.linalg.norm(e):
        e = c[2] - c[1]
    ang = -np.degrees(np.arctan2(e[1], e[0]))
    m2 = m.rotate((0, 0, ang))
    lo, hi = np.array(m2.bounding_box()[:3]), np.array(m2.bounding_box()[3:])
    m2 = m2.translate(tuple(-(lo + hi) / 2 * np.array([1, 1, 0]) - np.array([0, 0, lo[2]])))
    return (m2, hi - lo, ang) if with_angle else (m2, hi - lo)


# ---------------- renders ----------------
def render_layout(tiles, plans, path):
    fig, ax = plt.subplots(figsize=(11, 11))
    ringc = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
    for t in tiles:
        L = plans[t["pad"]]
        col = ringc[t["ring"]]
        cell = L["cell"]
        tr = ax.transData
        if "frame" in t:   # pad's own plane -> plan seen from above, (x, -z): the outer ring shows foreshortened
            from matplotlib.transforms import Affine2D
            O, e1, e2 = (np.asarray(t["frame"][k]) for k in ("origin", "e1", "e2"))
            tr = Affine2D(np.array([[e1[0], e2[0], O[0]], [-e1[2], -e2[2], -O[2]], [0, 0, 1]])) + ax.transData
        ax.fill(*cell.exterior.xy, fc=col, alpha=0.08, ec=col, lw=1.0, transform=tr)
        inner = cell.buffer(-RIM_W, join_style=2)
        if inner.geom_type == "Polygon":
            ax.plot(*inner.exterior.xy, color=col, lw=0.5, transform=tr)
        pz = L["pz"]
        n = SPOKES[t["ring"]]
        for i in range(n):
            a = np.radians(L["pose"]["angle"] + i * 360 / n)
            seg = Polygon([pz, pz + 400 * np.array([np.cos(a - 1e-3), np.sin(a - 1e-3)]),
                           pz + 400 * np.array([np.cos(a + 1e-3), np.sin(a + 1e-3)])]).intersection(inner)
            if not seg.is_empty:
                xs, ys = (seg.exterior.xy if seg.geom_type == "Polygon" else max(seg.geoms, key=lambda g: g.area).exterior.xy)
                ax.plot([pz[0], xs[np.argmax(np.hypot(np.array(xs) - pz[0], np.array(ys) - pz[1]))]],
                        [pz[1], ys[np.argmax(np.hypot(np.array(xs) - pz[0], np.array(ys) - pz[1]))]], color=col, lw=0.6, alpha=0.7, transform=tr)
        ax.add_patch(plt.Circle(pz, L["hub_r"], fc="white", ec=col, lw=0.8, transform=tr))
        ax.add_patch(plt.Circle(pz, L["disc_d"] / 2, fc="#ecc94b", ec="#975a16", lw=0.6, transform=tr))
        ax.fill(*L["cav_out"].exterior.xy, fc="#eee", ec="#222", lw=0.7, ls="--" if L["under"] else "-", alpha=0.9 if not L["under"] else 0.5, transform=tr)
        if L["label"] is not None:
            c, ang, lw, lh, _ = L["label"]
            r = stranslate(srotate(box(-lw / 2, -lh / 2, lw / 2, lh / 2), ang, origin=(0, 0)), *c)
            ax.fill(*r.exterior.xy, fc=col, alpha=0.35, ec="none", transform=tr)
        ax.text(pz[0], pz[1], t["pad"], ha="center", va="center", fontsize=6.5, fontweight="bold", transform=tr)
    ax.set_aspect("equal")
    ax.set_xlim(-270, 270)
    ax.set_ylim(-270, 270)
    ax.grid(alpha=0.2)
    ax.set_title("Printable tiles, seen from above (as if through the cardboard). Rim (outer band) = glue line; "
                 "grey = circuit cavity\n(solid: beside the piezo, dashed: under it); shaded tab = engraved label. "
                 f"Tiles {2 * (0.6 + GAP_EXTRA):.1f} mm apart.", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def section_polys(m, z):
    """Solid region of manifold m at height z, as a shapely geometry. The slice rings
    are nested and don't cross, so each ring toggles solid / empty (symmetric difference)."""
    from functools import reduce
    rings = [Polygon(r).buffer(0) for r in m.slice(z).to_polygons() if len(r) >= 3]
    return reduce(lambda a, b: a.symmetric_difference(b), rings, Polygon())


def render_sections(tiles, plans, pads, path):
    """Horizontal sections through sample tiles: what is solid at the skin face,
    at the cavity ceiling (part troughs) and near the underside (wire paths)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    tmap = {t["pad"]: t for t in tiles}
    fig, axs = plt.subplots(len(pads), 3, figsize=(15, 5.2 * len(pads)))
    for r, pad in enumerate(pads):
        t, L = tmap[pad], plans[pad]
        m = build_tile(t, L)
        H = L["H"]
        zs = [(H - 0.1, "skin face: rim, piezo seat, Hall and screw holes"),
              (CAV_DEPTH + 0.3, "cavity ceiling: part troughs, wells, GND groove"),
              (1.3, "underside: cavity, post, wire channel, exits")]
        c = (L["pz"] + np.array([L["pose"]["x"], L["pose"]["y"]])) / 2
        for k, (z, lab) in enumerate(zs):
            ax = axs[r, k]
            g = section_polys(m, z)
            for poly in (g.geoms if hasattr(g, "geoms") else [g]):
                verts, codes = [], []
                for ring in [poly.exterior] + list(poly.interiors):
                    xy = np.asarray(ring.coords)
                    verts += list(xy)
                    codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
                ax.add_patch(PathPatch(MPath(verts, codes), fc="#d9c7a3", ec="#5a4a2a", lw=0.6))
            ax.add_patch(plt.Circle(L["pz"], L["disc_d"] / 2, fc="none", ec="#b7791f", ls="--", lw=1))
            tp = L["to_pan"]
            if k == 1 and not L["junction"]:
                for (u, v, txt) in [((X_IN + X_A) / 2, SIG_V + 2.6, "R1 1k"), ((X_A + X_B) / 2, SIG_V + 2.6, "D1"),
                                    (X_A - 2.6, 0, "Z1"), (X_B + 0.8, 0, "R2"), (CAP[0], CAP[1], "C1"),
                                    (0, GND_V - 2.2, "GND bus")]:
                    q = tp(u, v)
                    ax.text(q[0], q[1], txt, fontsize=6.5, ha="center", va="center", color="#2b4c7e")
            if k == 2:
                q = tp(-L["cav"][0] / 2 - 3, 0)
                ax.text(*q, "IN", fontsize=8, color="#c53030", ha="center", fontweight="bold")
                q = tp(L["cav"][0] / 2 + 4, 0)
                ax.text(*q, "OUT", fontsize=8, color="#c53030", ha="center", fontweight="bold")
            (bx0, by0, _), (bx1, by1, _) = np.asarray(m.bounding_box()).reshape(2, 3)
            half = max(bx1 - bx0, by1 - by0) / 2 + 3
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy - half, cy + half)
            ax.set_aspect("equal")
            ax.set_title(f"{pad} ({'cavity under' if L['under'] else 'cavity beside'}), z = {z:.1f} mm: {lab}", fontsize=8.5)
            ax.grid(alpha=0.2)
    fig.suptitle("Tile sections, seen from above (tan = solid, white = hole or window; dashed = piezo disc)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    global OUT
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    tiles3d = os.path.join(HERE, "tiles3d.json")
    mode3d = os.path.exists(tiles3d) and "--plan" not in sys.argv
    sizes = disc_sizes()
    if mode3d:
        # true-surface outlines in each pad's own plane (surface_cells.py, P2): already seen
        # from above; tiles in print/tiles3d/, skins for every pad in print/skins/
        from surface_cells import Surface
        tiles = json.load(open(tiles3d))
        OUT = os.path.join(HERE, "print", "tiles3d")
        skin_dir = os.path.join(HERE, "print", "skins")
        surf = Surface(SURFACE)
    else:
        tiles = [seen_from_above(t) for t in json.load(open(os.path.join(HERE, "tiles.json")))]
        skin_dir = os.path.join(OUT, "skins")
        surf = None
        if os.path.exists(SURFACE):
            d = np.load(SURFACE)
            surf = (d["x"], d["z"], d["y"])
    os.makedirs(os.path.join(OUT, "lids"), exist_ok=True)
    os.makedirs(skin_dir, exist_ok=True)
    print(f"tiles from {'tiles3d.json (true surface, P2)' if mode3d else 'tiles.json (plan)'} -> {os.path.relpath(OUT, HERE)}")
    parts = {}          # pad -> (tile, skin) in the pad's own frame, for the assembly
    fix_rows = []
    global SURF
    if mode3d:
        SURF = surf
    if mode3d and os.path.exists(HALL_FILE) and "--no-hall" not in sys.argv:
        tiles, hall = apply_hall(tiles, HALL_FILE, sizes)
        print(f"Hall sensors from {os.path.basename(HALL_FILE)}: {sum(len(h['hall']) for h in hall.values())}, "
              "skins screwed down (no magnets)")
    plans = {t["pad"]: plan_tile(t, sizes) for t in tiles}
    print(f"discs: large {sizes['large'][0]} mm, small {sizes['small'][0]} mm (from piezo_mount.scad)")
    print(f"{'pad':4s} {'disc':4s} {'cavity':6s} {'H':>4s} {'print L x W':>13s} {'cm3':>5s} {'g PLA':>6s}  notes")
    tot_v = 0
    for t in tiles:
        if only and t["pad"] not in only:
            continue
        L = plans[t["pad"]]
        tile_local = build_tile(t, L)
        m = tile_local.rotate((180, 0, 0))              # skin face down on the bed, cavity up
        m, dims, m_angle = print_pose(m, with_angle=True)
        vol = m.volume() / 1000
        tot_v += vol
        to_trimesh(m).export(os.path.join(OUT, f"tile_{t['pad']}.3mf"))
        notes = list(L["warn"])
        if max(dims[:2]) > BED:
            notes.append("TOO BIG FOR THE BED")
        print(f"{t['pad']:4s} {L['disc_d']:4.0f} {'under' if L['under'] else 'beside':6s} {L['H']:4.1f} {dims[0]:6.0f} x {dims[1]:4.0f} {vol:5.1f} {vol * PLA_DENSITY:6.1f}  {'; '.join(notes)}")
        to_trimesh(build_lid(t["pad"], L)).export(os.path.join(OUT, "lids", f"lid_{t['pad']}.3mf"))
        F = L["fix"]
        if L["hall"]:
            fix_rows.append(f"{t['pad']:4s} Hall {len(L['hall'])}  skin screws {len(F['screws'])}  pins {len(F['pins'])}  lid screws {len(F['lid'])}")
        else:
            fix_rows.append(f"{t['pad']:4s} rim magnets {len(F['mags']):2d}  clamp {len(F['clamps'])}  pins {len(F['pins'])}  lid screws {len(F['lid'])}")
        if surf is not None and (mode3d or t["ring"] == "inner"):
            sk_local, tilt, relief = build_skin(t, L, surf)
            sk, sdims = print_pose_keep(sk_local, m_angle)
            to_trimesh(sk).export(os.path.join(skin_dir, f"skin_{t['pad']}.3mf"))
            if L.get("keepers"):
                # TPU keepers, each at its sensor's place as seen from above (base = tile top on the bed)
                kdir = os.path.join(HERE, "print", "hall_keepers")
                os.makedirs(kdir, exist_ok=True)
                ks = Manifold.batch_boolean([slab(hall_geom(q, a)["keep"], 0, max(k, 0.6))
                                             for q, a, k in zip(L["hall"], L["hall_ang"], L["keepers"])], OpType.Add)
                ks = ks.rotate((0, 0, m_angle))
                lo = ks.bounding_box()
                to_trimesh(ks.translate((-(lo[0] + lo[3]) / 2, -(lo[1] + lo[4]) / 2, 0))).export(
                    os.path.join(kdir, f"keepers_{t['pad']}.3mf"))
                fix_rows[-1] += "  keepers " + " ".join(f"{k:.1f}" for k in L["keepers"])
            fix_rows[-1] += (f"  skin: tilt {tilt:4.1f} deg, {SKIN_MIN:.1f}-{SKIN_MIN + relief:4.1f} mm thick, "
                             f"{sdims[0]:3.0f} x {sdims[1]:3.0f} mm, {sk.volume() / 1000:5.1f} cm3"
                             + (f", piezo pocket {L['piezo_pocket'][0]:4.1f} deep under {L['piezo_pocket'][1]:.1f} mm"
                                if "piezo_pocket" in L else "")
                             + (skin_cover_note(L) if "skin_foot" in L else "")
                             + ("  TOO BIG FOR THE BED" if max(sdims[:2]) > BED else ""))
            if mode3d:
                sheet, draped = build_overlay(t, L)
                odir = os.path.join(HERE, "print", "tpu_top")
                os.makedirs(odir, exist_ok=True)
                to_trimesh(sheet).export(os.path.join(odir, f"top_{t['pad']}.3mf"))
                fix_rows[-1] += f"; TPU top {sheet.volume() / 1000:4.1f} cm3"
                parts[t["pad"]] = (tile_local, sk_local, L["H"], draped)
            else:
                parts[t["pad"]] = (tile_local, sk_local, L["H"])
    print(f"total {tot_v:.0f} cm3 = {tot_v * PLA_DENSITY:.0f} g solid PLA (foaming PLA: roughly half)")
    print("\n".join(fix_rows))
    if not only:
        render_layout(tiles, plans, os.path.join(HERE, "renders", "tiles_layout.png"))
        render_sections(tiles, plans, ["C0", "I0"], os.path.join(HERE, "renders", "tile_sections.png"))
    if mode3d and parts:
        extra = build_carrier(tiles, plans, only) if "--no-carrier" not in sys.argv else {}
        from assemble import assemble
        assemble(tiles, parts, only, extra)


def build_carrier(tiles, plans, only):
    """Option B: TPU sheet and carrier piece per pad (carrier.py), print files and checks."""
    import carrier as CR
    import pickle
    cache = os.path.join(HERE, "print", "carrier_cache.pkl")
    if "--reuse-carrier" in sys.argv and os.path.exists(cache):
        # the slow part (bowl + TPU booleans) from the last full run, as meshes
        # plain data only (Manifold meshes, CrossSections and functions don't pickle)
        from manifold3d import Mesh
        d = pickle.load(open(cache, "rb"))
        back = lambda vt: Manifold(Mesh(vert_properties=np.asarray(vt[0], np.float32), tri_verts=np.asarray(vt[1], np.uint32)))
        tpu = {p: back(v) for p, v in d["tpu"].items()}
        car = {p: back(v) for p, v in d["car"].items()}
        holes = {p: CrossSection(v) for p, v in d["holes"].items()}
        cells, seat = d["cells"], d["seat"]
        Dfn0, surf0 = CR.bottom_depth(tiles, plans, seat)
        bottom = lambda x, z: CR.underside(surf0, Dfn0)(np.atleast_1d(x), np.atleast_1d(z))[0]
        seatinfo = (seat, bottom, Dfn0)
        print("carrier: reused the last run's bowl and TPU (--reuse-carrier)")
    else:
        tpu, car, holes, cells, seatinfo = CR.build(tiles, plans)
        try:
            arr = lambda m: (lambda g: (np.asarray(g.vert_properties)[:, :3].copy(), np.asarray(g.tri_verts).copy()))(m.to_mesh())
            pickle.dump(dict(tpu={p: arr(m) for p, m in tpu.items()}, car={p: arr(m) for p, m in car.items()},
                             holes={p: h.to_polygons() for p, h in holes.items()}, cells=cells, seat=seatinfo[0]),
                        open(cache, "wb"))
        except Exception as e:                 # a cache that can't be written must not stop the build
            print(f"carrier: cache not saved ({e})")
    seat = seatinfo[0]
    # 16 Dec: belt and braces. The fill has every pad's footprint cut out, but on C3 the cut
    # missed an 8 x 5 mm patch and the TPU sheet's 1 mm overlap stayed inside the tile. Cut each
    # pad's footprint (tile up) out of its own tray again, keeping the piezo post.
    for p in tpu:
        L, t = plans[p], next(t_ for t_ in tiles if t_["pad"] == p)
        kp = CR.local_slab(cs_poly(L["cell"].buffer(CR.KEEP_CLEAR, join_style=2)), -L["H"] - 0.02, 60.0, t)   # 0.02 below: no coincident faces
        if not L["under"]:
            r, h0, h1 = CR.post_dims(L, seat[p])
            kp = kp - CR.local_slab(CrossSection.circle(r + 0.01, 48).translate(tuple(L["pz"])), h0 - 1.0, h1 + 1.0, t)
        v0 = tpu[p].volume()
        tpu[p] = tpu[p] - kp
        if v0 - tpu[p].volume() > 1.0:
            print(f"  TPU {p}: {v0 - tpu[p].volume():.0f} mm3 inside its own pad cut away")
    # cable guide loops on the bowl pieces' underside (cable_guides.py)
    import cable_guides as CG
    Dfn, surf_ = CR.bottom_depth(tiles, plans, seat)
    under_ = CR.underside(surf_, Dfn)
    car = CG.add(car, tiles, plans, under_)
    # how the bowl pieces join (owner's choice, 5 Dec, option A): pins + splice plates + epoxy
    import bowl_joints as BJ
    import wall as WL
    R_ = CG.routes(tiles, plans, under_)
    avoid = [r["drop"][[0, 2]] for r in R_.values()] + [st[0] for st in CG.loop_sites(R_)]
    if os.path.exists(os.path.join(HERE, "wall_screws.json")):
        avoid += [np.array(sc["xyz"])[[0, 2]] for sc in json.load(open(os.path.join(HERE, "wall_screws.json")))]
    for th in WL.HOOK_THETA:
        avoid.append(241.0 * np.array([np.cos(np.radians(th)), np.sin(np.radians(th))]))
    car, plates, pins = BJ.build(car, CR.plan_cells(), under_, avoid)
    jdir = os.path.join(HERE, "print", "bowl_joints")
    nb = BJ.export(plates, jdir)
    to_trimesh(Manifold.batch_boolean([m for _, m in plates], OpType.Add)).export(os.path.join(jdir, "plates_world.glb"))
    to_trimesh(Manifold.batch_boolean(pins, OpType.Add)).export(os.path.join(jdir, "pins_world.glb"))
    print(f"  splice plates: {nb} bed(s) in print/bowl_joints/")
    for sub in ("tpu", "carrier"):
        os.makedirs(os.path.join(HERE, "print", sub), exist_ok=True)
    tmap = {t["pad"]: t for t in tiles}
    print(f"\ncarrier (option B): shell {CR.CARRIER_MIN:.0f} mm at its thinnest down to a common underside, {CR.TPU_T:.0f} mm TPU, one piece per pad, prints seat down")
    tot = 0
    for p in tmap:
        if only and p not in only:
            continue
        t = tmap[p]
        loc = CR.to_local_fn(t)
        # seat down: (a, b, h) -> (a, -b, seat - h), a 180 deg turn about a
        pc = car[p].warp_batch(lambda V: (lambda L: np.c_[L[:, 0], -L[:, 1], seat[p] - L[:, 2]])(loc(V)))
        pc, dims = print_pose(pc)
        tp = tpu[p].warp_batch(lambda V: (lambda L: np.c_[L[:, 0], L[:, 1], L[:, 2] - seat[p]])(loc(V)))
        tp, _ = print_pose(tp)
        to_trimesh(pc).export(os.path.join(HERE, "print", "carrier", f"carrier_{p}.3mf"))
        to_trimesh(tp).export(os.path.join(HERE, "print", "tpu", f"tpu_{p}.3mf"))
        if plans[p]["under"]:      # loose TPU puck for the tile's piezo pocket
            r, h0, h1 = CR.post_dims(plans[p], seat[p])
            to_trimesh(Manifold.cylinder(h1 - h0, r, r, 48)).export(os.path.join(HERE, "print", "tpu", f"puck_{p}.3mf"))
        ov = CR.overhangs(car[p], t, seat[p])
        tot += pc.volume() / 1000
        notes = []
        if max(dims[:2]) > BED:
            notes.append("TOO BIG FOR THE BED")
        if ov > 20:
            notes.append(f"overhang {ov:.0f} mm2")
        below, tov = CR.tray_print(tpu[p], t, seat[p])
        if below > 0.2:
            notes.append(f"TPU fin {below:.1f} mm below its sheet")
        if tov > 20:
            notes.append(f"TPU overhang {tov:.0f} mm2")
        print(f"  {p:4s} carrier {dims[0]:4.0f} x {dims[1]:4.0f} x {dims[2]:3.0f} mm  {pc.volume() / 1000:5.1f} cm3  "
              f"TPU {tp.volume() / 1000:4.1f} cm3  {'; '.join(notes)}")
    print(f"  carrier total {tot:.0f} cm3 (solid; about {tot * PLA_DENSITY * 0.45:.0f} g PLA at 4 walls + 15% infill)")
    rows = CR.joint_report(tiles, cells, seatinfo)
    weak = [r for r in rows if r[3] < 4.0]
    med = np.median([r[4] for r in rows])
    print(f"  {len(rows)} glued joints between carrier pieces; glue face height median {med:.1f} mm")
    for p, q, ln, mn, md in sorted(weak, key=lambda r: r[3])[:10]:
        print(f"    thin joint {p}-{q}: {ln:.0f} mm long, face {mn:.1f} mm at its thinnest (median {md:.1f})")
    return {p: {"tpu": tpu[p], "carrier": car[p]} for p in tmap if not only or p in only}


if __name__ == "__main__":
    main()
