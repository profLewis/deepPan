#!/usr/bin/env python3
"""Printable tessellated tiles for the stage 2 cardboard pan: one per pad, hot-glued under it.

Each tile is the pad's groove cell from tiles.json (tessellate.py), built as a light frame:

  * RIM     2.4 mm wide, full height, along the groove line round the pad: the glue line.
            Neighbouring tiles are 2 mm apart and never touch (less crosstalk).
  * HUB     holds the bare piezo disc: a 0.2 mm seat for the brass rim at the cardboard face,
            a free hole under the ceramic, a notch for the black wire's joint. Gluing the tile
            down pinches the rim against the cardboard.
  * SPOKES  hub to rim, stopping 1 mm short of the cardboard so the pad flexes freely.
  * CAVITY  36 x 13 x 4.4 mm, opening downward, with the piezo_module.scad circuit layout in
            its ceiling (part troughs, solder wells, signal and GND-bus grooves). Beside the
            piezo on 22 tiles (wire channel from the ceramic hole to the IN end, strain-relief
            post); under it on C5, C10, I0-I4 (wire hole through the floor). SIG and GND exits
            in the OUT end wall. Closed by a per-pad lid with the pad name.

Coordinates: z = 0 is the underside (the print bed), z = H the cardboard face. Every part
prints flat, underside down, without supports (bridges only).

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
from manifold3d import CrossSection, FillRule, JoinType, Manifold
import trimesh
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.affinity import rotate as srotate, translate as stranslate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "print", "tiles")

# ---------------- design parameters (mm) ----------------
GAP_EXTRA = 0.4     # extra shrink per side on top of tessellate.py's 0.6: 2.0 mm between tiles
RIM_W = 2.4         # glue land
SPOKE_W = 2.0
HUB_W = 2.4         # hub wall round the piezo seat
RECESS = 1.0        # spokes / cavity box stop this far below the cardboard
SEAT_CLEAR = 0.6    # seat diameter = disc + this
SEAT_DEPTH = 0.2    # less than the brass (~0.25-0.3), so gluing the tile down pinches the rim
CERAMIC_CLEAR = 2.0 # hole under the ceramic = ceramic + this (the ceramic must flex freely)
MAX_OFFSET = 4.0    # a disc may sit up to this far off the pad centre to fit the bigger size
SEAT_MARGIN = 1.0   # minimum material between the piezo seat and the rim's inner edge
JOINT = (6.0, 1.6)  # notch for the black wire's solder joint on the brass rim: width, depth
CAV = (36.0, 13.0)  # cavity interior, same as piezo_module.scad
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

H_BESIDE = RECESS + CEIL + CAV_DEPTH                     # 7.0
H_UNDER = POCKET + CEIL + CAV_DEPTH                      # 8.0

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
IN_HOLE_U = -16.3                                       # under-tiles: wire hole at the IN end (3.5 mm)
TOP_GROOVE = (3.2, 2.0)                                 # under-tiles: pocket-to-hole groove in the top face: width, depth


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
    return cs.extrude(z1 - z0).translate((0, 0, z0))


def text_cs(s, size, c, ang=0.0, mirror=True):
    """Text outline as a CrossSection, centred on c. mirror=True so it reads from below."""
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [p for p in tp.to_polygons() if len(p) >= 3]
    allp = np.vstack(polys)
    mid = (allp.min(0) + allp.max(0)) / 2
    polys = [(p - mid) * ([-1, 1] if mirror else [1, 1]) for p in polys]
    return CrossSection([p.tolist() for p in polys], FillRule.EvenOdd).rotate(ang).translate(tuple(c))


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
    for name in ("large", "small"):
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
    if under and np.dot(-c0, eu) < 0:               # under: OUT end (+u) towards the pan centre (mux hub)
        eu = -eu
    ev = np.array([-eu[1], eu[0]])
    ang = np.degrees(np.arctan2(eu[1], eu[0]))
    to_pan = lambda u, v: c0 + u * eu + v * ev
    cav_in = sh_rect(c0, CAV[0], CAV[1], ang)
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
        wire_path = [pz, to_pan(-CAV[0] / 2 - CAV_WALL - WIRE[0], 0), to_pan(-CAV[0] / 2 + 1.0, 0)]
    else:
        # wires leave the ceramic pocket along a groove in the top face (covered by the
        # cardboard) and drop through a hole at the IN end, beside the strain-relief post
        slot = to_pan(IN_HOLE_U, 0)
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
    return dict(size=size, disc_d=disc_d, ceramic_d=ceramic_d, cell=cell, pz=pz, seat_r=seat_r, hole_r=hole_r,
                hub_r=hub_r, under=under, cav_in=cav_in, cav_out=cav_out, pose=p, ang=ang, to_pan=to_pan,
                wire_path=wire_path, slot=slot, jdir=jdir, label=label, warn=warn,
                H=H_UNDER if under else H_BESIDE)


def circuit_cuts(L):
    """Part troughs, cap seat and solder wells, sunk up into the cavity ceiling."""
    tp, ang = L["to_pan"], L["ang"]
    cuts = None
    for (u, v, l, w, sink) in TROUGHS:
        s = slab(cs_rect(tp(u, v), l, w, ang), CAV_DEPTH - 1, CAV_DEPTH + sink)
        cuts = s if cuts is None else cuts + s
    cuts = cuts + slab(cs_circle(tp(CAP[0], CAP[1]), CAP[2] / 2, 48), CAV_DEPTH - 1, CAV_DEPTH + CAP[3])
    for u, v in WELLS:
        cuts = cuts + slab(cs_rect(tp(u, v), 3, 3, ang), CAV_DEPTH - 1, CAV_DEPTH + 0.8)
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
    # rim + spokes + cavity box as one section, closed by +/-0.02 mm so point contacts fuse
    lower = (rim + ((spokes + hub + cav_out) ^ cell)).offset(0.02, JoinType.Miter).offset(-0.02, JoinType.Miter) ^ cell
    solid = slab(lower, 0, top) + slab(rim + (hub ^ cell), top, H)   # rim and hub reach the cardboard
    if L["label"] is not None:
        c, a, lw, lh, _ = L["label"]
        solid = solid + slab(cs_rect(c, lw, lh, a), 0, LABEL_TAB[2])
    # piezo: seat for the brass rim at the cardboard face, free hole under the ceramic,
    # notch for the black wire's joint on the rim
    solid = solid - slab(cs_circle(pz, L["seat_r"]), H - SEAT_DEPTH, H + 1)
    jd = L["jdir"]
    solid = solid - slab(cs_seg(pz, pz + jd * (L["seat_r"] + 0.8), JOINT[0]), H - JOINT[1], H + 1)
    # cavity, opening downward
    solid = solid - slab(cav_in, -1, CAV_DEPTH) - circuit_cuts(L)
    if L["under"]:
        solid = solid - slab(cs_circle(pz, L["hole_r"]), H - POCKET, H + 1)          # ceramic + joints pocket
        solid = solid - slab(cs_circle(L["slot"], 1.75, 24), -1, H + 1)               # wires down into the cavity
        solid = solid - slab(cs_seg(pz, L["slot"], TOP_GROOVE[0]), H - TOP_GROOVE[1], H + 1)   # covered groove to it
    else:
        solid = solid - slab(cs_circle(pz, L["hole_r"]), -1, H + 1)                  # ceramic hole, wires drop out
        wp = L["wire_path"]
        solid = solid - slab(cs_seg(wp[0], wp[1], WIRE[0]) + cs_seg(wp[1], wp[2], WIRE[0]), -1, WIRE[1])
    u, v, d = POST
    solid = solid + slab(cs_circle(tp(u, v), d / 2, 24), 0, CAV_DEPTH + 0.01)        # strain-relief post
    # output end: SIG notch on the signal row, GND / GND-OUT notch on the bus row
    for v, w in ((SIG_V, WIRE[0]), (GND_V, WIRE[0] + 1.0)):
        solid = solid - slab(cs_rect(tp(CAV[0] / 2 + CAV_WALL / 2, v), CAV_WALL + 2, w, ang), -1, WIRE[1])
    if L["label"] is not None:
        c, a, _, _, tsize = L["label"]
        solid = solid - slab(text_cs(t["pad"], tsize, c, a), -1, LABEL_DEPTH)
    return solid


def build_lid(pad=None):
    """Cavity lid: a plate over the cavity mouth with a lip along the long sides (the
    ends stay open for the wires), pad name engraved outside. Push in; hot glue if loose."""
    w, h = CAV
    plate = slab(CrossSection.square((w + 2 * CAV_WALL, h + 2 * CAV_WALL), True), 0, 1.0)
    lip = CrossSection()
    for s in (-1, 1):
        lip = lip + cs_rect((0, s * (h / 2 - 0.2 - 0.5)), w - 10, 1.0, 0)
    m = plate + slab(lip, 1.0, 2.6)
    if pad:
        m = m - slab(text_cs(pad, 6, (0, 0), mirror=True), -1, 0.5)
    return m


def print_pose(m):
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
    return m2, hi - lo


# ---------------- renders ----------------
def render_layout(tiles, plans, path):
    fig, ax = plt.subplots(figsize=(11, 11))
    ringc = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
    for t in tiles:
        L = plans[t["pad"]]
        col = ringc[t["ring"]]
        cell = L["cell"]
        ax.fill(*cell.exterior.xy, fc=col, alpha=0.08, ec=col, lw=1.0)
        inner = cell.buffer(-RIM_W, join_style=2)
        if inner.geom_type == "Polygon":
            ax.plot(*inner.exterior.xy, color=col, lw=0.5)
        pz = L["pz"]
        n = SPOKES[t["ring"]]
        for i in range(n):
            a = np.radians(L["pose"]["angle"] + i * 360 / n)
            seg = Polygon([pz, pz + 400 * np.array([np.cos(a - 1e-3), np.sin(a - 1e-3)]),
                           pz + 400 * np.array([np.cos(a + 1e-3), np.sin(a + 1e-3)])]).intersection(inner)
            if not seg.is_empty:
                xs, ys = (seg.exterior.xy if seg.geom_type == "Polygon" else max(seg.geoms, key=lambda g: g.area).exterior.xy)
                ax.plot([pz[0], xs[np.argmax(np.hypot(np.array(xs) - pz[0], np.array(ys) - pz[1]))]],
                        [pz[1], ys[np.argmax(np.hypot(np.array(xs) - pz[0], np.array(ys) - pz[1]))]], color=col, lw=0.6, alpha=0.7)
        ax.add_patch(plt.Circle(pz, L["hub_r"], fc="white", ec=col, lw=0.8))
        ax.add_patch(plt.Circle(pz, L["disc_d"] / 2, fc="#ecc94b", ec="#975a16", lw=0.6))
        ax.fill(*L["cav_out"].exterior.xy, fc="#eee", ec="#222", lw=0.7, ls="--" if L["under"] else "-", alpha=0.9 if not L["under"] else 0.5)
        if L["label"] is not None:
            c, ang, lw, lh, _ = L["label"]
            r = stranslate(srotate(box(-lw / 2, -lh / 2, lw / 2, lh / 2), ang, origin=(0, 0)), *c)
            ax.fill(*r.exterior.xy, fc=col, alpha=0.35, ec="none")
        ax.text(pz[0], pz[1], t["pad"], ha="center", va="center", fontsize=6.5, fontweight="bold")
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
    """Horizontal sections through sample tiles: what is solid at the cardboard face,
    at the cavity ceiling (part troughs) and near the underside (wire paths)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    tmap = {t["pad"]: t for t in tiles}
    fig, axs = plt.subplots(len(pads), 3, figsize=(15, 5.2 * len(pads)))
    for r, pad in enumerate(pads):
        t, L = tmap[pad], plans[pad]
        m = build_tile(t, L)
        H = L["H"]
        zs = [(H - 0.1, "cardboard face: rim, hub, piezo seat, joint notch"),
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
            if k == 1:
                for (u, v, txt) in [((X_IN + X_A) / 2, SIG_V + 2.6, "R1 1k"), ((X_A + X_B) / 2, SIG_V + 2.6, "D1"),
                                    (X_A - 2.6, 0, "Z1"), (X_B + 0.8, 0, "R2"), (CAP[0], CAP[1], "C1"),
                                    (0, GND_V - 2.2, "GND bus")]:
                    q = tp(u, v)
                    ax.text(q[0], q[1], txt, fontsize=6.5, ha="center", va="center", color="#2b4c7e")
            if k == 2:
                q = tp(-CAV[0] / 2 - 3, 0)
                ax.text(*q, "IN", fontsize=8, color="#c53030", ha="center", fontweight="bold")
                q = tp(CAV[0] / 2 + 4, 0)
                ax.text(*q, "OUT", fontsize=8, color="#c53030", ha="center", fontweight="bold")
            ax.set_xlim(c[0] - 32, c[0] + 32)
            ax.set_ylim(c[1] - 32, c[1] + 32)
            ax.set_aspect("equal")
            ax.set_title(f"{pad} ({'cavity under' if L['under'] else 'cavity beside'}), z = {z:.1f} mm: {lab}", fontsize=8.5)
            ax.grid(alpha=0.2)
    fig.suptitle("Tile sections, seen from above through the cardboard (tan = solid; dashed = piezo disc)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    tiles = json.load(open(os.path.join(HERE, "tiles.json")))
    sizes = disc_sizes()
    os.makedirs(os.path.join(OUT, "lids"), exist_ok=True)
    plans = {t["pad"]: plan_tile(t, sizes) for t in tiles}
    print(f"discs: large {sizes['large'][0]} mm, small {sizes['small'][0]} mm (from piezo_mount.scad)")
    print(f"{'pad':4s} {'disc':4s} {'cavity':6s} {'H':>4s} {'print L x W':>13s} {'cm3':>5s} {'g PLA':>6s}  notes")
    tot_v = 0
    for t in tiles:
        if only and t["pad"] not in only:
            continue
        L = plans[t["pad"]]
        m = build_tile(t, L)
        m, dims = print_pose(m)
        vol = m.volume() / 1000
        tot_v += vol
        to_trimesh(m).export(os.path.join(OUT, f"tile_{t['pad']}.3mf"))
        notes = list(L["warn"])
        if max(dims[:2]) > BED:
            notes.append("TOO BIG FOR THE BED")
        print(f"{t['pad']:4s} {L['disc_d']:4.0f} {'under' if L['under'] else 'beside':6s} {L['H']:4.1f} {dims[0]:6.0f} x {dims[1]:4.0f} {vol:5.1f} {vol * PLA_DENSITY:6.1f}  {'; '.join(notes)}")
        to_trimesh(build_lid(t["pad"])).export(os.path.join(OUT, "lids", f"lid_{t['pad']}.3mf"))
    print(f"total {tot_v:.0f} cm3 = {tot_v * PLA_DENSITY:.0f} g solid PLA (foaming PLA: roughly half)")
    if not only:
        render_layout(tiles, plans, os.path.join(HERE, "renders", "tiles_layout.png"))
        render_sections(tiles, plans, ["C0", "I0"], os.path.join(HERE, "renders", "tile_sections.png"))


if __name__ == "__main__":
    main()
