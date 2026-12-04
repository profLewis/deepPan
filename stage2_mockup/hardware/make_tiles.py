#!/usr/bin/env python3
"""Printable tessellated tiles for the stage 2 cardboard pan: one per pad, hot-glued under it.

Each tile is the pad's groove cell from tiles.json (tessellate.py), built as a light frame:

  * RIM     2.4 mm wide, full height. The only part that touches the cardboard, along the
            groove line round the pad: run hot glue along it. Neighbouring tiles are 2 mm
            apart and never touch, so a hit isn't carried into the next pad's tile.
  * HUB     a ring round a clearance hole for the bare piezo disc. The disc is glued brass
            side up straight onto the cardboard; the tile doesn't touch it.
  * SPOKES  hub to rim, for stiffness.
  * CAVITY  36 x 13 mm pocket for the conditioning circuit, opening downward, closed by the
            shared clip-in lid (tile_lid.3mf). On 22 tiles it sits beside the piezo; on 7
            (C5, C10, I0-I4) it sits under it, below a 1 mm floor with a wire hole.
  * LABEL   a small tab with the pad name engraved in the underside, reading correctly
            when you look up at the pan from below.

Hub, spokes and cavity stop RECESS (1 mm) short of the cardboard, so each pad's cardboard
flexes freely inside its rim, like a note inside its grooves.

Coordinates: z = 0 is the underside (the print bed), z = H the cardboard face. Every part
prints flat, underside down, without supports (bridges only: cavity ceiling, label tab).

Piezo disc sizes come from piezo_mount.scad (the two lines at its top): measure your discs
with piezo_gauge.stl, edit those lines, then re-run this script.

Usage:  python make_tiles.py            # all 29 tiles + lid + renders
        python make_tiles.py O0 C5      # just these
Writes print/tiles/tile_<pad>.3mf, print/tiles/tile_lid.3mf (3MF keeps the
mesh topology exactly, so the files are watertight; Bambu Studio opens them directly), renders/tiles_layout.png,
renders/tile_<pad>_3d.png for two sample tiles, and prints a table (size, mass).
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
HUB_W = 2.4
RECESS = 1.0        # hub / spokes / cavity stop this far below the cardboard
DISC_CLEAR = 2.0    # piezo hole = disc diameter + this
CAV = (36.0, 13.0)  # cavity interior (same as tessellate.py "linear")
CAV_WALL = 1.6
CAV_DEPTH = 4.4     # room for the parts (tallest ~2.7 mm) plus wires
CEIL = 1.0          # cavity ceiling (beside) / floor between piezo pocket and cavity (under)
POCKET = 2.0        # under-tiles: depth of the piezo pocket above the cavity floor
NOTCH = (3.2, 2.6)  # wire notch in each cavity end wall: width, height from the underside
SPOKES = {"outer": 8, "central": 6, "inner": 4}
LABEL_TAB = (16.0, 8.0, 1.2)   # w, h, thickness of the label tab (on the bed)
LABEL_DEPTH = 0.6
BED = 250.0         # P1S bed 256 mm, less a margin
PLA_DENSITY = 1.24  # g/cm3 (solid PLA); foaming PLA prints at roughly half that

H_BESIDE = RECESS + CEIL + CAV_DEPTH                     # 6.4
H_UNDER = POCKET + CEIL + CAV_DEPTH                      # 7.4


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
    size = "small" if t["ring"] == "inner" else "large"
    disc_d = sizes[size][0]
    cell = Polygon(t["polygon"]).buffer(-GAP_EXTRA, join_style=2)
    if cell.geom_type != "Polygon":
        cell = max(cell.geoms, key=lambda g: g.area)
    pz = np.array(t["piezo"])
    hole_r = (disc_d + DISC_CLEAR) / 2
    hub_r = hole_r + HUB_W
    p = t["pose"]
    under = p["layer"] == "under"
    cav_in = stranslate(srotate(box(-CAV[0] / 2, -CAV[1] / 2, CAV[0] / 2, CAV[1] / 2), p["angle"], origin=(0, 0)), p["x"], p["y"])
    cav_out = cav_in.buffer(CAV_WALL, join_style=2)
    warn = []
    inner = cell.buffer(-RIM_W)
    # hub and cavity walls are clipped to the outline (they merge into the rim); only
    # the openings matter: they must leave at least 1 mm of rim
    if Point(pz).buffer(hole_r).distance(cell.exterior) < 1.0 or not cell.contains(Point(pz).buffer(hole_r)):
        warn.append("piezo hole cuts into the rim")
    if cav_in.distance(cell.exterior) < 1.0 or not cell.contains(cav_in):
        warn.append("cavity cuts into the rim")
    if not under and cav_in.distance(Point(pz)) < hole_r + 0.6:
        warn.append(f"cavity only {cav_in.distance(Point(pz)) - hole_r:.1f} mm from the piezo hole")
    # label tab: first angle (from the side away from the cavity) where it fits clear of things
    away = np.degrees(np.arctan2(pz[1] - p["y"], pz[0] - p["x"]))
    # Tab against the hub, away from the cavity; then a smaller tab anywhere it fits;
    # failing that the name is engraved in the cavity ceiling instead (seen with the lid off).
    label = None
    for (lw, lh, tsize) in (LABEL_TAB[:2] + (4.6,), (11.0, 6.0, 3.4)):
        for da in [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]:
            a = np.radians(away + da)
            for dr in (0, 2, 4, 6, 8, 10):
                c = pz + (hub_r + lh / 2 - 0.5 + dr) * np.array([np.cos(a), np.sin(a)])
                rect = stranslate(srotate(box(-lw / 2, -lh / 2, lw / 2, lh / 2), np.degrees(a) - 90, origin=(0, 0)), *c)
                if inner.contains(rect) and rect.distance(cav_out) > 0.8:
                    label = (c, np.degrees(a) - 90, lw, lh, tsize)
                    break
            if label:
                break
        if label:
            break
    if label is None:
        warn.append("label engraved inside the cavity")
    return dict(size=size, disc_d=disc_d, cell=cell, pz=pz, hole_r=hole_r, hub_r=hub_r, under=under,
                cav_in=cav_in, cav_out=cav_out, pose=p, label=label, warn=warn,
                H=H_UNDER if under else H_BESIDE)


def build_tile(t, L):
    H = L["H"]
    pz, p = L["pz"], L["pose"]
    cell = cs_poly(L["cell"])
    top = H - RECESS                                              # top of hub / spokes / cavity box
    rim = cell - cell.offset(-RIM_W, JoinType.Miter)
    n = SPOKES[t["ring"]]
    a0 = p["angle"]                                                # line the spokes up with the cavity
    spokes = CrossSection()
    for i in range(n):
        ang = a0 + i * 360.0 / n
        c = pz + 200 * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        spokes = spokes + cs_rect(c, 400, SPOKE_W, ang)
    spokes = spokes ^ cell
    hub = cs_circle(pz, L["hub_r"])
    cav_out = cs_poly(L["cav_out"])
    cav_in = cs_poly(L["cav_in"])

    # rim + internals as one section, closed by +/-0.02 mm so point contacts fuse (clean STL)
    lower = (rim + ((spokes + hub + cav_out) ^ cell)).offset(0.02, JoinType.Miter).offset(-0.02, JoinType.Miter) ^ cell
    solid = slab(lower, 0, top) + slab(rim, top, H)
    if L["label"] is not None:
        c, ang, lw, lh, _ = L["label"]
        solid = solid + slab(cs_rect(c, lw, lh, ang), 0, LABEL_TAB[2])
    if L["under"]:
        # piezo pocket from the cardboard down to the floor, floor, cavity below it
        solid = solid - slab(cs_circle(pz, L["hole_r"]), H - POCKET, H + 1)
        solid = solid - slab(cav_in, -1, CAV_DEPTH)
        solid = solid - slab(cs_circle(pz, 2.5, 24), -1, H + 1)                      # wire hole in the floor
    else:
        solid = solid - slab(cs_circle(pz, L["hole_r"]), -1, H + 1)                 # wires drop straight out
        solid = solid - slab(cav_in, -1, CAV_DEPTH)
    # wire notches in both end walls of the cavity, open at the underside
    ca = np.radians(p["angle"])
    for s in (-1, 1):
        c = np.array([p["x"], p["y"]]) + s * (CAV[0] / 2 + CAV_WALL / 2) * np.array([np.cos(ca), np.sin(ca)])
        solid = solid - slab(cs_rect(c, CAV_WALL + 2, NOTCH[0], p["angle"]), -1, NOTCH[1])
    if L["label"] is not None:
        c, ang, _, _, tsize = L["label"]
        solid = solid - slab(text_cs(t["pad"], tsize, c, ang), -1, LABEL_DEPTH)
    else:   # in the cavity ceiling, 10 mm along from the centre (clear of the floor's wire hole)
        c = np.array([p["x"], p["y"]]) + 10 * np.array([np.cos(ca), np.sin(ca)])
        solid = solid - slab(text_cs(t["pad"], 4.0, c, p["angle"]), CAV_DEPTH - 1, CAV_DEPTH + 0.4)
    return solid


def build_lid():
    """Shared cavity lid: a plate over the cavity mouth with a lip along the long sides
    (the ends stay open for the wire notches). Push in; a dot of hot glue if it's loose."""
    w, h = CAV
    plate = slab(CrossSection.square((w + 2 * CAV_WALL, h + 2 * CAV_WALL), True), 0, 1.0)
    lip = CrossSection()
    for s in (-1, 1):
        lip = lip + cs_rect((0, s * (h / 2 - 0.2 - 0.5)), w - 10, 1.0, 0)
    tab = text_cs("LID", 3, (0, 0), mirror=False)
    return plate + slab(lip, 1.0, 2.6) - slab(tab, 0.6, 1.1)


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


def render_3d(m, title, path):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    mt = to_trimesh(m)
    fig = plt.figure(figsize=(12, 6))
    for k, (elev, lab) in enumerate([(55, "from above (cardboard side)"), (-55, "from below (open side, cavity, label)")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        tri = mt.vertices[mt.faces]
        n = mt.face_normals
        light = np.array([0.3, -0.4, 0.85 if elev > 0 else -0.85])
        shade = 0.35 + 0.6 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=np.c_[np.repeat(shade[:, None], 3, 1) * [0.95, 0.93, 0.88], np.ones(len(shade))], edgecolor="none"))
        lo, hi = mt.bounds
        c = (lo + hi) / 2
        r = (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(elev=elev, azim=-60)
        ax.set_axis_off()
        ax.set_title(lab, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    tiles = json.load(open(os.path.join(HERE, "tiles.json")))
    sizes = disc_sizes()
    os.makedirs(OUT, exist_ok=True)
    plans = {t["pad"]: plan_tile(t, sizes) for t in tiles}
    print(f"discs: large {sizes['large'][0]} mm, small {sizes['small'][0]} mm (from piezo_mount.scad)")
    print(f"{'pad':4s} {'cavity':6s} {'H':>4s} {'print L x W':>13s} {'cm3':>5s} {'g PLA':>6s}  notes")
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
        print(f"{t['pad']:4s} {'under' if L['under'] else 'beside':6s} {L['H']:4.1f} {dims[0]:6.0f} x {dims[1]:4.0f} {vol:5.1f} {vol * PLA_DENSITY:6.1f}  {'; '.join(notes)}")
        if t["pad"] in ("O3", "C5"):
            render_3d(m, f"Tile {t['pad']} ({t['note']}), cavity {'under' if L['under'] else 'beside'} the piezo",
                      os.path.join(HERE, "renders", f"tile_{t['pad']}_3d.png"))
    to_trimesh(build_lid()).export(os.path.join(OUT, "tile_lid.3mf"))
    print(f"total {tot_v:.0f} cm3 = {tot_v * PLA_DENSITY:.0f} g solid PLA (foaming PLA: roughly half)")
    if not only:
        render_layout(tiles, plans, os.path.join(HERE, "renders", "tiles_layout.png"))


if __name__ == "__main__":
    main()
