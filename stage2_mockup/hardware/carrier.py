#!/usr/bin/env python3
"""Option B (chosen 5 Dec): a solid printed bowl under the pads.

Per pad, from the top:  skin (piezo glued into it) / tile / TPU sheet / carrier piece.

  * TPU sheet   the tile's outline, TPU_T thick, full area: every point of the tile is backed,
                and the soft layer keeps a hit on one pad from reaching its neighbours.
  * Carrier     one continuous shell, CARRIER_T thick (along each pad's normal), with a flat seat
                under every pad. It is cut into one piece per pad along VERTICAL surfaces that
                follow the groove lines seen from above (the plan groove cells), so neighbouring
                pieces meet face to face and glue edge to edge. The outer pieces end at r = R_OUT,
                where the wall (P5) takes over.
  * Holes       through the TPU and the carrier under each circuit lid (lid access, wires out).

Printing: each carrier piece prints SEAT DOWN (its seat is flat). Its joint faces are vertical in
the drum, so they lean by the pad's tilt (<= 36 deg) when printed: no supports. The script checks
for overhangs steeper than 45 deg anyway.

All geometry in a pad's own frame (surface_cells.py): (a, b, h), h along the normal, h = 0 the
skin's flat underside; the tile occupies -H..0, the TPU -(H+TPU_T)..-H, the carrier below that.
"""
import json
import os
import sys

import numpy as np
from manifold3d import CrossSection, Manifold
from shapely.geometry import Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TPU_T = 2.0          # TPU sheet under each tile
D_SLOPE = 0.4        # the bowl's underside depth changes by at most this per mm of radius
CARRIER_MIN = 6.0    # carrier thickness at its thinnest (under the deepest seat); every piece
                     # runs down to one common smooth underside, so joints always have this much face
R_OUT = 244.3        # bowl and TPU fill run out to the wall's inside face (r 244.5, wall.py)
LID_CLEAR = 0.4      # lid pocket in the TPU sheet: lid outline + this
WIRE_HOLE_R = 3.0    # round hole through the bowl for each pad's 2-core cable (6 mm)
CAV_OUT_U = 18.0 + 1.6   # outer face of the cavity's OUT end wall, along u (make_tiles CAV[0] / 2 + CAV_WALL)
KEEP_CLEAR = 0.2     # fit clearance round each pad (tile, skin, TPU top) in the TPU fill and the bowl
OWNER_ORDER = ("outer", "central", "inner")   # who takes the groove fill along a shared edge
GROOVE_REACH = 9.0   # how far past its outline a tray reaches for groove fill (widest groove ~7)
LEFTOVER = [0.0]
FILL_MIN = 1.2       # thinnest TPU groove fill kept (3 perimeters of a 0.4 nozzle); thinner -> air
THIN_CUT = [0.0]     # volume of fill left as air for being thinner than FILL_MIN
SLIVERS = [(0, 0.0)]  # (count, volume) of slivers dropped from the groove fill
SLIVER = 5.0         # mm3: groove-fill bits smaller than this, cut off from every tray, are dropped     # groove fill no tray could take (mm3): should be ~0
POST_R = 5.0         # TPU post / puck behind the piezo: radius (presses the ceramic's centre)
PRELOAD = 0.5        # the post stands this far past the disc's back face (soft TPU squeezes)


def plan_cells():
    """Plan groove cells seen from above, (x, -z), un-shrunk, so they partition the plan;
    outer cells clipped at R_OUT."""
    from make_tiles import seen_from_above
    rim = Point(0, 0).buffer(R_OUT, 256)
    out = {}
    for t in json.load(open(os.path.join(HERE, "tiles.json"))):
        t = seen_from_above(t)
        c = Polygon(t["polygon"]).buffer(0.6, join_style=2).intersection(rim)
        out[t["pad"]] = c if c.geom_type == "Polygon" else max(c.geoms, key=lambda g: g.area)
    return out


def frame(t):
    return tuple(np.asarray(t["frame"][k], float) for k in ("origin", "e1", "e2", "n"))


def to_world_fn(t):
    O, e1, e2, n = frame(t)
    return lambda V: O + V[:, :1] * e1 + V[:, 1:2] * e2 + V[:, 2:3] * n


def to_local_fn(t):
    O, e1, e2, n = frame(t)
    M = np.c_[e1, e2, n]                       # columns
    return lambda V: (V - O) @ M


def plan_prism(poly, y0=-250.0, y1=150.0):
    """Vertical prism (drum y axis) over a plan polygon given seen from above, (x, -z).
    Extruded along w, then (a, b, w) -> (x, y, z) = (a, w, -b), a proper rotation."""
    from make_tiles import cs_poly
    m = cs_poly(poly).extrude(y1 - y0).translate((0, 0, y0))
    return m.warp_batch(lambda V: np.c_[V[:, 0], V[:, 2], -V[:, 1]])


def local_slab(cs, h0, h1, t):
    """Pad-frame prism over a CrossSection (pad (a, b) coordinates), h0..h1, placed in the drum."""
    m = cs.extrude(h1 - h0).translate((0, 0, h0))   # no refine: the warp is rigid, and refining made coincident walls mismatch (5 Dec: confetti)
    f = to_world_fn(t)
    return m.warp_batch(lambda V: f(V))


R_SMOOTH = 236.0     # the scan stops at r = 238 (surface_cells.Surface fills past it with nearest values,
                     # which is jagged); the bowl's underside holds the r = 236 height out to the wall


def rim_y(surf, x, z):
    """surf.y with the plan radius held at R_SMOOTH or less (same angle): smooth out to the wall."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    r = np.hypot(x, z)
    k = np.where(r > R_SMOOTH, R_SMOOTH / np.maximum(r, 1e-9), 1.0)
    return surf.y(x * k, z * k)


def underside(surf, Dfn):
    """y(x, z) of the bowl's common underside (also the wall's ledge top, wall.py)."""
    return lambda x, z: rim_y(surf, x, z) - Dfn(np.hypot(x, z))


def bottom_depth(tiles, plans, seat):
    """D(r): how far below the playing surface the carrier's common underside runs, as a smooth
    function of plan radius. Every seat is at least CARRIER_MIN above it, so every glued joint
    between neighbouring pieces has at least CARRIER_MIN of face."""
    from surface_cells import Surface
    from make_tiles import seen_from_above  # noqa: F401
    from shapely import contains_xy
    surf = Surface()
    rb = np.arange(0, R_OUT + 12, 2.0)
    dmax = np.zeros_like(rb)
    cells = plan_cells()

    def add(P):
        depth = rim_y(surf, P[:, 0], P[:, 2]) - P[:, 1]            # seat below the (smoothed) surface, vertical
        k = np.clip(np.searchsorted(rb, np.hypot(P[:, 0], P[:, 2])), 0, len(rb) - 1)
        np.maximum.at(dmax, k, depth)

    def grid(poly, step=2.0):
        x0, y0, x1, y1 = poly.bounds
        ga, gb = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
        G = np.c_[ga.ravel(), gb.ravel()]
        G = G[contains_xy(poly.buffer(step), G[:, 0], G[:, 1])]
        return G

    for t in tiles:
        p = t["pad"]
        O, e1, e2, n = frame(t)
        # (1) the pad's own seat under its whole footprint (it pokes past the groove line when tilted)
        G = grid(plans[p]["cell"].buffer(KEEP_CLEAR, join_style=2))
        add(to_world_fn(t)(np.c_[G, np.full(len(G), seat[p])]))
        # (2) the seat plane continued over the pad's whole plan share, out to the groove lines
        G = grid(cells[p])
        x, z = G[:, 0], -G[:, 1]
        y = O[1] + (seat[p] - (x - O[0]) * n[0] - (z - O[2]) * n[2]) / n[1]
        add(np.c_[x, y, z])
    # running max over +-12 mm, then slope-limited (D only ever grows, i.e. the bowl only gets
    # thicker): no step steeper than D_SLOPE. 16 Dec: the plain running max left a 15 mm cliff
    # at r ~118 (central -> outer seats), which stretched the splice plates and looked jagged.
    w = 6
    D = np.array([dmax[max(0, i - w):i + w + 1].max() for i in range(len(rb))])
    D = (D[None, :] - D_SLOPE * np.abs(rb[:, None] - rb[None, :])).max(axis=1) + CARRIER_MIN
    return lambda r: np.interp(r, rb, D), surf


def post_dims(L, seat_h):
    """TPU post (beside-tiles) or loose puck (under-tiles) behind the piezo: radius, bottom and
    top in the pad frame. The top is PRELOAD past the disc's back face, so it squeezes the disc
    into its pocket in the skin."""
    from make_tiles import PIEZO_T
    depth = L.get("piezo_pocket", (PIEZO_T + 0.1, 0))[0]
    back = depth - PIEZO_T                         # the disc's ceramic face, h above the skin underside
    if L["under"]:
        from make_tiles import POCKET
        return POST_R, -POCKET, back + PRELOAD     # puck on the floor of the tile's piezo pocket
    return POST_R, seat_h + 0.5, back + PRELOAD    # from inside the tray sheet up through the tile


def heightfield(fn, above, R=R_OUT + 6, step=3.0):
    """Solid over a plan disc of radius R bounded by y = fn(x, z): everything above it (to
    y = 200) if above, else everything below it (to y = -300)."""
    m = plan_prism(Point(0, 0).buffer(R, 128), 0.0, 1.0).refine_to_length(step)

    def warp(V):
        x, y, z = V[:, 0], V[:, 1], V[:, 2]
        f = fn(x, z)
        if above:
            return np.c_[x, np.where(y > 0.5, 200.0, f), z]
        return np.c_[x, np.where(y > 0.5, f, -300.0), z]
    return m.warp_batch(warp)




def lid_outline(L):
    """The circuit lid's outline in the tile's (a, b): the cavity wall rectangle and its 2 screw
    ears, hulled (as make_tiles.build_lid)."""
    from shapely.geometry import MultiPoint
    from make_tiles import LID_BOSS
    pts = list(L["cav_out"].exterior.coords)
    for uv in L["fix"]["lid_uv"]:
        pts += list(Point(*L["to_pan"](*uv)).buffer(LID_BOSS[0] / 2 + 0.8, 24).exterior.coords)
    return MultiPoint(pts).convex_hull

def _bbox_overlap(m, n):
    a, b = m.bounding_box(), n.bounding_box()
    return all(a[i] <= b[i + 3] and b[i] <= a[i + 3] for i in range(3))

def build(tiles, plans):
    """World-frame TPU trays and carrier pieces.

    Carrier piece p: inside p's vertical groove prism, between the common underside and p's seat,
    minus every neighbour's footprint from its seat upward, minus the lid-access hole.
    TPU (owner's idea, 5 Dec): everything between the carrier and the playing surface that the
    pads don't occupy, i.e. the sheet under each tile AND the grooves between pads, filled flush
    with the playing surface. Split into one tray per pad along the groove lines (TPU_SPLIT apart)."""
    from make_tiles import cs_poly
    cells = plan_cells()
    tmap = {t["pad"]: t for t in tiles}
    seat = {p: -(plans[p]["H"] + TPU_T) for p in tmap}
    import time as _time
    _t0 = [_time.time()]

    def _t(what):                                   # progress and timing of each stage
        now = _time.time()
        print(f"  carrier: {what} ({now - _t0[0]:.0f} s)", flush=True)
        _t0[0] = now
    Dfn, surf = bottom_depth(tiles, plans, seat)
    above_bottom = heightfield(underside(surf, Dfn), True)
    below_surface = heightfield(lambda x, z: rim_y(surf, x, z), False)   # smoothed past r 236: the raw scan edge is jagged (16 Dec: 6 mm spikes at the wall)
    keep_seat, keep_pad, holes, hole_col = {}, {}, {}, {}
    for p, t in tmap.items():
        L = plans[p]
        out = cs_poly(L["cell"].buffer(KEEP_CLEAR, join_style=2))
        keep_seat[p] = local_slab(out, seat[p], 60.0, t)            # pad + its TPU sheet
        keep_pad[p] = local_slab(out, -L["H"], 60.0, t)              # pad only (tile and skin)
        # owner, 5 Dec: only the 2-core cable has to get out, so the bowl gets one small round
        # hole under the cavity's OUT end (where the SIG and GND notches are); the lid and its
        # screw heads sit in a pocket in the TPU sheet only. To service a circuit: skin off,
        # tile out of its tray (not glued), unscrew the lid.
        holes[p] = cs_poly(lid_outline(L).buffer(LID_CLEAR, join_style=2))
        ex = L["to_pan"](L.get("cav_out_u", CAV_OUT_U) + WIRE_HOLE_R - 1.0, 0.0)
        hole_col[p] = (local_slab(holes[p], seat[p] - 0.01, -L["H"], t)
                       + local_slab(cs_poly(Point(*ex).buffer(WIRE_HOLE_R, 32)), seat[p] - 120.0, -L["H"], t))
    _t("pads and keep-outs")
    pads_all = Manifold.batch_boolean(list(keep_pad.values()), __import__("manifold3d").OpType.Add)
    tpu, carrier = {}, {}
    for p, t in tmap.items():
        L = plans[p]
        big = cs_poly(L["cell"].buffer(40.0, join_style=1))
        prism = plan_prism(cells[p])
        piece = local_slab(big, seat[p] - 80.0, seat[p], t) ^ prism ^ above_bottom
        for q in tmap:
            if q != p:
                piece = piece - keep_seat[q]
        carrier[p] = piece - hole_col[p]
    # wall joints (wall.py): pockets for the stand's hook tips, and M3 heat-set insert holes in
    # the outer pieces' underside for the screws up through the wall's ledge
    import wall as WL
    keep_out = []
    for th in WL.HOOK_THETA:
        bx = Manifold.cube((20.0, 15.0, 18.0), True).translate((241.0, 31.5, 0.0))   # r 231-251, y 24-39
        keep_out.append(bx.rotate((0, -th, 0)))
    scr_path = os.path.join(HERE, "wall_screws.json")
    if os.path.exists(scr_path):
        for sc in json.load(open(scr_path)):
            x, y, z = sc["xyz"]
            keep_out.append(Manifold.cylinder(WL.INSERT[1] + 0.5, WL.INSERT[0] / 2, WL.INSERT[0] / 2, 24)
                            .rotate((-90, 0, 0)).translate((x, y - 0.5, z)))
    HOOK_CUT = Manifold.batch_boolean(keep_out, __import__("manifold3d").OpType.Add)
    for p in carrier:
        if _bbox_overlap(carrier[p], HOOK_CUT):
            carrier[p] = carrier[p] - HOOK_CUT
    # each bowl piece must print as ONE part: a bit cut off by a neighbour's pad goes to the
    # neighbour it touches (union stays one part), else it is reported
    for p in list(carrier):
        parts = sorted(carrier[p].decompose(), key=lambda m: -m.volume())
        if len(parts) < 2:
            continue
        carrier[p] = parts[0]
        for bit in parts[1:]:
            for q in carrier:
                if q != p and _bbox_overlap(bit, carrier[q]) and len((carrier[q] + bit).decompose()) == 1:
                    carrier[q] = carrier[q] + bit
                    print(f"  bowl {p}: a {bit.volume():.0f} mm3 bit joined to {q}")
                    break
            else:
                print(f"  bowl {p}: a {bit.volume():.0f} mm3 bit is LOOSE (dropped)")
    carrier_all = Manifold.batch_boolean(list(carrier.values()), __import__("manifold3d").OpType.Add)
    _t("bowl pieces")
    # all the TPU there is: between bowl and playing surface, not pads, not bowl, not lid holes
    fill = below_surface ^ above_bottom ^ plan_prism(Point(0, 0).buffer(R_OUT, 128))
    fill = fill - carrier_all - pads_all
    fill = fill - HOOK_CUT
    fill = fill - Manifold.batch_boolean(list(hole_col.values()), __import__("manifold3d").OpType.Add)
    _t("fill")
    # 1) each pad's sheet: under its own outline, seat to tile
    sheet = {p: fill ^ local_slab(cs_poly(plans[p]["cell"].buffer(KEEP_CLEAR, join_style=2)), seat[p] - 1, -plans[p]["H"] + 1.0, t)   # +1: no face coplanar with the pad bottom (5 Dec: 1500 zero-volume slivers per pad)
             for p, t in tmap.items()}
    grooves = fill - Manifold.batch_boolean(list(sheet.values()), __import__("manifold3d").OpType.Add)
    _t("sheets and grooves")
    # 1b) no TPU thinner than FILL_MIN: where two pads come closer than that (below the surface,
    #     where their tilts converge) the groove is left as air, which isolates them just as well.
    #     A point is in that zone if it is within FILL_MIN/2 of both pads.
    grown = {p: local_slab(cs_poly(plans[p]["cell"].buffer(KEEP_CLEAR + FILL_MIN / 2, join_style=1)),
                           seat[p] - 30.0, 60.0, t) for p, t in tmap.items()}
    names = list(tmap)
    thin = []
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            if _bbox_overlap(grown[p], grown[q]):
                z = grown[p] ^ grown[q]
                if not z.is_empty():
                    thin.append(z)
    if thin:
        tz = Manifold.batch_boolean(thin, __import__("manifold3d").OpType.Add)
        THIN_CUT[0] = (grooves ^ tz).volume()
        grooves = grooves - tz
    _t("thin fill removed")
    # 2) each groove goes WHOLE to one tray (a half-groove fin would be < 1 mm thick in places):
    #    pads in OWNER_ORDER take the grooves along their sides; later pads take what is left
    order = sorted(tmap, key=lambda p: (OWNER_ORDER.index(tmap[p]["ring"]), int(p[1:])))
    reach = {p: local_slab(cs_poly(plans[p]["cell"].buffer(GROOVE_REACH, join_style=2)), seat[p] - 30, 60.0, tmap[p])
             for p in tmap}
    # ownership decided in PLAN with 2D shapes: each pad, in order, claims its plan cell + reach,
    # less what earlier pads claimed; then one cut of the groove fill per pad. (5 Dec: handing
    # every sliver on to the next pad one boolean at a time took over an hour.)
    from shapely.ops import unary_union
    claimed = None
    loose = []
    LEFTOVER[0] = 0.0
    for p in order:
        own = cells[p].buffer(GROOVE_REACH, join_style=2)
        if claimed is not None:
            own = own.difference(claimed)
        claimed = own if claimed is None else unary_union([claimed, own])
        polys = [g_ for g_ in getattr(own, "geoms", [own]) if g_.geom_type == "Polygon" and g_.area > 0.5]
        _a = _time.time()
        g = (grooves ^ Manifold.batch_boolean([plan_prism(g_) for g_ in polys], __import__("manifold3d").OpType.Add)
             if polys else Manifold())
        _nt = g.num_tri()
        _b = _time.time()
        parts = sorted((sheet[p] + g).decompose(), key=lambda m: -m.volume())
        print(f"    {p}: cut {_b - _a:.1f} s ({_nt} tri), join+split {_time.time() - _b:.1f} s, {len(parts)} parts", flush=True)
        tpu[p] = parts[0] if parts else sheet[p]
        loose += [m for m in parts[1:] if m.volume() >= SLIVER]
    # pieces not joined to their own tray: offer each to every tray whose box it overlaps, in one
    # union per tray, then split each tray once and keep its main body (5 Dec: a split check per
    # piece per tray was most of the hour). Whatever joins no tray is reported as LEFTOVER.
    offers = {q: [] for q in tpu}
    for m in loose:
        for q in tpu:
            if _bbox_overlap(m, tpu[q]):
                offers[q].append(m)
    taken = set()
    for q, ms in offers.items():
        if not ms:
            continue
        parts = sorted(Manifold.batch_boolean([tpu[q]] + ms, __import__("manifold3d").OpType.Add).decompose(),
                       key=lambda m: -m.volume())
        tpu[q] = parts[0]
        v0 = tpu[q].volume()
        for m in ms:                       # joined if the main body grew by about its volume
            taken.add(id(m)) if (parts[0] ^ m).volume() > 0.5 * m.volume() else None
    LEFTOVER[0] = sum(m.volume() for m in loose if id(m) not in taken)
    SLIVERS[0] = (len(loose), LEFTOVER[0])
    _t("grooves shared out")
    # punch marks along the grooves (groove_lines.py) where they cross the groove fill
    import groove_lines as GL
    dents = [GL.dent(q) for q in GL.load()]
    for p in tpu:
        near = [d for d in dents if _bbox_overlap(d, tpu[p])]
        if near:
            tpu[p] = tpu[p] - Manifold.batch_boolean(near, __import__("manifold3d").OpType.Add)
    for p, t in tmap.items():
        L = plans[p]
        tray = tpu[p]
        r, h0, h1 = post_dims(L, seat[p])
        if not L["under"]:
            # owner's idea, 5 Dec: a soft post up through the tile's ceramic hole, pressing the
            # disc into its pocket in the skin (the drum-trigger foam cone)
            tray = tray + local_slab(CrossSection.circle(r, 48).translate(tuple(L["pz"])), h0, h1, t)
        tpu[p] = tray
    bottom = lambda x, z: underside(surf, Dfn)(np.atleast_1d(x), np.atleast_1d(z))[0]
    return tpu, carrier, holes, cells, (seat, bottom, Dfn)


def joint_report(tiles, cells, seatinfo):
    """Along every shared plan boundary: how much the two carrier pieces' vertical extents overlap
    (the glue face height): from the common underside up to the lower of the two seats."""
    seat, bottom, _ = seatinfo
    tmap = {t["pad"]: t for t in tiles}
    pads = list(tmap)

    def yrange(p, x, z):
        O, e1, e2, n = frame(tmap[p])
        # h = (P - O).n for P = (x, y, z):  y = O_y + (h - (x - O_x) n_x - (z - O_z) n_z) / n_y
        ys = O[1] + (seat[p] - (x - O[0]) * n[0] - (z - O[2]) * n[2]) / n[1]
        return bottom(x, z), ys

    rows = []
    for i, p in enumerate(pads):
        for q in pads[i + 1:]:
            shared = cells[p].buffer(0.3).intersection(cells[q].buffer(0.3))
            if shared.is_empty or shared.area < 5:
                continue
            line = cells[p].boundary.intersection(cells[q].buffer(0.3))
            if line.is_empty or line.length < 3:
                continue
            ov = []
            for s in np.linspace(0, line.length, max(4, int(line.length / 3))):
                pt = line.interpolate(s)
                x, z = pt.x, -pt.y                       # seen from above (x, -z) -> drum (x, z)
                a0, a1 = yrange(p, x, z)
                b0, b1 = yrange(q, x, z)
                ov.append(min(a1, b1) - max(a0, b0))
            ov = np.array(ov)
            rows.append((p, q, line.length, ov.min(), np.median(ov)))
    return rows


def overhangs(m, t, seat_h):
    """Area (mm2) of faces pointing down more steeply than 45 deg when the piece prints seat
    down, not counting the seat itself."""
    mesh = m.to_mesh()
    V = np.asarray(mesh.vert_properties)[:, :3]
    F = np.asarray(mesh.tri_verts)
    loc = to_local_fn(t)(V)
    A, B, C = loc[F[:, 0]], loc[F[:, 1]], loc[F[:, 2]]
    nrm = np.cross(B - A, C - A)
    area = np.linalg.norm(nrm, axis=1) / 2
    nrm = nrm / (2 * area[:, None] + 1e-12)
    # print frame: up = -n (seat on the bed), so a face points down in print if its normal has +h
    down = nrm[:, 2] > np.cos(np.radians(45))
    on_bed = np.abs((A[:, 2] + B[:, 2] + C[:, 2]) / 3 - seat_h) < 0.05
    return area[down & ~on_bed].sum()


def tray_print(m, t, seat_h):
    """A TPU tray prints sheet down (bed at the seat, up = +n). Returns how far it reaches below
    the seat (mm; > 0 means a fin hangs below the bed and the tray can't print that way) and the
    area (mm2) of faces pointing down more steeply than 45 deg, off the bed."""
    mesh = m.to_mesh()
    V = to_local_fn(t)(np.asarray(mesh.vert_properties)[:, :3])
    F = np.asarray(mesh.tri_verts)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nrm = np.cross(B - A, C - A)
    area = np.linalg.norm(nrm, axis=1) / 2
    nrm = nrm / (2 * area[:, None] + 1e-12)
    down = nrm[:, 2] < -np.cos(np.radians(45))
    on_bed = np.abs((A[:, 2] + B[:, 2] + C[:, 2]) / 3 - seat_h) < 0.05
    return seat_h - V[:, 2].min(), area[down & ~on_bed].sum()
