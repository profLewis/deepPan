#!/usr/bin/env python3
"""Hall-era hub (16 Dec 2026, revised: owner's idea of a bottom plate with doors).

The electronics no longer hang from the bowl (which is struck). They sit on a BOTTOM PLATE
that closes the drum's open bottom:

  * RING PLATE: 3 mm PLA, out to the wall's inside face, resting on a LIP round the inside of
    the wall's bottom edge (wall.py) and held by M3 bolts + nuts up through the lip. Printed as
    4 quarters (each fits the P1S bed), joined by SPLICE STRIPS bolted underneath. A cut-out
    lets the control box slide in and out as before. In the middle, an OPENING with a raised
    FRAME round it (heat-set inserts from below) for the doors.
  * 3 DOORS under the opening, each screwed up into the frame from below: the middle door
    carries the HUB SLED (Pico 2, regulators, 5 V in, bus card) and 4 mux sleds, each side door
    3. Undo a door's screws and it drops down on its ribbons for service. No sled straddles two
    doors; each door fits the bed; up-turned flanges along the doors' inner edges stiffen them.
  * Every MUX SLED's comb faces outward to the opening's edge (assigned by direction, so each
    Hall sled faces its pads).
  * RIBBONS: a pad whose wire hole is outside the opening drops straight down onto the ring
    plate; one over the opening runs outward along the bowl's underside in the bowl's loops
    (cable_guides.py) to just past the opening's edge, then drops. On the ring plate they
    follow a CABLE PATH round the frame (CLIPS on the plate hold them) to the front of their
    Hall sled and over the frame into its comb; each ribbon's PZ core carries on round the path
    to its ring's piezo sled.

Used by make_view.py (electronics_hall), cable_guides.py (where the opening is), wall.py (lip
bolts). `python hub_deck.py` writes the print files to print/bottom_plate/.
All in the drum frame: y up, x and z across; theta = atan2(z, x).
"""
import os
import sys

import numpy as np
from manifold3d import CrossSection, FillRule, Manifold, OpType

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mux_sled as MS  # noqa: E402

# heights (drum frame)
Y_BOT = -116.0          # wall's bottom edge (wall.py)
LIP_H = 5.0             # wall lip, from the bottom edge up
LIP_IN = 236.0          # lip from here out to the wall's inside face
RING_T = 3.0
RING_Y0 = Y_BOT + LIP_H                 # ring plate underside (on the lip): -111
RING_TOP = RING_Y0 + RING_T             # -108
FRAME_W, FRAME_H = 14.0, 7.0            # frame round the opening: width, height from the ring's underside
DOOR_T = 3.0
DOOR_TOP = RING_Y0                      # doors under the frame: top face against its underside
OVL = 10.0              # doors reach this far under the ring past the opening
DOOR_GAP = 2.0          # between neighbouring doors
FLANGE = (2.0, 8.0)     # door stiffening flange: thickness, height
R_PLATE = 244.3         # ring plate radius (wall inside 244.5)
LIP_BOLT_R = 240.0
CTRL_CUT = (84.0, 165.0)  # control box cut-out: half-width, from this plan radius out
INSERT = (4.0, 5.0)     # M3 heat-set insert hole (diameter, depth)
CLEAR = 3.4             # M3 clearance
STRIP = (40.0, 3.0)     # splice strip under the ring's joints: width, thickness

# sled layout
SW = MS.CARD[0] + 2 * MS.CLR + 2 * MS.WALL + 2 * MS.EAR    # sled width with ears
SD = MS.CARD[1] + 2 * MS.CLR + 2 * MS.WALL + 6.0           # sled depth with the tie bar
SH = 13.6                                                  # sled height
HUB = (128.0, 64.0)
M_IN = 3.0              # sled to door edge / to the door's centre line
XM = SW + 2 * M_IN                      # middle door half-width: 79.2
COL_IN = M_IN + SW / 2                  # inner columns at x = +-39.6
X_SIDE_R = XM + DOOR_GAP + M_IN + SD / 2   # middle-row side sleds (turned): x centre
X_SIDE = XM + DOOR_GAP + M_IN + SW / 2     # top/bottom-row outer columns: x centre
X = X_SIDE + SW / 2 + 5.0               # opening half-width
ROW = SW / 2 + 6.0 + SD / 2             # top/bottom rows: z centre (middle row: turned sleds, +-SW/2)
Z = ROW + SD / 2 + 5.0                  # opening half-depth
ROAD = FRAME_W + 10.0                   # cable path this far outside the opening's edge
RIBBON_R = 1.6          # drawn as a round bundle (a real 10-way 1.27 mm ribbon is 12.7 x 0.9)
CLIP = (24.0, 14.0, 2.5, 6.0)           # cable clip on the ring: opening width, height, leg width, length


def mesh_of(m):
    g = m.to_mesh()
    return np.asarray(g.vert_properties)[:, :3].astype(float), np.asarray(g.tri_verts).astype(np.int64)


def road_rect():
    """Half-sizes of the cable path round the opening (plan x, z)."""
    return X + ROAD, Z + ROAD


def lip_thetas():
    """Ring-to-lip bolts: 2 per wall segment (mid +- 15 deg), none near the control box."""
    import wall as WL
    out = []
    for k in range(8):
        for d in (-15.0, 15.0):
            th = (45.0 * k + d) % 360.0
            if abs(((th - WL.CTRL_THETA + 180) % 360) - 180) > 24.0:
                out.append(th)
    return out


def pad_dirs(tiles):
    out = {}
    for t in tiles:
        O = np.asarray(t["frame"]["origin"], float)
        d = np.array([O[0], O[2]])
        out[t["pad"]] = d / (np.linalg.norm(d) + 1e-9)
    return out


def built_sleds():
    rows, groups = MS.channel_map()
    parts = {}
    for name, adc, en, what in MS.SLEDS:
        chans = [r for r in rows if r[0] == name]
        lines = []
        for p in groups[name]:
            ch = [r[3] for r in chans if r[4] == p]
            lines.append(f"{p}: {ch[0]}" if len(ch) == 1 else f"{p}: {ch[0]}-{ch[-1]}")
        parts[name] = MS.sled(name, adc, en, what, [" ".join(lines[i:i + 4]) for i in range(0, len(lines), 4)])
    return parts, rows, groups


class Placed:
    """A sled in the drum: local (x, y, z) with the comb on the y = 0 face and z up -> drum,
    centred at plan c on the floor y, comb facing plan direction d."""

    def __init__(self, m, c, d, floor_y):
        lo, hi = np.asarray(m.bounding_box()).reshape(2, 3)
        self.mid = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        b = -np.array([d[0], 0.0, d[1]])          # local +y (back) -> inward
        up = np.array([0.0, 1.0, 0.0])
        a = np.cross(b, up)
        self.R = np.stack([a, b, up], axis=1)
        self.T = np.array([c[0], floor_y, c[1]])

    def world(self, P):
        P = np.atleast_2d(np.asarray(P, float)) - self.mid
        return P @ self.R.T + self.T


def cells():
    """(centre (x, z), comb direction, door) for the 10 sled places."""
    out = []
    for x, door in ((-X_SIDE, "L"), (-COL_IN, "M"), (COL_IN, "M"), (X_SIDE, "R")):
        out.append(((x, ROW), (0.0, 1.0), door))
        out.append(((x, -ROW), (0.0, -1.0), door))
    out.append(((-X_SIDE_R, 0.0), (-1.0, 0.0), "L"))
    out.append(((X_SIDE_R, 0.0), (1.0, 0.0), "R"))
    return out


def doors():
    """name -> (x0, x1, z0, z1) plan outline of each door."""
    zz = (-Z - OVL, Z + OVL)
    return {"L": (-X - OVL, -XM - DOOR_GAP, *zz), "M": (-XM, XM, *zz), "R": (XM + DOOR_GAP, X + OVL, *zz)}


def door_screws():
    """name -> list of plan (x, z) screw points (up into the frame's inserts)."""
    zs = Z + OVL / 2
    xo = (XM + DOOR_GAP + X) / 2
    return {"M": [(sx * 45.0, sz * zs) for sx in (-1, 1) for sz in (-1, 1)],
            "L": [(-xo, -zs), (-xo, zs), (-X - OVL / 2, 0.0)],
            "R": [(xo, -zs), (xo, zs), (X + OVL / 2, 0.0)]}


def joints():
    """Ring quarter joints: (start, end) plan segments, under-ring parts only (clear of the doors
    and the lip)."""
    z0 = Z + OVL + 1.5
    x0 = X + OVL + 1.5
    return [((0.0, z0), (0.0, CTRL_CUT[1] - 4.0)),          # +z: the control box cut-out beyond
            ((0.0, -z0), (0.0, -(LIP_IN - 4.0))),
            ((x0, 0.0), (LIP_IN - 4.0, 0.0)),
            ((-x0, 0.0), (-(LIP_IN - 4.0), 0.0))]


def strip_bolts(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    return [a + (b - a) * f + s * n * 10.0 for f in (0.25, 0.75) for s in (-1, 1)]


def _plan_cs(poly_xz):
    """CrossSection in the manifold (x, y) plane from plan (x, z) points: y = -z, so that
    extruding along +z and turning -90 about x puts it in the drum frame (y up)."""
    return CrossSection([[(float(x), float(-z)) for x, z in poly_xz]], FillRule.NonZero)


def _slab(cs, y0, y1):
    """A plan CrossSection (x, -z) extruded from y0 to y1 in the drum frame."""
    return cs.extrude(y1 - y0).rotate((-90.0, 0.0, 0.0)).translate((0.0, y0, 0.0))


def _vcyl(xz, r, y0, y1, seg=20):
    return Manifold.cylinder(y1 - y0, r, r, seg).rotate((-90.0, 0.0, 0.0)).translate((xz[0], y0, xz[1]))


def rect(x0, x1, z0, z1):
    return _plan_cs([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])


def ring_plate(clips=()):
    """The ring plate as 4 quarters [(name, Manifold)], drum frame."""
    import wall as WL
    th = np.radians(WL.CTRL_THETA)
    disc = CrossSection.circle(R_PLATE, 360)
    opening = rect(-X, X, -Z, Z)
    frame = rect(-X - FRAME_W, X + FRAME_W, -Z - FRAME_W, Z + FRAME_W) - opening
    u, v = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    w, r0 = CTRL_CUT
    cut = _plan_cs([tuple(r0 * u - w * v), tuple(r0 * u + w * v), tuple(300 * u + w * v), tuple(300 * u - w * v)])
    plate = _slab(disc - opening - cut, RING_Y0, RING_TOP) + _slab(frame, RING_Y0, RING_Y0 + FRAME_H)
    holes = []
    for pts in door_screws().values():
        holes += [_vcyl(p, INSERT[0] / 2, RING_Y0 - 1.0, RING_Y0 + INSERT[1]) for p in pts]
    for t in lip_thetas():
        p = LIP_BOLT_R * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])
        holes.append(_vcyl(p, CLEAR / 2, RING_Y0 - 1.0, RING_TOP + 1.0))
    for a, b in joints():
        holes += [_vcyl(p, CLEAR / 2, RING_Y0 - 1.0, RING_TOP + 1.0) for p in strip_bolts(a, b)]
    plate = plate - Manifold.batch_boolean(holes, OpType.Add)
    if clips:
        plate = plate + Manifold.batch_boolean(list(clips), OpType.Add)
    g = 0.2
    quads = {"ring_xpzp": rect(g, 300, g, 300), "ring_xnzp": rect(-300, -g, g, 300),
             "ring_xnzn": rect(-300, -g, -300, -g), "ring_xpzn": rect(g, 300, -300, -g)}
    return [(n, plate ^ _slab(q, RING_Y0 - 5.0, RING_Y0 + 40.0)) for n, q in quads.items()]


def door_parts():
    """[(name, Manifold)] the 3 doors, drum frame, with screw holes and stiffening flanges."""
    out = []
    scr = door_screws()
    for n, (x0, x1, z0, z1) in doors().items():
        m = _slab(rect(x0, x1, z0, z1), DOOR_TOP - DOOR_T, DOOR_TOP)
        ft, fh = FLANGE
        for xe, s in ((x0, 1), (x1, -1)):        # flanges up along the edges that meet another door
            if abs(abs(xe) - XM) < 0.1 or abs(abs(xe) - XM - DOOR_GAP) < 0.1:
                xa, xb = sorted((xe, xe + s * ft))
                m = m + _slab(rect(xa, xb, -Z + 1.0, Z - 1.0), DOOR_TOP, DOOR_TOP + fh)
        m = m - Manifold.batch_boolean([_vcyl(p, CLEAR / 2, DOOR_TOP - DOOR_T - 1, DOOR_TOP + 1) for p in scr[n]], OpType.Add)
        out.append(("door_" + n, m))
    return out


def strip_parts():
    out = []
    for i, (a, b) in enumerate(joints()):
        a, b = np.asarray(a), np.asarray(b)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]]) * STRIP[0] / 2
        m = _slab(_plan_cs([tuple(a - n), tuple(b - n), tuple(b + n), tuple(a + n)]), RING_Y0 - STRIP[1], RING_Y0)
        m = m - Manifold.batch_boolean([_vcyl(p, CLEAR / 2, RING_Y0 - 5, RING_Y0 + 1) for p in strip_bolts(a, b)], OpType.Add)
        out.append((f"strip_{i}", m))
    return out


def clip(c, d, n_rib=1):
    """A cable clip on the ring plate's top at plan c, cable along plan direction d."""
    wo, ho, lw, ll = CLIP
    d = np.asarray(d, float) / np.linalg.norm(d)
    legs = [Manifold.cube((ll, lw, ho + 0.5)).translate((-ll / 2, s * wo / 2 + (0 if s > 0 else -lw), 0.0)) for s in (1, -1)]
    br = Manifold.cube((ll, wo + 2 * lw, 2.0)).translate((-ll / 2, -wo / 2 - lw, ho))
    m = Manifold.batch_boolean(legs + [br], OpType.Add)       # local x along the cable, z up
    a = np.degrees(np.arctan2(-d[1], d[0]))                    # plan (x, z) -> manifold (x, -z) angle
    return m.rotate((0, 0, a)).rotate((-90.0, 0.0, 0.0)).translate((c[0], RING_TOP - 0.01, c[1]))


def clip_sites():
    """Clips along the cable path: the middle of each side and halfway to the corners."""
    RX, RZ = road_rect()
    out = []
    for f in (-0.55, 0.0, 0.55):
        out += [((f * RX, RZ), (1, 0)), ((f * RX, -RZ), (1, 0)), ((RX, f * RZ), (0, 1)), ((-RX, f * RZ), (0, 1))]
    return out


def layout(tiles, under=None):
    """Returns (pieces, info): pieces is a list of (kind, V, F) in the drum frame; info has each
    sled's Placed, the floor y, the comb slot points."""
    from scipy.optimize import linear_sum_assignment
    sleds, rows, groups = built_sleds()
    hub = MS.hub_sled()
    s_lo, s_hi = np.asarray(sleds["P-O"].bounding_box()).reshape(2, 3)
    assert abs((s_hi - s_lo)[0] - SW) < 0.5 and abs((s_hi - s_lo)[1] - SD) < 0.5, "sled size changed: update SW, SD"
    cl = cells()
    dirs = pad_dirs(tiles)
    names = [s[0] for s in MS.SLEDS]
    want = [np.mean([dirs[p] for p in groups[n]], axis=0) for n in names]
    C = np.array([[-np.dot(w, np.array(c[0]) / np.linalg.norm(c[0])) for c in cl] for w in want])
    ri, ci = linear_sum_assignment(C)
    where = {names[r]: cl[c] for r, c in zip(ri, ci)}
    floor_y = DOOR_TOP
    pieces = []
    clips = [clip(c, d) for c, d in clip_sites()]
    for n, m in ring_plate(clips):
        pieces.append(("ring", *mesh_of(m)))
    for n, m in door_parts():
        pieces.append(("door", *mesh_of(m)))
    for n, m in strip_parts():
        pieces.append(("strip", *mesh_of(m)))
    # bolts: lip (ring to wall), strips, doors
    bolts = []
    for t in lip_thetas():
        p = LIP_BOLT_R * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])
        bolts.append(_vcyl(p, 1.5, Y_BOT - 2.0, RING_TOP + 3.0, 12))
    for a, b in joints():
        bolts += [_vcyl(p, 1.5, RING_Y0 - STRIP[1] - 2.0, RING_TOP + 3.0, 12) for p in strip_bolts(a, b)]
    for pts in door_screws().values():
        bolts += [_vcyl(p, 1.5, DOOR_TOP - DOOR_T - 2.0, RING_Y0 + 7.0, 12) for p in pts]
    pieces.append(("bolt", *mesh_of(Manifold.batch_boolean(bolts, OpType.Add))))
    info = {"place": {}, "deck_y": DOOR_TOP, "floor_y": floor_y, "sh": SH, "where": where}
    for n in names:
        (cx, cz), d, door = where[n]
        P = Placed(sleds[n], (cx, cz), d, floor_y)
        info["place"][n] = P
        V, F = mesh_of(sleds[n])
        pieces.append(("sled_h" if n.startswith("H") else "sled_p", P.world(V), F))
        cx0 = MS.WALL + MS.CLR
        card = Manifold.cube(MS.CARD).translate((cx0, cx0, MS.FLOOR + MS.POST_H))
        V, F = mesh_of(card)
        pieces.append(("card", P.world(V), F))
        brd = Manifold.cube((41.0, 18.5, 1.6)).translate((cx0 + (MS.CARD[0] - 41) / 2, cx0 + 16, MS.FLOOR + MS.POST_H + 4.0))
        V, F = mesh_of(brd)
        pieces.append(("board", P.world(V), F))
    Ph = Placed(hub, (0.0, 0.0), (0.0, -1.0), floor_y)
    info["place"]["hub"] = Ph
    V, F = mesh_of(hub)
    pieces.append(("hubsled", Ph.world(V), F))
    pico = Manifold.cube((MS.PICO[0], MS.PICO[1], 1.2)).translate((6, 6, MS.FLOOR + 4.0))
    V, F = mesh_of(pico)
    pieces.append(("pico", Ph.world(V), F))
    for (x, y) in ((76, 13), (76, 32)):
        r = Manifold.cube((MS.REG[0], MS.REG[1], 4.0)).translate((x - MS.REG[0] / 2, y - MS.REG[1] / 2, MS.FLOOR))
        V, F = mesh_of(r)
        pieces.append(("reg", Ph.world(V), F))
    info["rows"] = rows
    info["X"], info["Z"] = X, Z
    return pieces, info


def slot(info, sled, ch, out=0.0, dz=0.0):
    """World point at comb slot ch of a sled, `out` mm in front of the comb face, dz above the
    slot bottom."""
    P = info["place"][sled]
    x = MS.WALL + MS.CLR + MS.COMB_X0 + ch * MS.PITCH
    z = MS.FLOOR + MS.POST_H + MS.CARD[2] + 0.8 + dz
    return P.world([[x, -out, z]])[0]


def _corners():
    RX, RZ = road_rect()
    return np.array([(RX, RZ), (-RX, RZ), (-RX, -RZ), (RX, -RZ)])


def _s_of(C, p):
    acc = 0.0
    for k in range(4):
        a, b = C[k], C[(k + 1) % 4]
        L = np.linalg.norm(b - a)
        t = np.dot(p - a, b - a) / L ** 2
        if -1e-6 <= t <= 1 + 1e-6 and np.linalg.norm(a + (b - a) * t - p) < 1e-3:
            return acc + t * L
        acc += L
    raise ValueError(p)


def _walk(C, p, q):
    """Plan points along the path from p to q, the shorter way round (corners included)."""
    per = sum(np.linalg.norm(C[(k + 1) % 4] - C[k]) for k in range(4))
    sp, sq = _s_of(C, p), _s_of(C, q)
    fwd = (sq - sp) % per
    corners = [(_s_of(C, c), c) for c in C]
    if fwd <= per / 2:
        mid = sorted(((sc - sp) % per, c) for sc, c in corners if 0 < (sc - sp) % per < fwd)
    else:
        back = per - fwd
        mid = sorted(((sp - sc) % per, c) for sc, c in corners if 0 < (sp - sc) % per < back)
    return [p] + [c for _, c in mid] + [q]


def inside_road(D):
    RX, RZ = road_rect()
    return abs(D[0]) < RX and abs(D[1]) < RZ


def on_road(D):
    """Where a cable from plan point D meets the path: radially out from inside it, else the
    nearest point on it."""
    RX, RZ = road_rect()
    D = np.asarray(D, float)
    if not inside_road(D):
        q = np.array([np.clip(D[0], -RX, RX), np.clip(D[1], -RZ, RZ)])
        dx, dz = abs(abs(q[0]) - RX), abs(abs(q[1]) - RZ)
        if dx < dz:
            q[0] = np.sign(q[0]) * RX
        else:
            q[1] = np.sign(q[1]) * RZ
        return q
    d = D / (np.linalg.norm(D) + 1e-9) if np.linalg.norm(D) > 1 else np.array([1.0, 0.0])
    ts = [t for t in ((RX - D[0]) / d[0] if d[0] > 1e-9 else None, (-RX - D[0]) / d[0] if d[0] < -1e-9 else None,
                      (RZ - D[1]) / d[1] if d[1] > 1e-9 else None, (-RZ - D[1]) / d[1] if d[1] < -1e-9 else None)
          if t is not None and t >= 0]
    return D + d * min(ts)


def _face_road(P, front):
    RX, RZ = road_rect()
    d = -P.R[:, 1][[0, 2]]
    if abs(d[0]) > 0.5:
        return np.array([np.sign(d[0]) * RX, front[2]])
    return np.array([front[0], np.sign(d[1]) * RZ])


def ribbons(tiles, drops, under, info):
    """One ribbon per pad: down from its drop point (or, over the opening, outward under the bowl
    in its loops first) onto the ring plate, round the cable path, over the frame into the comb
    of its Hall sled; its PZ core on round the path to the piezo sled. [(pad, kind, polyline)]."""
    rows = info["rows"]
    C = _corners()
    y_road = RING_TOP + 1.0
    out = []
    for lane, t in enumerate(tiles):
        p = t["pad"]
        hs = [r for r in rows if r[4] == p and r[0].startswith("H")]
        ps = [r for r in rows if r[4] == p and r[0].startswith("P")][0]
        hsled, chs = hs[0][0], [r[3] for r in hs]
        mid = (chs[0] + chs[-1]) / 2
        Ph = info["place"][hsled]
        front = slot(info, hsled, mid, out=6.0, dz=4.0)
        goal = slot(info, hsled, mid, out=0.0, dz=2.0)
        dy = (lane % 6) * 0.9
        s = np.asarray(drops[p], float)
        D = s[[0, 2]]
        E = on_road(D)
        F = _face_road(Ph, front)
        P = [s]
        if inside_road(D):                        # outward under the bowl, in its loops
            n = max(2, int(np.linalg.norm(E - D) / 4.0))
            for k in range(1, n + 1):
                xz = D + (E - D) * k / n
                P.append(np.array([xz[0], under(*xz) - 2.5, xz[1]]))
            P.append(np.array([E[0], y_road + dy + 6.0, E[1]]))
        else:                                     # straight down, then across the plate to the path
            P.append(np.array([D[0], y_road + dy + 6.0, D[1]]))
            P.append(np.array([D[0], y_road + dy, D[1]]))
        for xz in _walk(C, E, F):
            P.append(np.array([xz[0], y_road + dy, xz[1]]))
        P += [front, goal]
        out.append((p, "ribbon_" + t["ring"], np.array(P)))
        Pp = info["place"][ps[0]]
        pf = slot(info, ps[0], ps[3], out=6.0, dz=2.0)
        pg = slot(info, ps[0], ps[3], out=0.0, dz=1.0)
        G = _face_road(Pp, pf)
        yz = y_road + 0.3 + (lane % 3) * 0.5
        Q = [np.array([F[0], yz, F[1]])]
        Q += [np.array([xz[0], yz, xz[1]]) for xz in _walk(C, F, G)[1:]]
        Q += [pf, pg]
        out.append((p, "pz", np.array(Q)))
    return out


def main():
    """Print files: ring quarters (plate face down), doors (flat face down), splice strips."""
    from make_tiles import to_trimesh
    od = os.path.join(HERE, "print", "bottom_plate")
    os.makedirs(od, exist_ok=True)
    clips = [clip(c, d) for c, d in clip_sites()]
    parts = ring_plate(clips) + door_parts() + strip_parts()
    for n, m in parts:
        q = m.warp_batch(lambda V: np.c_[V[:, 0], -V[:, 2], V[:, 1]])   # drum y up -> print z up
        bb = q.bounding_box()
        q = q.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]))
        bb = q.bounding_box()
        to_trimesh(q).export(os.path.join(od, f"{n}.3mf"))
        k = len(m.decompose())
        flag = "  TOO BIG FOR THE BED" if max(bb[3] - bb[0], bb[4] - bb[1]) > 256 else ""
        print(f"{n}: {bb[3] - bb[0]:.0f} x {bb[4] - bb[1]:.0f} x {bb[5] - bb[2]:.0f} mm, {m.volume() / 1000:.0f} cm3, {k} part(s){flag}")
    print(f"opening {2 * X:.0f} x {2 * Z:.0f} mm; {len(lip_thetas())} ring-to-lip bolts; "
          f"{sum(len(v) for v in door_screws().values())} door screws; {4 * len(joints())} strip bolts; {len(clips)} clips")


if __name__ == "__main__":
    main()
