#!/usr/bin/env python3
"""Hall-era hub (16 Dec 2026): where the 10 mux sleds and the hub sled go in the drum.

The bowl's underside sits at y = -54 .. -65 out to r = 150 mm, and the wall's bottom edge is at
y = -116 (no bottom plate). So a flat printed DECK hangs under the bowl's centre on 6 printed
standoffs (M3 screws up into heat-set inserts in the bowl pieces' underside):

  * the HUB SLED (Pico 2, regulators, 5 V in, bus card) sits in the middle row's centre;
  * the 10 MUX SLEDS sit round it in a 4 x 3 grid, open side up, each with its COMB (pad wires)
    facing outward, towards the pads it reads (assigned by direction, below);
  * every pad's 10-way RIBBON drops through the bowl's wire hole, runs OUTWARD along the
    underside (in the bowl's loops) to a cable path round the deck's edge, along it to the front of
    its Hall sled, and ends on the comb: H0-H4 there; its PZ core carries on round the path to its
    ring's piezo sled. Nothing crosses the deck at sled level.
  * the deck unscrews from the standoffs and drops down for service; it is 2 halves (the whole
    is wider than the P1S bed), joined by the standoffs.

Used by make_view.py (electronics()). All in the drum frame: y up, x and z across.
"""
import json
import os
import sys

import numpy as np
from manifold3d import Manifold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mux_sled as MS  # noqa: E402

GAP = 14.0          # between sled cells: standoffs and cable runs
CLEAR = 8.0         # sled tops this far below the lowest bowl underside over the deck (inner ribbons pass over)
ROAD = 9.0          # cable path round the deck, this far outside its edge
DECK_T = 3.0        # deck thickness
DECK_MARGIN = 6.0   # deck beyond the outer cells
POST_R = 5.0        # standoff radius
RIBBON_R = 1.6      # drawn as a round bundle (a real 10-way 1.27 mm ribbon is 12.7 x 0.9)


def mesh_of(m):
    g = m.to_mesh()
    return np.asarray(g.vert_properties)[:, :3].astype(float), np.asarray(g.tri_verts).astype(np.int64)


def pad_dirs(tiles):
    """Unit plan direction (x, z) of each pad's centre."""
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
    """A sled in the drum: local (x, y, z) with the comb on the y = 0 face (outside it, the tie
    bar) and z up -> drum, centre at (cx, top_y, cz), comb facing plan direction d."""

    def __init__(self, m, c, d, floor_y):
        lo, hi = np.asarray(m.bounding_box()).reshape(2, 3)
        self.mid = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        b = -np.array([d[0], 0.0, d[1]])          # local +y (back) -> inward
        up = np.array([0.0, 1.0, 0.0])
        a = np.cross(b, up)                        # local +x, right-handed (a x b = up)
        self.R = np.stack([a, b, up], axis=1)      # columns: images of local x, y, z
        self.T = np.array([c[0], floor_y, c[1]])

    def world(self, P):
        P = np.atleast_2d(np.asarray(P, float)) - self.mid
        return P @ self.R.T + self.T


def layout(tiles, under):
    """Returns (pieces, info): pieces is a list of (kind, V, F) in the drum frame; info has each
    sled's Placed, the deck's y, the comb slot points."""
    from scipy.optimize import linear_sum_assignment
    sleds, rows, groups = built_sleds()
    hub = MS.hub_sled()
    s_lo, s_hi = np.asarray(sleds["P-O"].bounding_box()).reshape(2, 3)
    sw, sd, sh = s_hi - s_lo                     # width (with ears), depth (with tie bar), height
    h_lo, h_hi = np.asarray(hub.bounding_box()).reshape(2, 3)
    cw, cd = sw + GAP, max(sd, h_hi[1] - h_lo[1]) + GAP
    cells = []                                   # (centre x, z), outward direction
    for i in range(4):
        x = (i - 1.5) * cw
        cells.append(((x, cd), (0.0, 1.0)))
        cells.append(((x, -cd), (0.0, -1.0)))
    cells.append(((-1.5 * cw, 0.0), (-1.0, 0.0)))
    cells.append(((1.5 * cw, 0.0), (1.0, 0.0)))
    # assign sleds to cells: each Hall sled faces its pads (piezo sleds take what is left)
    dirs = pad_dirs(tiles)
    names = [s[0] for s in MS.SLEDS]
    want = []
    for n in names:
        v = np.sum([dirs[p] for p in groups[n]], axis=0)
        want.append(v / len(groups[n]))
    C = np.array([[-np.dot(w, np.array(c[0]) / np.linalg.norm(c[0])) for c in cells] for w in want])
    ri, ci = linear_sum_assignment(C)
    where = {names[r]: cells[c] for r, c in zip(ri, ci)}
    # deck height: under the lowest bowl underside over the deck's footprint
    X = 2 * cw + DECK_MARGIN
    Z = 1.5 * cd + DECK_MARGIN
    g = np.array([(x, z) for x in np.linspace(-X, X, 25) for z in np.linspace(-Z, Z, 17)])
    low = min(under(x, z) for x, z in g)
    floor_y = low - CLEAR - sh
    deck_top = floor_y
    pieces = []
    for half in (-1, 1):                          # 2 halves, 0.6 mm apart at x = 0
        x0, x1 = (-X, -0.3) if half < 0 else (0.3, X)
        m = Manifold.cube((x1 - x0, DECK_T, 2 * Z)).translate((x0, deck_top - DECK_T, -Z))
        pieces.append(("deck", *mesh_of(m)))
    info = {"place": {}, "deck_y": deck_top, "floor_y": floor_y, "sh": sh}
    for n in names:
        (cx, cz), d = where[n]
        P = Placed(sleds[n], (cx, cz), d, floor_y)
        info["place"][n] = P
        V, F = mesh_of(sleds[n])
        pieces.append(("sled_h" if n.startswith("H") else "sled_p", P.world(V), F))
        # the card and the mux board on it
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
    # standoffs: in the gaps between rows, at the column boundaries
    posts = [(x, z) for x in (-cw, 0.0, cw) for z in (-cd / 2, cd / 2)]
    for (x, z) in posts:
        top = under(x, z)
        m = Manifold.cylinder(top - deck_top, POST_R, POST_R, 24).rotate((-90, 0, 0)).translate((x, deck_top, z))
        pieces.append(("post", *mesh_of(m)))
        m = Manifold.cylinder(top - deck_top + DECK_T + 4, 1.5, 1.5, 12).rotate((-90, 0, 0)).translate((x, deck_top - DECK_T - 1, z))
        pieces.append(("bolt", *mesh_of(m)))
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


def _road(info):
    RX, RZ = info["X"] + ROAD, info["Z"] + ROAD
    C = np.array([(RX, RZ), (-RX, RZ), (-RX, -RZ), (RX, -RZ)])
    return C


def _s_of(C, p):
    """Distance along the closed path C to point p (on it)."""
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


def _on_road(C, p, d=None):
    """Where p meets the path: along direction d if given (from inside), else the nearest point."""
    RX, RZ = C[0]
    if d is None:
        return np.array([np.clip(p[0], -RX, RX), np.clip(p[1], -RZ, RZ)]) if (abs(p[0]) > RX or abs(p[1]) > RZ) \
            else _on_road(C, p, p / (np.linalg.norm(p) + 1e-9) if np.linalg.norm(p) > 1 else np.array([1.0, 0.0]))
    ts = [t for t in ((RX - p[0]) / d[0] if d[0] > 1e-9 else None, (-RX - p[0]) / d[0] if d[0] < -1e-9 else None,
                      (RZ - p[1]) / d[1] if d[1] > 1e-9 else None, (-RZ - p[1]) / d[1] if d[1] < -1e-9 else None)
          if t is not None and t >= 0]
    return p + d * min(ts)


def _face_road(C, P, front):
    """The path point straight out from a comb (sled facing axis-aligned)."""
    RX, RZ = C[0]
    d = -P.R[:, 1][[0, 2]]
    if abs(d[0]) > 0.5:
        return np.array([np.sign(d[0]) * RX, front[2]])
    return np.array([front[0], np.sign(d[1]) * RZ])


def ribbons(tiles, drops, under, info):
    """One ribbon per pad: drop point -> outward under the bowl to the cable path round the deck
    -> along it -> into the comb of its Hall sled; its PZ core on round the path to the piezo
    sled. Returns [(pad, kind, polyline)]."""
    rows = info["rows"]
    C = _road(info)
    floor = info["floor_y"]
    y_road = floor + 10.0                       # level with the combs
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
        dy = (lane % 5) * 1.0
        s = np.asarray(drops[p], float)
        D = s[[0, 2]]
        E = _on_road(C, D)
        F = _face_road(C, Ph, front)
        P = [s]
        n = max(2, int(np.linalg.norm(E - D) / 4.0))
        for k in range(1, n + 1):                # along the bowl's underside, in its loops
            xz = D + (E - D) * k / n
            P.append(np.array([xz[0], under(*xz) - 2.5, xz[1]]))
        for xz in _walk(C, E, F):                # down to the path, round it
            P.append(np.array([xz[0], y_road + dy, xz[1]]))
        P += [front, goal]
        out.append((p, "ribbon_" + t["ring"], np.array(P)))
        # PZ core: from its Hall sled's front, round the path (below the ribbons) to the piezo sled
        Pp = info["place"][ps[0]]
        pf = slot(info, ps[0], ps[3], out=6.0, dz=2.0)
        pg = slot(info, ps[0], ps[3], out=0.0, dz=1.0)
        G = _face_road(C, Pp, pf)
        yz = y_road - 3.0 - (lane % 3) * 0.8
        Q = [np.array([F[0], yz, F[1]])]
        Q += [np.array([xz[0], yz, xz[1]]) for xz in _walk(C, F, G)[1:]]
        Q += [pf, pg]
        out.append((p, "pz", np.array(Q)))
    return out
