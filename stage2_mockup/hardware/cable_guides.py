#!/usr/bin/env python3
"""Cable routes under the bowl, and the guide loops moulded on the bowl pieces' underside
(owner's idea, 5 Dec).

16 Dec (Hall era, bottom plate with doors, hub_deck.py): each pad's cable is a 10-way ribbon.
A pad whose wire hole is outside the bottom plate's opening drops straight down onto the ring
plate: no loops. One over the opening runs OUTWARD under the bowl, in loops, to just past the
opening's edge (hub_deck.on_road) and drops there. The text below describes the older routing
to a hub at the centre; the loop construction is unchanged apart from its size.

Every pad's cable (2 cores, SIG and GND) leaves through its 6 mm wire hole, drops just below
the bowl's common underside, and runs straight (in plan) to its mux box in the hub at the
centre. Along the way it threads through LOOPS on the underside of whichever bowl pieces it
passes, every LOOP_PITCH: a bridge on 2 legs, the opening sized for the cables through it
(loops of neighbouring routes within MERGE of each other become one wider loop).

The legs run along the owning piece's pad normal, so with the piece printed seat down they
stand straight up and the bridge spans flat: no supports.

make_tiles.py adds the loops to the bowl pieces (add()); make_view.py draws the cables along
the same routes (routes()).
"""
import numpy as np
from manifold3d import Manifold, OpType

UNDER = 2.0          # cable centre this far below the bowl's underside (inside the loops)
LOOP_PITCH = 50.0    # loop spacing along a route
FIRST = 20.0         # first loop this far from where the cable comes out
HUB_CLEAR = 0.0      # (was 60: the hub hung under the centre; now it is on the bottom plate)
MERGE = 7.0          # loops closer than this share one loop
RIB_W = 14.0         # opening width for flat 10-way ribbons (12.7 wide)
RIB_T = 1.2          # opening height per ribbon (0.9 thick), stacked
LEG = (2.5, 6.0)     # leg width across, loop length along the cable
BRIDGE_T = 2.0
EMBED = 3.0          # legs run this far up into the bowl piece

# hub (make_view.py): mux boxes, input wall at z = -MUX_W/2, channel k at x = -MUX_L/2 + 11.4 + 2.54 k
MUX_L, MUX_W = 61.0, 35.5
HUB_ORDER = ("inner", "central", "outer")


def channels(tiles):
    chan = {}
    for ring in HUB_ORDER:
        pads = sorted([t["pad"] for t in tiles if t["ring"] == ring], key=lambda p: int(p[1:]))
        for k, p in enumerate(pads):
            chan[p] = (k, ring)
    return chan


def frame(t):
    fr = t["frame"]
    return (np.asarray(fr["origin"], float), np.asarray(fr["e1"], float), np.asarray(fr["e2"], float),
            np.asarray(fr["n"], float))


def wire_hole(t, L):
    """The bowl wire hole's top centre (drum frame)."""
    import carrier as CR
    O, e1, e2, n = frame(t)
    a, b = L["to_pan"](L.get("cav_out_u", CR.CAV_OUT_U) + CR.WIRE_HOLE_R - 1.0, 0.0)
    return O + a * e1 + b * e2 + (-L["H"]) * n


def routes(tiles, plans, under):
    """pad -> dict(start=wire hole point, drop=point just below the underside, plan=(N, 2) x, z
    polyline to the hub goal, k, ring). under(x, z) is the bowl's underside y."""
    chan = channels(tiles)
    out = {}
    for t in tiles:
        p = t["pad"]
        k, ring = chan[p]
        L = plans[p]
        n = frame(t)[3]
        q = wire_hole(t, L)
        start = q.copy()
        for _ in range(400):                         # down the hole, along -n, until below the bowl
            if q[1] < float(under(np.array([q[0]]), np.array([q[2]]))[0]) - UNDER:
                break
            q = q - n * 0.5
        hole_x = -MUX_L / 2 + 11.4 + k * 2.54
        import hub_deck as HD
        s = q[[0, 2]]
        if HD.inside_road(s):                       # over the opening: outward to past its edge
            goal = HD.on_road(s)
            m = max(2, int(np.linalg.norm(goal - s) / 4.0))
            plan = s + (goal - s) * np.linspace(0, 1, m)[:, None]
        else:                                       # straight down onto the ring plate
            plan = np.array([s, s])
        out[p] = dict(start=start, drop=q, plan=plan, k=k, ring=ring, hole_x=hole_x)
    return out


def loop_sites(R):
    """Loop positions along every route: (x, z, direction (2,), [pads])."""
    sites = []
    for p, r in R.items():
        P = r["plan"]
        seg = np.diff(P, axis=0)
        s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
        for sv in np.arange(FIRST, s[-1], LOOP_PITCH):
            xz = np.array([np.interp(sv, s, P[:, 0]), np.interp(sv, s, P[:, 1])])
            if np.hypot(*xz) < HUB_CLEAR:
                break
            i = min(np.searchsorted(s, sv) - 1, len(seg) - 1)
            d = seg[max(i, 0)] / (np.linalg.norm(seg[max(i, 0)]) + 1e-12)
            for st in sites:                        # merge with a nearby loop
                if np.hypot(*(st[0] - xz)) < MERGE:
                    st[2].append(p)
                    break
            else:
                sites.append([xz, d, [p]])
    return sites


def loop_mesh(n_pairs, d_world, nrm, c):
    """One loop at c (on the underside), cable along d_world, legs along nrm (pointing down
    out of the bowl is -nrm)."""
    w_open = RIB_W                          # n_pairs: number of ribbons through this loop
    h_open = RIB_T * n_pairs + 1.5
    lw, ll = LEG
    # local: u along the cable, v across, w along nrm (up into the bowl)
    legs = [Manifold.cube((ll, lw, EMBED + h_open + BRIDGE_T), False).translate(
        (-ll / 2, sgn * (w_open / 2) + (0 if sgn > 0 else -lw), -(h_open + BRIDGE_T))) for sgn in (1, -1)]
    bridge = Manifold.cube((ll, w_open + 2 * lw, BRIDGE_T), False).translate((-ll / 2, -w_open / 2 - lw, -(h_open + BRIDGE_T)))
    m = Manifold.batch_boolean(legs + [bridge], OpType.Add)
    u = d_world - nrm * (d_world @ nrm)
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    M = np.c_[u, v, nrm]
    return m.warp_batch(lambda V: V @ M.T + c)


def build_loops(tiles, plans, under):
    """pad -> list of loop manifolds (drum frame) belonging to that pad's bowl piece."""
    import carrier as CR
    from shapely.geometry import Point
    cells = CR.plan_cells()
    tmap = {t["pad"]: t for t in tiles}
    R = routes(tiles, plans, under)
    own = {}
    n_sites = 0
    for xz, d, pads in loop_sites(R):
        owner = next((p for p, c in cells.items() if c.contains(Point(xz[0], -xz[1]))), None)
        if owner is None:
            continue
        nrm = frame(tmap[owner])[3]
        yu = float(under(np.array([xz[0]]), np.array([xz[1]]))[0])
        c = np.array([xz[0], yu, xz[1]])
        own.setdefault(owner, []).append(loop_mesh(len(pads), np.array([d[0], 0.0, d[1]]), nrm, c))
        n_sites += 1
    return own, n_sites


def add(car, tiles, plans, under):
    """Bowl pieces with their cable loops added."""
    own, n = build_loops(tiles, plans, under)
    added = 0
    for p, loops in own.items():
        m = car[p] + Manifold.batch_boolean(loops, OpType.Add)
        if len(m.decompose()) == 1:
            car[p] = m
            added += len(loops)
        else:                                       # a loop that doesn't reach its piece: skip them one by one
            for lp in loops:
                m2 = car[p] + lp
                if len(m2.decompose()) == 1:
                    car[p] = m2
                    added += 1
    print(f"  cable guides: {added} of {n} loops on the bowl pieces' underside")
    return car
