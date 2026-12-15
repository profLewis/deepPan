"""A printing base for parts that print standing on a face (the handle halves).

The slicer's brim welded on and the squashed first layer closed the magnet holes and flared the
spigot the cap slides over. Instead the part's real face is lifted off the bed:

    raft   a pad wider than the part, stuck to the bed, so the tall half can't topple
    ribs   thin ribs on the raft, ending one layer (0.12 mm) below the part: the part's first layer
           bridges onto them, as on a slicer's breakaway support, and lifts off cleanly
    posts  a few small round posts with domed tops; only the top of each dome is fused into the part
           (a spot ~0.7 mm across), so the nozzle can't knock it off; snap them off, sand the nubs

Heights line up with Bambu's 0.12 mm process (0.2 mm first layer, then 0.12 mm): each solid ends
0.02 mm inside a layer boundary, so the gap is exactly one empty layer.
"""
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

L0, LH = 0.2, 0.12                 # first layer, layer height
RAFT_LAYERS, RIB_LAYERS = 7, 8     # raft 0.92 mm; ribs up to 1.88 mm
RAFT_TOP = L0 + (RAFT_LAYERS - 1) * LH
RIB_TOP = RAFT_TOP + RIB_LAYERS * LH
LIFT = RIB_TOP + LH + 0.02         # the part's real face: one empty layer above the ribs
RAFT_MARGIN = 4.0                  # raft beyond the part's footprint
RIB_W, RIB_PITCH = 0.5, 1.5        # ribs: one line wide
POST = 1.0                         # posts: round, 1.0 mm, with a domed top
POST_IN = 0.15                     # how far the dome's apex pokes into the part: contact ~0.7 mm across
N_POSTS = 14


def footprint(part, z=0.05):
    return part.slice(z)


def ribs(fp):
    inner = fp.offset(-0.3, JoinType.Miter)
    xmin, ymin, xmax, ymax = inner.bounds()
    lines = [CrossSection.square((xmax - xmin + 2, RIB_W)).translate((xmin - 1, y - RIB_W / 2))
             for y in np.arange(ymin + RIB_W / 2, ymax, RIB_PITCH)]
    lines.append(CrossSection.square((RIB_W, ymax - ymin + 2)).translate((-RIB_W / 2, ymin - 1)))  # one spine
    return CrossSection.batch_boolean(lines, OpType.Add) ^ inner


def post_points(fp, n=N_POSTS, min_gap=1.4):
    """Up to n points on the face, set in from its edges, spread out: farthest-point picks from
    points every 0.2 mm round every edge (outer and holes), at least min_gap apart."""
    ring = fp.offset(-(POST / 2 + 0.15), JoinType.Round)
    cand = []
    for poly in ring.to_polygons():
        p = np.vstack([poly, poly[:1]])
        for a, b in zip(p[:-1], p[1:]):
            k = max(1, int(np.hypot(*(b - a)) / 0.2))
            cand += [a + (b - a) * t for t in np.arange(k) / k]
    cand = np.array(cand)
    out = [cand[np.argmin(cand[:, 1])]]                 # start at the lowest point
    d = np.hypot(*(cand - out[0]).T)
    while len(out) < n and d.max() >= min_gap:
        out.append(cand[np.argmax(d)])
        d = np.minimum(d, np.hypot(*(cand - out[-1]).T))
    return out


def with_base(part):
    """The part lifted by LIFT, standing on its raft, ribs and posts (one object, two shells)."""
    fp = footprint(part)
    raft = CrossSection.batch_hull([fp]).offset(RAFT_MARGIN, JoinType.Round).extrude(RAFT_TOP)
    rib = ribs(fp).extrude(RIB_TOP - RAFT_TOP + 0.01).translate((0, 0, RAFT_TOP - 0.01))
    r = POST / 2
    zc = LIFT + POST_IN - r                       # dome centre: apex POST_IN above the part's face
    one = (Manifold.cylinder(zc - RAFT_TOP + 0.01, r, r, 32).translate((0, 0, RAFT_TOP - 0.01))
           + Manifold.sphere(r, 32).translate((0, 0, zc)))
    posts = [one.translate((x, y, 0)) for x, y in post_points(fp)]
    base = Manifold.batch_boolean([raft, rib] + posts, OpType.Add)
    return part.translate((0, 0, LIFT)) + base


# ---------------------------------------------------------------- v12: standing on a thin end
RING_POST, RING_POST_IN, RING_GAP = 1.2, 0.12, 1.8   # dome contact ~0.7 mm across, fits a 0.85 wall
RING_RAFT_MARGIN = 5.0


def ring_post_points(fp, min_gap=RING_GAP, n=40):
    """Post centres along the middle of a thin footprint: grid points at least 0.3 mm inside it,
    spread by farthest-point picking."""
    core = fp.offset(-0.3, JoinType.Round)
    xmin, ymin, xmax, ymax = core.bounds()
    g = np.array([(x, y) for x in np.arange(xmin, xmax + 0.05, 0.1) for y in np.arange(ymin, ymax + 0.05, 0.1)])
    inside = np.array([core.contains((float(x), float(y))) if hasattr(core, "contains") else
                       (CrossSection.square((0.02, 0.02)).translate((x - 0.01, y - 0.01)) - core).area() < 1e-6
                       for x, y in g])
    cand = g[inside]
    out = [cand[np.argmin(cand[:, 1])]]
    d = np.hypot(*(cand - out[0]).T)
    while len(out) < n and d.max() >= min_gap:
        out.append(cand[np.argmax(d)])
        d = np.minimum(d, np.hypot(*(cand - out[-1]).T))
    return out


def with_ring_base(part):
    """A part already standing on a thin face at z = 0 (e.g. the collar's half ring), lifted onto
    a raft, a seat that follows its face and stops one empty layer below it, and domed posts
    whose tips are fused into the face."""
    fp = footprint(part)
    raft = CrossSection.batch_hull([fp]).offset(RING_RAFT_MARGIN, JoinType.Round).extrude(RAFT_TOP)
    seat = fp.offset(-0.1, JoinType.Round).extrude(RIB_TOP - RAFT_TOP + 0.01).translate((0, 0, RAFT_TOP - 0.01))
    r = RING_POST / 2
    zc = LIFT + RING_POST_IN - r
    one = (Manifold.cylinder(zc - RAFT_TOP + 0.01, r, r, 32).translate((0, 0, RAFT_TOP - 0.01))
           + Manifold.sphere(r, 32).translate((0, 0, zc)))
    posts = [one.translate((float(x), float(y), 0)) for x, y in ring_post_points(fp)]
    base = Manifold.batch_boolean([raft, seat] + posts, OpType.Add)
    return part.translate((0, 0, LIFT)) + base
