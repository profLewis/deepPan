"""A printing base for parts that print standing on a face (the handle halves).

The slicer's brim welded on and the squashed first layer closed the magnet holes and flared the
spigot the cap slides over. Instead the part's real face is lifted off the bed:

    raft   a pad wider than the part, stuck to the bed, so the tall half can't topple
    ribs   thin ribs on the raft, ending one layer (0.12 mm) below the part: the part's first layer
           bridges onto them, as on a slicer's breakaway support, and lifts off cleanly
    posts  a few small round posts with domed tops; only the top of each dome is fused into the part
           (a spot ~0.8 mm across), so the nozzle can't knock it off; snap them off, sand the nubs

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
POST = 1.2                         # posts: round, 1.2 mm, with a domed top
POST_IN = 0.15                     # how far the dome's apex pokes into the part: contact ~0.8 mm across
N_POSTS = 8


def footprint(part, z=0.05):
    return part.slice(z)


def ribs(fp):
    inner = fp.offset(-0.3, JoinType.Miter)
    xmin, ymin, xmax, ymax = inner.bounds()
    lines = [CrossSection.square((xmax - xmin + 2, RIB_W)).translate((xmin - 1, y - RIB_W / 2))
             for y in np.arange(ymin + RIB_W / 2, ymax, RIB_PITCH)]
    lines.append(CrossSection.square((RIB_W, ymax - ymin + 2)).translate((-RIB_W / 2, ymin - 1)))  # one spine
    return CrossSection.batch_boolean(lines, OpType.Add) ^ inner


def post_points(fp, n=N_POSTS):
    """n points spaced evenly round the outside of the footprint, set in from the edge."""
    ring = fp.offset(-(POST / 2 + 0.3), JoinType.Round)
    polys = sorted(ring.to_polygons(), key=lambda p: -abs(CrossSection([p]).area()))
    p = np.vstack([polys[0], polys[0][:1]])
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    out = []
    for t in np.linspace(0, s[-1], n, endpoint=False):
        i = np.searchsorted(s, t, side="right") - 1
        f = (t - s[i]) / seg[i]
        out.append(p[i] + f * (p[i + 1] - p[i]))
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
