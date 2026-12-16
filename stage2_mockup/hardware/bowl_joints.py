#!/usr/bin/env python3
"""How the bowl pieces join (owner, 5 Dec): pins to line them up, splice plates screwed across
each joint underneath to carry the load, and epoxy on the faces.

The bowl is a shallow dish held at its rim (the wall's ledge): a hit pushes the middle down and
pulls the joints open along the underside, so glue alone would peel in time. So, per joint
(two pieces whose plan cells share an edge):

  * PINS      PIN_N (1 on joints shorter than SHORT) 3 x 12 mm steel dowels, horizontal, across
              the joint face, PIN_UP above the underside: holes PIN_HOLE wide, PIN_DEPTH deep in
              each piece. They line the pieces up while the epoxy cures.
  * PLATES    one per PLATE_EVERY of joint: PLATE (across x along) printed plates, top face
              shaped to the bowl's underside, flat face PLATE_T below it, 2 M3 screws each side
              into heat-set inserts (INSERT) in the pieces. The joint's name is engraved in
              the flat face. They take the tension that would peel the glue, hold the joint while
              it cures, and can be undone from below.
  * EPOXY     on the joint faces as well (stiffness, no rattle).

Plates and pins keep clear of the wire holes, the cable loops, the wall-ledge screws and the hub.
Everything is along the local underside normal, so the inserts are square to the surface.
"""
import os

import numpy as np
from manifold3d import Manifold, OpType
from shapely.geometry import LineString, Point

PIN_D, PIN_L = 3.0, 12.0
PIN_HOLE, PIN_DEPTH = 3.2, 6.5
PIN_UP = 3.0               # pin axis above the underside (pieces are >= 6 thick at a joint)
PIN_N, SHORT = 2, 40.0
PLATE = (36.0, 24.0)       # across the joint x along it
PLATE_T = 4.0
PLATE_EVERY = 60.0
SCREW_AC, SCREW_AL = 10.0, 6.0    # screw offsets: across (each side of the joint), along
CLEAR = 3.4
INSERT = (4.0, 5.0)        # M3 heat-set insert hole: diameter, depth
KEEP = 9.0                 # plan clearance from wire holes, loops, ledge screws
HUB_R = 0.0                # (was 42 for the hub under the centre; it is on the bottom plate now)
SHORT_PLATE = 16.0         # joints at least this long get a plate (screws +-SCREW_AL along stay on it)
STEEP = 1.5                # a plate only where the underside under it nowhere slopes more than this
                           # (16 Dec: the underside steps ~15 mm at r ~118; 4 plates there were
                           # stretched up the step, one to 136 mm)


def joints(cells):
    """(p, q, LineString in drum plan x, z) for every pair of pieces sharing an edge."""
    out = []
    names = sorted(cells)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            a, b = cells[p], cells[q]
            if not a.buffer(0.5).intersects(b):
                continue
            seam = a.boundary.intersection(b.buffer(0.6))
            lines = [g for g in getattr(seam, "geoms", [seam]) if g.geom_type == "LineString" and g.length > 8]
            for ln in lines:                    # plan cells are (x, -z): flip to (x, z)
                out.append((p, q, LineString([(x, -y) for x, y in ln.coords])))
    return out


def normal_at(under, x, z, e=1.0):
    gx = (under(np.array([x + e]), np.array([z])) - under(np.array([x - e]), np.array([z])))[0] / (2 * e)
    gz = (under(np.array([x]), np.array([z + e])) - under(np.array([x]), np.array([z - e])))[0] / (2 * e)
    n = np.array([-gx, 1.0, -gz])          # up, out of the underside into the bowl
    return n / np.linalg.norm(n)


def local_axes(d_plan, n):
    """u across the joint, v along it, n up into the bowl (all unit, drum frame)."""
    v = np.array([d_plan[0], 0.0, d_plan[1]])
    v = v - n * (v @ n); v /= np.linalg.norm(v)
    u = np.cross(v, n)
    return u, v, n


def plate_mesh(c, u, v, n, under, label):
    W, Lp = PLATE
    m = Manifold.cube((W, Lp, PLATE_T + 2.0), True).translate((0, 0, -(PLATE_T + 2.0) / 2)).refine_to_length(2.0)
    M = np.c_[u, v, n]

    def warp(V):
        P = V @ M.T + c                                  # world, before shaping
        top = V[:, 2] > -1.0
        out = V.copy()
        yu = under(P[top, 0], P[top, 2])
        out[top, 2] = (yu - P[top, 1]) / n[1]            # top face onto the underside
        out[~top, 2] = -PLATE_T
        return out @ M.T + c
    m = m.warp_batch(warp)
    for su in (-1, 1):
        for sv in (-1, 1):
            q = c + su * SCREW_AC * u + sv * SCREW_AL * v
            m = m - Manifold.cylinder(PLATE_T + 20.0, CLEAR / 2, CLEAR / 2, 20).warp_batch(
                lambda V, q=q: V @ np.c_[u, v, n].T + q - n * (PLATE_T + 10.0))
    return m


def insert_holes(c, u, v, n):
    cut = []
    for su in (-1, 1):
        for sv in (-1, 1):
            q = c + su * SCREW_AC * u + sv * SCREW_AL * v
            cut.append(Manifold.cylinder(INSERT[1] + 0.5, INSERT[0] / 2, INSERT[0] / 2, 20).warp_batch(
                lambda V, q=q: V @ np.c_[u, v, n].T + q - n * 0.5))
    return cut


def pin_hole(c, u, v, n):
    """Pin across the joint (along u), PIN_UP above the underside at c."""
    q = c + n * PIN_UP
    cyl = Manifold.cylinder(2 * PIN_DEPTH, PIN_HOLE / 2, PIN_HOLE / 2, 20).translate((0, 0, -PIN_DEPTH))
    M = np.c_[v, n, u]                                   # cylinder z -> u
    hole = cyl.warp_batch(lambda V: V @ M.T + q)
    pin = Manifold.cylinder(PIN_L, PIN_D / 2, PIN_D / 2, 16).translate((0, 0, -PIN_L / 2)).warp_batch(lambda V: V @ M.T + q)
    return hole, pin


def text_plate_label(m, c, u, v, n, label):
    from make_tiles import text_cs, slab
    t = slab(text_cs(label, 4.0, (0, 0), mirror=True), -1.0, 0.5)   # engraved 0.5 into the flat face
    return m - t.warp_batch(lambda V: V @ np.c_[u, v, n].T + c - n * PLATE_T)


def build(car, cells, under, avoid_xz):
    """Pins, plates and the holes for them. Returns (car, plates [(name, mesh)], pins [mesh])."""
    avoid = np.asarray(avoid_xz, float).reshape(-1, 2)
    plates, pins, cuts = [], [], {p: [] for p in car}

    def clear(xz):
        if np.hypot(*xz) < HUB_R:
            return False
        return not len(avoid) or np.min(np.hypot(*(avoid - xz).T)) > KEEP

    g = np.linspace(-1, 1, 9)
    GU, GV = [a.ravel() for a in np.meshgrid(g, g)]

    def flat(xz):
        """No step in the underside under a plate's footprint (any orientation: a square round it).
        Curved is fine (the plate's top is shaped to it); a cliff is not."""
        rad = np.hypot(*PLATE) / 2 + 1.0
        Y = under(xz[0] + rad * GU, xz[1] + rad * GV).reshape(9, 9)
        h = 2 * rad / 8
        return max(np.abs(np.diff(Y, axis=0)).max(), np.abs(np.diff(Y, axis=1)).max()) / h < STEEP

    def sites(ln, n, margin, ok=clear, shifts=(0, 6, -6, 12, -12, 18, -18)):
        """n positions along the joint, shifted along it if a spot is blocked."""
        L = ln.length
        out = []
        for k in range(n):
            s0 = L * (k + 1) / (n + 1)
            for ds in shifts:
                s = s0 + ds
                if margin <= s <= L - margin:
                    pt = np.array(ln.interpolate(s).coords[0])
                    if ok(pt) and all(np.hypot(*(pt - o)) > 14 for o in out):
                        out.append(pt)
                        break
        return out

    n_j = 0
    short = []
    placed = []                                    # plan footprints of the plates so far (16 Dec: plates
                                                   # on 2 joints meeting at a corner overlapped)
    from shapely.geometry import Polygon as _Poly

    def footprint(xz, d):
        d = np.asarray(d, float) / np.linalg.norm(d)
        nn = np.array([-d[1], d[0]])
        W, Lp = PLATE[0] / 2, PLATE[1] / 2          # across, along
        return _Poly([tuple(xz + sa * W * nn + sb * Lp * d) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    plate_shifts = tuple(s for k in range(0, 61, 6) for s in ((k, -k) if k else (0,)))
    for p, q, ln in joints(cells):
        n_j += 1
        L = ln.length
        # 16 Dec: a joint shorter than a plate (where 3 pieces meet) still gets one plate, centred,
        # if its screws (+-SCREW_AL along it) stay on the joint; under SHORT_PLATE: pins + epoxy
        pm = PLATE[1] / 2 + 2 if L >= PLATE[1] + 4 else (L / 2 - 0.5 if L >= SHORT_PLATE else None)
        jd = np.array(ln.coords[-1]) - np.array(ln.coords[0])
        plate_ok = lambda xz, jd=jd: (clear(xz) and flat(xz)
                                      and all(footprint(xz, jd).distance(f) > 2.0 for f in placed))
        todo = ([("plate", max(1, int(round(L / PLATE_EVERY))), pm)] if pm is not None else []) \
            + [("pin", 1 if L < SHORT else PIN_N, 6.0)]
        for kind, count, margin in todo:
            at = (sites(ln, count, margin, plate_ok, plate_shifts) if kind == "plate"
                  else sites(ln, count, margin))
            if kind == "plate" and len(at) < count:
                short.append(f"{p}-{q}")
            if kind == "plate":
                placed += [footprint(xz, jd) for xz in at]
            for i, xz in enumerate(at):
                s = ln.project(Point(*xz))
                a = np.array(ln.interpolate(max(0, s - 2)).coords[0]); b = np.array(ln.interpolate(min(L, s + 2)).coords[0])
                d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
                yu = float(under(np.array([xz[0]]), np.array([xz[1]]))[0])
                c = np.array([xz[0], yu, xz[1]])
                u, v, n = local_axes(d, normal_at(under, *xz))
                if kind == "plate":
                    name = f"{p}-{q}" + (f"{i + 1}" if count > 1 else "")
                    m = plate_mesh(c, u, v, n, under, name)
                    m = text_plate_label(m, c, u, v, n, name)
                    plates.append((name, m))
                    for h in insert_holes(c, u, v, n):
                        cuts[p].append(h); cuts[q].append(h)
                else:
                    hole, pin = pin_hole(c, u, v, n)
                    cuts[p].append(hole); cuts[q].append(hole)
                    pins.append(pin)
    for p, cs in cuts.items():
        if cs:
            car[p] = car[p] - Manifold.batch_boolean(cs, OpType.Add)
    print(f"  bowl joints: {n_j} joints, {len(plates)} splice plates ({4 * len(plates)} M3 screws + inserts), "
          f"{len(pins)} pins 3 x 12 mm")
    if short:
        print(f"  joints >= SHORT_PLATE long with fewer plates than their length calls for (no spot clear of wire holes, loops, ledge screws, slopes, other plates): {', '.join(short)}")
    return car, plates, pins


def export(plates, out_dir):
    """Each plate flat face down, laid out on beds of 240 x 240, one 3MF per bed."""
    from make_tiles import to_trimesh
    import trimesh
    os.makedirs(out_dir, exist_ok=True)
    beds, cur, x, y, rowh = [], [], 5.0, 5.0, 0.0
    for name, m in plates:
        mt = to_trimesh(m)
        # flat face down: the face with the most area pointing one way
        nrm = mt.face_normals; ar = mt.area_faces
        k = np.argmax([ar[(nrm @ d) > 0.999].sum() for d in nrm[np.argsort(-ar)[:20]]])
        down = nrm[np.argsort(-ar)[:20]][k]
        R = trimesh.geometry.align_vectors(down, [0, 0, -1])
        mt.apply_transform(R)
        mt.apply_translation(-mt.bounds[0])
        w, h = mt.extents[:2]
        if x + w > 235:
            x, y, rowh = 5.0, y + rowh + 4.0, 0.0
        if y + h > 235:
            beds.append(cur); cur, x, y, rowh = [], 5.0, 5.0, 0.0
        mt.apply_translation((x, y, 0)); x += w + 4.0; rowh = max(rowh, h)
        cur.append(mt)
    if cur:
        beds.append(cur)
    for i, b in enumerate(beds):
        trimesh.util.concatenate(b).export(os.path.join(out_dir, f"splice_plates_{i + 1}.3mf"))
    return len(beds)
