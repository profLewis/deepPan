#!/usr/bin/env python3
"""Stage 2 assembly check: every tile and skin placed in the drum frame.

Called by make_tiles.py after it builds the parts from tiles3d.json; it needs each pad's
tile and skin in the pad's own frame (tile: z = 0 underside, z = H skin face; skin: z = 0
flat underside). A pad frame point (a, b, h) is at origin + a e1 + b e2 + h n.

  * Clash check: every pair of pads whose boxes overlap, intersection volume and the
    smallest gap between them (pads must never touch).
  * renders/assembly_view.png   oblique view of the playing surface and the tiles under it
  * renders/assembly_section.png two radial sections through the pan axis (real meshes),
                                with the scanned surface for reference
  * print/assembly/assembly.glb all parts, coloured, to turn round in a viewer (not for printing)
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import Delaunay
from shapely import contains_xy
from shapely.geometry import Polygon
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
RINGC = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
TILE_C = "#b8a98a"
KIND_C = {"tile": "#b8a98a", "tpu": "#7a5ea8", "carrier": "#6b7280", "top": "#9b7fd0"}


def frame(t):
    return tuple(np.asarray(t["frame"][k], float) for k in ("origin", "e1", "e2", "n"))


def placer(t, dz=0.0):
    O, e1, e2, n = frame(t)
    return lambda V: O + V[:, :1] * e1 + V[:, 1:2] * e2 + (V[:, 2:3] + dz) * n


def place(m, t, dz=0.0):
    f = placer(t, dz)
    return m.warp_batch(lambda V: f(V))


def tm(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)


def clash_check(tiles, world):
    """Intersection volume and minimum gap for every pair of pads with overlapping boxes."""
    pads = list(world)
    boxes = {p: np.array(world[p].bounding_box()).reshape(2, 3) for p in pads}
    rows, worst = [], None
    for i, p in enumerate(pads):
        for q in pads[i + 1:]:
            a, b = boxes[p], boxes[q]
            if (a[0] > b[1] + 3).any() or (b[0] > a[1] + 3).any():
                continue
            vol = (world[p] ^ world[q]).volume()
            try:
                gap = world[p].min_gap(world[q], 5.0)
            except AttributeError:          # older manifold3d: no min_gap
                gap = float("nan")
            rows.append((p, q, vol, gap))
            if worst is None or gap < worst[3]:
                worst = (p, q, vol, gap)
    return rows, worst


def coarse_surface(t, surf, step=4.0):
    """Triangles of the skin top (world) and the side walls of skin and tile, for the oblique view."""
    from surface_cells import height_on_normal
    cell = Polygon(t["polygon"])
    ring = np.asarray(cell.exterior.coords)
    bnd = []
    for p, q in zip(ring[:-1], ring[1:]):
        k = max(1, int(np.ceil(np.hypot(*(q - p)) / step)))
        bnd += [p + (q - p) * i / k for i in range(k)]
    bnd = np.array(bnd)
    x0, y0, x1, y1 = cell.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    G = np.c_[gx.ravel(), gy.ravel()]
    G = G[contains_xy(cell.buffer(-step / 2), G[:, 0], G[:, 1])]
    P = np.vstack([bnd, G])
    tri = Delaunay(P).simplices
    c = P[tri].mean(1)
    tri = tri[contains_xy(cell, c[:, 0], c[:, 1])]
    h = height_on_normal(surf, t["frame"], P[:, 0], P[:, 1])
    h = np.where(np.isnan(h), 3.0, h)
    f = placer(t)
    top = f(np.c_[P, h])
    return top[tri], f, bnd, h[:len(bnd)]


def lit(tris, col, light=(-0.4, -0.6, 0.7)):
    """Per-triangle colours, Lambert-shaded from the face normals (plot coordinates)."""
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    nrm *= np.sign(nrm[:, 2:3] + 1e-9)                   # face up
    k = 0.45 + 0.55 * np.clip(nrm @ (np.asarray(light) / np.linalg.norm(light)), 0, 1)
    return np.c_[np.outer(k, matplotlib.colors.to_rgb(col)), np.ones(len(k))]


def render_view(tiles, H, surf, path):
    fig = plt.figure(figsize=(13, 9.5))
    views = [(32, -90, "From the player's side (O0 nearest)"), (14, -40, "Low, from the O1-O2 side")]
    for k, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for t in tiles:
            tris, f, bnd, hb = coarse_surface(t, surf)
            # drum frame is y up: plot (x, -z, y) so the view is right-handed with z up
            sw = lambda P: P[..., [0, 2, 1]] * np.array([1, -1, 1])
            ax.add_collection3d(Poly3DCollection(sw(tris), facecolors=lit(sw(tris), RINGC[t["ring"]]), edgecolors="none"))
            nb = len(bnd)
            nxt = np.roll(np.arange(nb), -1)
            hz = -H[t["pad"]]
            ztop, z0, zbot = hb, np.zeros(nb), np.full(nb, hz)
            walls = []
            for lo, hi, col in ((z0, ztop, RINGC[t["ring"]]), (zbot, z0, TILE_C)):
                A = f(np.c_[bnd, lo]); B = f(np.c_[bnd, hi])
                q = np.stack([A, A[nxt], B[nxt], B], 1)
                ax.add_collection3d(Poly3DCollection(sw(q), fc=col, ec="none", alpha=0.9 if col == TILE_C else 0.6))
        ax.set_xlim(-250, 250); ax.set_ylim(-250, 250); ax.set_zlim(-120, 130)
        ax.set_box_aspect((1, 1, 0.5))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title, fontsize=10)
    fig.suptitle("Stage 2 pads in place: skins (ring colours) on their flat tiles (tan), each pad on its own plane, "
                 "2 mm apart.\nThe frame, wall and bottom (P5) aren't drawn yet.", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_sections(tiles, worldparts, surf, path):
    """Vertical sections through the pan axis, along the O0-O6 and O3-O9 directions."""
    tmap = {t["pad"]: t for t in tiles}
    fig, axs = plt.subplots(2, 1, figsize=(16, 9.5))
    for ax, (pa, pb) in zip(axs, (("O0", "O6"), ("O3", "O9"))):
        O = np.asarray(tmap[pa]["frame"]["origin"])
        d = np.array([O[0], 0, O[2]])
        d /= np.linalg.norm(d)
        nrm = np.cross(d, [0, 1, 0])
        for pad, kinds in worldparts.items():
            for kind, mesh in kinds.items():
                sec = mesh.section(plane_origin=[0, 0, 0], plane_normal=nrm)
                if sec is None:
                    continue
                for poly in sec.discrete:
                    r = poly @ d
                    col = KIND_C.get(kind, RINGC[tmap[pad]["ring"]])
                    ax.fill(r, poly[:, 1], fc=col, ec="#333", lw=0.3, alpha=0.9)
        rr = np.linspace(-238, 238, 953)
        P = np.outer(rr, d)
        ax.plot(rr, surf.y(P[:, 0], P[:, 2]), color="k", lw=0.6, ls="--", label="scanned playing surface")
        ax.set_aspect("equal")
        ax.set_xlim(-245, 245)
        ax.grid(alpha=0.25)
        ax.set_xlabel(f"mm along {pb} (left) to {pa} (right), through the pan axis")
        ax.set_ylabel("height y (mm)")
        ax.legend(loc="upper center", fontsize=8)
    fig.suptitle("Radial sections, real part meshes. Skins in ring colours, tiles tan. "
                 "Each skin's top should lie on the dashed scan line.", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def top_view_check(worldparts, surf, step=2.0, R=236.0):
    """Look straight down on the whole pan every `step` mm: what is on top at each point (TPU top,
    groove fill, bare skin, tile, bowl, nothing) and how far its top is from the scanned playing
    surface. A good fit: only TPU top and groove fill, all within a few tenths of the surface."""
    kinds, meshes = [], []
    for pad, kk in worldparts.items():
        for kind, m in kk.items():
            kinds.append((pad, kind))
            meshes.append(m)
    big = trimesh.util.concatenate(meshes)
    owner = np.concatenate([np.full(len(m.faces), i) for i, m in enumerate(meshes)])
    g = np.arange(-R, R + step, step)
    X, Z = np.meshgrid(g, g)
    X, Z = X.ravel(), Z.ravel()
    keep = np.hypot(X, Z) < R
    X, Z = X[keep], Z[keep]
    O = np.c_[X, np.full(len(X), 300.0), Z]
    D = np.tile([0.0, -1.0, 0.0], (len(X), 1))
    loc, ri, ti = big.ray.intersects_location(O, D, multiple_hits=False)
    hit = np.full(len(X), -1)
    y = np.full(len(X), np.nan)
    hit[ri] = owner[ti]
    y[ri] = loc[:, 1]
    dev = y - surf.y(X, Z)
    res = {}
    for k in ("top", "tpu", "skin", "tile", "carrier", "none"):
        sel = hit < 0 if k == "none" else np.isin(hit, [i for i, (_, kd) in enumerate(kinds) if kd == k])
        res[k] = (sel.sum(), dev[sel])
    n = len(X)
    print(f"\nlooking down on the pan, every {step:.0f} mm ({n} points):")
    for k, label in (("top", "TPU top layer"), ("tpu", "TPU groove fill"), ("skin", "bare PLA skin"),
                     ("tile", "tile showing"), ("carrier", "bowl showing"), ("none", "hole right through")):
        c, d = res[k]
        if not c:
            continue
        s = f"  {label:20s} {100 * c / n:5.1f} %"
        if k != "none" and len(d):
            s += (f"   height vs scan: median {np.median(d):+.2f}, 99% within "
                  f"{np.percentile(np.abs(d), 99):.2f} mm, worst {d[np.argmax(np.abs(d))]:+.2f}")
        print(s)
    bad = np.isin(hit, [i for i, (_, kd) in enumerate(kinds) if kd in ("skin", "tile", "carrier")]) | (hit < 0)
    deep = np.abs(dev) > 0.5
    pts = [(X[i], Z[i], kinds[hit[i]] if hit[i] >= 0 else ("-", "none")) for i in np.where(bad | deep)[0]]
    return pts


def groove_fill_widths(tiles, worldparts, step=1.0):
    """Width of each groove fill, measured as the gap between neighbouring pads' sides (TPU top,
    skin, tile) at several heights, minus the fit clearance both sides."""
    from carrier import KEEP_CLEAR
    from scipy.spatial import cKDTree
    pts = {}
    for pad, kk in worldparts.items():
        P = np.vstack([kk[k].sample(6000) for k in ("top", "skin", "tile") if k in kk])
        pts[pad] = P
    trees = {p: cKDTree(P) for p, P in pts.items()}
    rows = []
    pads = list(pts)
    for i, p in enumerate(pads):
        for q in pads[i + 1:]:
            d, _ = trees[q].query(pts[p], distance_upper_bound=12)
            d = d[np.isfinite(d)]
            if len(d) < 20:
                continue
            rows.append((p, q, d.min() - 2 * KEEP_CLEAR))
    return rows


def assemble(tiles, parts, only=(), extra=None):
    from surface_cells import Surface
    surf = Surface()
    tmap = {t["pad"]: t for t in tiles}
    world, worldparts, H = {}, {}, {}
    for pad, pr in parts.items():
        tile, skin, h = pr[:3]
        t = tmap[pad]
        wt, ws = place(tile, t, -h), place(skin, t)
        world[pad] = wt + ws
        worldparts[pad] = {"tile": tm(wt), "skin": tm(ws)}
        if len(pr) > 3:                                  # TPU top layer, draped on the skin
            wo = place(pr[3], t)
            world[pad] = world[pad] + wo
            worldparts[pad]["top"] = tm(wo)
        H[pad] = h
        if extra and pad in extra:
            worldparts[pad]["tpu"] = tm(extra[pad]["tpu"])
            worldparts[pad]["carrier"] = tm(extra[pad]["carrier"])
    if extra:
        # carrier pieces touch each other (glued joints) and TPU trays touch each other; neither
        # may cut into a pad's hard parts (tile, skin)
        bad = []
        boxes = {p: np.array(world[p].bounding_box()).reshape(2, 3) for p in world}
        for p in extra:
            for kind in ("carrier", "tpu"):
                cb = np.array(extra[p][kind].bounding_box()).reshape(2, 3)
                for q in world:
                    b = boxes[q]
                    if (cb[0] > b[1]).any() or (b[0] > cb[1]).any():
                        continue
                    v = (extra[p][kind] ^ world[q]).volume()
                    if v > 1.0:
                        bad.append((kind, p, q, v))
        print(f"\ncarrier and TPU vs pads: {'no clashes' if not bad else ''}")
        for kind, p, q, v in bad:
            print(f"  CLASH {kind} {p} with pad {q}: {v:.0f} mm3")
    rows, worst = clash_check(tiles, world)
    clashes = [r for r in rows if r[2] > 0.5]
    print(f"\nassembly: {len(world)} pads, {len(rows)} neighbouring pairs checked")
    if clashes:
        for p, q, v, g in clashes:
            print(f"  CLASH {p}-{q}: {v:.0f} mm3 overlap")
    else:
        print("  no clashes")
    if worst is not None and not np.isnan(worst[3]):
        print(f"  smallest gap {worst[3]:.2f} mm ({worst[0]}-{worst[1]})")
        tight = sorted([r for r in rows if r[3] < 1.5], key=lambda r: r[3])
        for p, q, v, g in tight[:8]:
            print(f"    {p}-{q}: {g:.2f} mm")
    if extra:
        from carrier import LEFTOVER, THIN_CUT, FILL_MIN
        print(f"  groove fill left as air (thinner than {FILL_MIN} mm): {THIN_CUT[0]:.0f} mm3")
        print(f"  groove fill no tray took: {LEFTOVER[0]:.0f} mm3")
        rows = groove_fill_widths(tiles, worldparts)
        w = np.array([r[2] for r in rows])
        print(f"  groove fills: {len(rows)} grooves, thinnest point per groove: median {np.median(w):.1f} mm, "
              f"smallest {w.min():.1f} mm ({rows[int(np.argmin(w))][0]}-{rows[int(np.argmin(w))][1]})")
        for p, q, ww in sorted(rows, key=lambda r: r[2])[:5]:
            if ww < 1.0:
                print(f"    THIN groove fill {p}-{q}: {ww:.2f} mm")
        if not only:
            try:
                bad = top_view_check(worldparts, surf)
            except ModuleNotFoundError as e:          # trimesh's ray test needs rtree
                print(f"  top-view check skipped ({e.name} not installed)")
                bad = []
            if bad:
                import collections
                c = collections.Counter(f"{k[1]} {k[0]}" for _, _, k in bad)
                print("  off-surface or not-TPU points by part: " + ", ".join(f"{k} {v}" for k, v in c.most_common(12)))
    if only:
        return
    out = os.path.join(HERE, "print", "assembly")
    os.makedirs(out, exist_ok=True)
    scene = trimesh.Scene()
    for pad, kinds in worldparts.items():
        for kind, mesh in kinds.items():
            m = mesh.copy()
            col = KIND_C.get(kind, RINGC[tmap[pad]["ring"]])
            m.visual.face_colors = (np.array(matplotlib.colors.to_rgba(col)) * 255).astype(np.uint8)
            scene.add_geometry(m, node_name=f"{kind}_{pad}")
    scene.export(os.path.join(out, "assembly.glb"))
    render_view(tiles, H, surf, os.path.join(HERE, "renders", "assembly_view.png"))
    render_sections(tiles, worldparts, surf, os.path.join(HERE, "renders", "assembly_section.png"))
    print("  wrote print/assembly/assembly.glb, renders/assembly_view.png, renders/assembly_section.png")
