#!/usr/bin/env python3
"""The interactive 3D page "How the tenor pan goes together": every stage 2 part in place on
the drum, with a slider that pulls each pad's stack apart along its own normal.

Reads what make_tiles.py last built (print/assembly/assembly.glb: tile, skin, TPU top layer,
TPU tray and bowl piece of every pad, in the drum frame), adds the small parts from the plans
(magnets, dowels, piezo discs, lids, TPU pucks) and, as ghosts, the scanned drum's playing
surface, rim, wall and stand hooks. Writes renders/construction_view.html (one self-contained
page; three.js from a CDN). The scan is gitignored: SCAN below, or copy it into
stage3_printed_pan/data/.

Usage: python make_tiles.py   (builds the parts and assembly.glb)
       python make_view.py
"""
import base64
import json
import os
import sys

import numpy as np
import trimesh
from manifold3d import Manifold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiles as MT  # noqa: E402
import carrier as CR  # noqa: E402
import scan_surface as SS  # noqa: E402
from surface_cells import Surface  # noqa: E402

SCAN_CANDIDATES = [SS.SCAN, os.path.expanduser("~/Documents/retirement/3D printing /tenor-steel-pan-1/Tenor Pan only.obj")]
OUT = os.path.join(HERE, "renders", "construction_view.html")
SCALE = 0.02            # mm per int16 step: +-655 mm
MAXV = 65000            # vertices per chunk (uint16 indices)
SIMPLIFY = 0.1         # mm: the page shows each printed part within this of its print file


def frame(t):
    return tuple(np.asarray(t["frame"][k], float) for k in ("origin", "e1", "e2", "n"))


def to_world(t, V):
    O, e1, e2, n = frame(t)
    V = np.asarray(V, float)
    return O + V[:, :1] * e1 + V[:, 1:2] * e2 + V[:, 2:3] * n


def mesh_of(m):
    """manifold3d Manifold -> (V, F)."""
    g = m.to_mesh()
    return np.asarray(g.vert_properties)[:, :3].astype(float), np.asarray(g.tri_verts).astype(np.int64)


def cyl(xy, r, h0, h1, seg=20):
    return Manifold.cylinder(h1 - h0, r, r, seg).translate((float(xy[0]), float(xy[1]), float(h0)))


def small_parts(t, L, surf):
    """Pad-frame small parts: {kind: (Manifold, count)}."""
    F = L["fix"]
    out = {}
    mags = [Manifold()]
    skin_m = [Manifold()]
    for q in list(F["mags"]) + list(F["clamps"]):
        mags.append(cyl(q, L["mag"][0] / 2, -L["mag"][1], 0))
        skin_m.append(cyl(q, L["mag"][0] / 2, 0, L["mag"][1]))
    n = len(F["mags"]) + len(F["clamps"])
    out["magnet"] = (Manifold.batch_boolean(mags, __import__("manifold3d").OpType.Add), n)
    out["magnet_skin"] = (Manifold.batch_boolean(skin_m, __import__("manifold3d").OpType.Add), n)
    pins = [cyl(q, 1.5, -3.0, 3.0, 16) for q in F["pins"]]
    if pins:
        out["dowel"] = (Manifold.batch_boolean(pins, __import__("manifold3d").OpType.Add), len(pins))
    depth, _ = L["piezo_pocket"]
    d = L["disc_d"]
    out["piezo"] = (cyl(L["pz"], d / 2, depth - 0.3, depth, 48), 1)
    out["ceramic"] = (cyl(L["pz"], d * 0.34, depth - MT.PIEZO_T, depth - 0.3, 48), 1)
    # lid: built in cavity (u, v); to_pan is a rigid plan map, so fit it from 3 points
    lid = MT.build_lid(t["pad"], L)
    tp = L["to_pan"]
    P0, Pu, Pv = (np.asarray(tp(*q), float) for q in ((0, 0), (1, 0), (0, 1)))
    A = np.c_[Pu - P0, Pv - P0]
    lid = lid.warp_batch(lambda V: np.c_[(V[:, :2] @ A.T) + P0, V[:, 2] - L["H"] - MT.LID_T])
    out["lid"] = (lid, 1)
    if L.get("hall"):                       # Hall sensors in their skin pockets (face up, 1 mm under the top)
        hs = []
        for q, a, ceil in zip(L["hall"], L["hall_ang"], L.get("hall_depth", [])):
            b = Manifold.cube((4.0, 3.0, 1.5)).translate((-2.0, -1.5, ceil - 1.5)).rotate((0, 0, float(a)))
            hs.append(b.translate((float(q[0]), float(q[1]), 0)))
        if hs:
            out["hall"] = (Manifold.batch_boolean(hs, __import__("manifold3d").OpType.Add), len(hs))
        kp = [MT.slab(MT.hall_geom(q, a)["keep"], 0.0, ceil - MT.HALL_BODY[2])      # as squeezed
              for q, a, ceil in zip(L["hall"], L["hall_ang"], L.get("hall_depth", []))]
        if kp:
            out["keeper"] = (Manifold.batch_boolean(kp, __import__("manifold3d").OpType.Add), len(kp))
        sc = []
        for q, b in zip(F.get("screws", []), F.get("bite", [])):
            h0 = b - MT.SCREW_L
            sc.append(cyl(q, 1.0, h0, b, 12) + cyl(q, 1.9, h0 - 1.4, h0, 16))
        if sc:
            out["screw"] = (Manifold.batch_boolean(sc, __import__("manifold3d").OpType.Add), len(sc))
    if L["under"]:
        r, h0, h1 = CR.post_dims(L, -(L["H"] + CR.TPU_T))
        out["tpu"] = (cyl(L["pz"], r, h0, h1, 32), 1)
    return out


def scan_ghosts():
    """Drum-frame (V, F) lists for the scan: playing surface, rim and wall, stand hooks."""
    path = next((p for p in SCAN_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        print("scan not found: no ghosts")
        return {}
    V, objs = SS.read_obj(path)
    V = SS.level(V)
    ax = json.load(open(os.path.join(SS.S3, "drum_axis.json")))
    V = (V - np.array(ax["axis_point"])) @ np.array(ax["rotation_matrix"]).T
    out = {"surface": [], "wall": [], "hook": []}
    for name, o in objs.items():
        if not o["faces"]:
            continue
        tri = []
        for f in o["faces"]:
            tri += [[f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)]
        tri = np.array(tri)
        vi = np.unique(tri)
        r = np.hypot(V[vi, 0], V[vi, 2])
        y = V[vi, 1]
        if o["mtl"] in ("Pan", "Groves"):
            kind = "wall" if r.min() > 238 else "surface"
        elif o["mtl"] == "Stand" and r.min() > 230 and r.max() < 280 and y.min() > 0:
            kind = "hook"
        else:
            continue
        remap = -np.ones(len(V), np.int64)
        remap[vi] = np.arange(len(vi))
        out[kind].append((V[vi], remap[tri]))
    return out


# ---- electronics: the hub under the bowl's centre, and a cable from every pad's lid ----------
MUX_BOX = (61.0, 35.5, 9.4)     # mux_box.scad: L (along C0-C15), W, H (base + lid)
CTRL_BOX = (110.0, 45.0, 70.0)  # control box (x, height, z): Pico 2, I2S amp, 40 mm speaker, USB-C
WALL_R = 249.7                  # drum wall radius (drum_axis.json)
HUB_ORDER = ("inner", "central", "outer")     # mux boxes from the top of the stack down
CORE_R = 0.8                    # each pad: 2 wires, SIG and GND, from its circuit
BUS_DY = 3.5                    # ground bus bar: this far above the channel row on the mux input wall
UNDER = 4.0                     # cables run this far below the bowl's underside


def box(c, size):
    m = Manifold.cube(tuple(size), True).translate(tuple(c))
    return mesh_of(m)


def tube(P, r, seg=8):
    """A tube mesh along polyline P (n, 3)."""
    P = np.asarray(P, float)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
    P = P[keep]
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    a = np.cross(T, [0.0, 1.0, 0.0])
    bad = np.linalg.norm(a, axis=1) < 1e-3
    a[bad] = np.cross(T[bad], [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(T, a)
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = (P[:, None, :] + r * (np.cos(ang)[None, :, None] * a[:, None, :] + np.sin(ang)[None, :, None] * b[:, None, :])).reshape(-1, 3)
    F = []
    for i in range(len(P) - 1):
        for j in range(seg):
            k = (j + 1) % seg
            p, q, s, u = i * seg + j, i * seg + k, (i + 1) * seg + j, (i + 1) * seg + k
            F += [[p, s, q], [q, s, u]]
    n = len(P) * seg
    V = np.vstack([V, P[0], P[-1]])
    for j in range(seg):                                   # end caps
        k = (j + 1) % seg
        F += [[n, k, j], [n + 1, (len(P) - 1) * seg + j, (len(P) - 1) * seg + k]]
    return V, np.array(F)


def control_box():
    """The control box in the wall opening: [(kind, V, F)], place(), its centre."""
    out = []
    # control box (owner's idea, 5 Dec): Pico 2 on the Pico Audio board, speaker, OLED, knob,
    # LiPo + charger. It sits in an opening in the drum's side (wall.py, CTRL_THETA) on 2 rails,
    # front flush with the outside; it slides out to sit beside the drum on its lead.
    # Two Picos (17 Dec): the HUB Pico (bottom plate) scans the 10 muxes and sends each hit over a
    # UART at 1 Mbaud; this box's Pico (on the Pico Audio board) plays it, runs OLED and knob, and
    # is the USB-MIDI device for the computer. One lead (GX16-10 at the box) joins them: 5 V x 2,
    # GND x 2 (the 5 V 2 A supply comes in at the box and feeds the hub), hub UART1 TX/RX (GP4/GP5)
    # to the box's UART0 RX/TX (GP1/GP0), 4 spare. The hub's own USB is for flashing and logging.
    # Built here round the origin, front face +z, then turned and moved into the opening.
    yb = 0.0
    shell = Manifold.cube(CTRL_BOX, True)
    shell = shell - Manifold.cube((CTRL_BOX[0] - 4, CTRL_BOX[1] - 4, CTRL_BOX[2] - 4), True)
    for i in range(-3, 4):                               # speaker grille slots in the front face
        shell = shell - Manifold.cube((2.0, 26.0, 6.0), True).translate((30.0 + i * 4.0, 0.0, CTRL_BOX[2] / 2))
    # display window in the front face: owner's ELEGOO 0.96 in 128 x 64 I2C OLED (SSD1306),
    # board 27 x 27, active area 22 x 11
    shell = shell - Manifold.cube((24.0, 13.0, 6.0), True).translate((-25.0, 4.0, CTRL_BOX[2] / 2))
    out.append(("ctrl", *mesh_of(shell.translate((0, yb, 0)))))
    out.append(("display", *box((-25.0, yb + 4.0, CTRL_BOX[2] / 2 - 2.6), (22.0, 11.0, 1.2))))
    # menu knob (owner's EC11 rotary encoders with push switch): between display and grille
    knob = Manifold.cylinder(14.0, 7.5, 7.0, 40).translate((2.0, yb + 2.0, CTRL_BOX[2] / 2))
    out.append(("knob", *mesh_of(knob)))
    out.append(("board", *box((-25.0, yb + 2.0, CTRL_BOX[2] / 2 - 3.8), (27.0, 27.0, 1.2))))
    out.append(("pico", *box((-28.0, yb - CTRL_BOX[1] / 2 + 6.0, -10.0), (51.0, 1.0, 21.0))))
    # Pico Audio (owner's, Pi Hut Dec 2025): DAC + amp board the Pico plugs onto, 3.5 mm jack
    out.append(("amp", *box((-28.0, yb - CTRL_BOX[1] / 2 + 3.5, -10.0), (52.0, 1.6, 21.0))))
    # battery option (owner's, Pi Hut Dec 2025): 2000 mAh LiPo and a PowerBoost 1000C charger
    out.append(("battery", *box((-20.0, yb - CTRL_BOX[1] / 2 + 14.0, 18.0), (60.0, 7.5, 36.0))))
    out.append(("charger", *box((28.0, yb - CTRL_BOX[1] / 2 + 4.0, -18.0), (36.0, 1.6, 23.0))))
    spk = Manifold.cylinder(18.0, 20.0, 15.0, 48).translate((30.0, yb, CTRL_BOX[2] / 2 - 20.0))
    out.append(("speaker", *mesh_of(spk)))
    out.append(("socket", *box((-CTRL_BOX[0] / 2 - 1.5, yb, 10.0), (4.0, 7.0, 11.0))))            # USB-C
    gx = Manifold.cylinder(14.0, 8.0, 8.0, 32).rotate((0, -90, 0)).translate((-CTRL_BOX[0] / 2 + 2.0, yb, -15.0))
    out.append(("socket", *mesh_of(gx)))                                                     # GX16-10
    import wall as WL
    phi = np.radians(90.0 - WL.CTRL_THETA)                       # local +z -> radially out
    Rm = np.array([[np.cos(phi), 0, np.sin(phi)], [0, 1, 0], [-np.sin(phi), 0, np.cos(phi)]])
    rc = WL.WALL_OUT - CTRL_BOX[2] / 2
    Tc = np.array([rc * np.cos(np.radians(WL.CTRL_THETA)), WL.Y_BOT + 3.0 + CTRL_BOX[1] / 2,
                   rc * np.sin(np.radians(WL.CTRL_THETA))])
    place = lambda V: np.asarray(V) @ Rm.T + Tc
    out = [(k, place(V), F) for k, V, F in out]
    return out, place, Tc


def electronics_hall(tiles, under):
    """Hall-era hub (hub_deck.py): a bottom plate (ring + 3 doors) with the hub sled and the
    10 mux sleds; one 10-way ribbon per pad to its Hall sled, its PZ core on to the piezo sled."""
    import hub_deck as HD
    import cable_guides as CG

    def und(x, z):
        u = under(float(x), float(z))
        return u if u is not None else -60.0
    out, info = HD.layout(tiles, und)
    boxp, place, Tc = control_box()
    out += boxp
    plans = {t["pad"]: MT.plan_tile(t, MT.disc_sizes()) for t in tiles}
    R = CG.routes(tiles, plans, lambda x, z: np.array([und(x[0], z[0])]))
    drops = {p: r["drop"] for p, r in R.items()}
    wires = []
    for p, kind, P in HD.ribbons(tiles, drops, und, info):
        wires.append((p, kind, *tube(P, HD.RIBBON_R if kind != "pz" else 0.6)))
    # control lead: hub sled to the control box's GX16 socket
    hubp = info["place"]["hub"].world([[100.0, 70.0, 4.0]])[0]
    sock = place([[-CTRL_BOX[0] / 2 - 12.0, 0.0, -15.0]])[0]
    yl = HD.RING_TOP + 3.0                          # across the ring plate's top to the box
    mid = np.array([sock[0] * 0.5, yl, sock[2] * 0.5])
    Vl, Fl = tube(np.array([hubp, hubp + [0.0, 8.0, 0.0], [hubp[0], yl + 10, hubp[2]], mid, sock + [0, 8.0, 0], sock]), 2.5)
    out.append(("usb", Vl, Fl))
    print(f"Hall hub on the bottom plate: door tops y {info['deck_y']:.0f}, sled tops {info['floor_y'] + info['sh']:.0f}, "
          f"opening {2 * info['X']:.0f} x {2 * info['Z']:.0f} mm, 3 doors")
    return out, wires


def electronics(tiles, lids, bowl_v):
    """Hub (3 mux boxes + Pico, stacked on 4 x M3 under the bowl's centre) and one cable per pad:
    straight down from its lid through the bowl's access hole, along the underside of the bowl
    towards the centre, then into its ring's mux box at the hole opposite its channel."""
    from scipy.spatial import cKDTree
    tree = cKDTree(bowl_v[:, [0, 2]])

    def under(x, z):                       # the bowl's underside below plan point (x, z)
        idx = tree.query_ball_point([x, z], 8.0)
        return bowl_v[idx, 1].min() if idx else None

    if os.path.exists(MT.HALL_FILE):
        return electronics_hall(tiles, under)
    y_top = under(0.0, 0.0) - 0.5          # the hub screws up to the bowl's underside
    out = []
    y = y_top
    level = {}
    for ring in HUB_ORDER:
        L_, W_, H_ = MUX_BOX
        level[ring] = y - H_ / 2
        out.append(("mux", *box((0, y - H_ / 2, 0), (L_, H_, W_))))
        out.append(("board", *box((0, y - H_ + 1.4 + 3.0 + 0.8, 0), (41.0, 1.6, 18.5))))
        y -= H_
    for sx in (-1, 1):                      # the 4 M3 stack screws, through the ears
        for sz in (-1, 1):
            out.append(("bolt", *mesh_of(Manifold.cylinder(y_top - y + 4.0, 1.5, 1.5, 12)
                                         .rotate((-90, 0, 0)).translate((sx * 27.5, y - 4.0, sz * 12.0)))))
    i_box = len(out)
    boxp, place, Tc = control_box()
    out += boxp
    sock = place([[-CTRL_BOX[0] / 2 - 12.0, 0.0, -15.0]])[0]
    hubp = np.array([-MUX_BOX[0] / 2 - 4.0, y + 4.0, -10.0])
    mid = np.array([sock[0] * 0.5, max(y - 6.0, sock[1] + 10.0), sock[2] * 0.5])
    Vl, Fl = tube(np.array([hubp, hubp + [-8.0, -6.0, 0.0], mid, sock + (Tc - sock) * 0.0 + [0, 8.0, 0], sock]), 2.5)
    out.append(("usb", Vl, Fl))
    # mux input wall: the box's -z face (W along z); channel k at x = -L/2 + 2 + 6 + 2 + 1.4 + k * 2.54
    chan = {}
    for ring in HUB_ORDER:
        pads = sorted([t["pad"] for t in tiles if t["ring"] == ring], key=lambda p: int(p[1:]))
        for k, p in enumerate(pads):
            chan[p] = (k, ring)
    wires = []
    import cable_guides as CG
    plans = {t["pad"]: MT.plan_tile(t, MT.disc_sizes()) for t in tiles}
    und = lambda x, z: np.array([(lambda u: u if u is not None else -999.0)(under(float(x[0]), float(z[0])))])
    R = CG.routes(tiles, plans, und)
    for t in tiles:
        p = t["pad"]
        k, ring = chan[p]
        r = R[p]                                    # cable_guides.py: the route the loops are on
        P = [r["start"], r["drop"]]
        hole = np.array([-MUX_BOX[0] / 2 + 11.4 + k * 2.54, level[ring], -MUX_BOX[1] / 2])
        for xz in r["plan"][1:]:
            u = under(*xz)
            yy = (u - CG.UNDER) if u is not None else P[-1][1]
            P.append(np.array([xz[0], min(yy, y_top - 2.0) if np.hypot(*xz) < 45 else yy, xz[1]]))
        goal = r["plan"][-1]
        P.append(np.array([goal[0], hole[1], goal[1]]))
        P.append(hole + np.array([0.0, 0.0, -2.0]))
        # 2 cores side by side: SIG (ring colour) into its mux channel, GND (black) beside it,
        # ending on the ground bus bar along the mux box's input wall
        P = np.array(P)
        Tg = np.gradient(P, axis=0)
        side = np.cross(Tg, [0.0, 1.0, 0.0])
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        G = P + side * (CORE_R + 0.1)              # the pair straddles the route (centre of each loop)
        S = P - side * (CORE_R + 0.1)
        S[[0, -1]] = P[[0, -1]]
        G[-1] = hole + np.array([0.0, BUS_DY, -2.0])
        G[-2] = G[-2] + np.array([0.0, BUS_DY, 0.0])
        wires.append((p, "sig", *tube(S, CORE_R)))
        wires.append((p, "gnd", *tube(G, CORE_R)))
    for ring in HUB_ORDER:                    # ground bus bar on each mux box's input wall
        out.append(("bus", *box((0.0, level[ring] + BUS_DY, -MUX_BOX[1] / 2 - 2.0), (MUX_BOX[0] - 8.0, 1.2, 1.2))))
    return out, wires


def chunks(V, F):
    """Split a mesh into pieces of at most MAXV vertices (by faces)."""
    if len(V) <= MAXV:
        yield V, F
        return
    start = 0
    while start < len(F):
        stop = start
        used = {}
        while stop < len(F) and len(used) + 3 <= MAXV:
            for i in F[stop]:
                used.setdefault(int(i), len(used))
            stop += 1
        idx = np.fromiter(used.keys(), np.int64)
        remap = np.zeros(len(V), np.int64)
        remap[idx] = np.arange(len(idx))
        yield V[idx], remap[F[start:stop]]
        start = stop


def main():
    tiles = json.load(open(os.path.join(HERE, "tiles3d.json")))
    sizes = MT.disc_sizes()
    surf = Surface()
    MT.SURF = surf
    if os.path.exists(MT.HALL_FILE):          # Hall plan: piezo moved, sensors, cavities re-placed (as make_tiles.py)
        tiles, hall = MT.apply_hall(tiles, MT.HALL_FILE, sizes)
    tmap = {t["pad"]: t for t in tiles}
    glb = trimesh.load(os.path.join(HERE, "print", "assembly", "assembly.glb"), process=False)
    parts = []          # (pad, ring, kind, n, count, V, F)

    def add(pad, kind, V, F, count=1):
        if pad and SIMPLIFY > 0:                     # printed parts: within SIMPLIFY mm of true
            from manifold3d import Mesh
            try:
                m = Manifold(Mesh(np.asarray(V, np.float32), np.asarray(F, np.uint32))).simplify(SIMPLIFY)
                if m.num_tri():
                    V, F = mesh_of(m)
            except Exception:
                pass
        ring = tmap[pad]["ring"] if pad else ""
        n = frame(tmap[pad])[3].tolist() if pad else [0, 1, 0]
        for v, f in chunks(np.asarray(V, float), np.asarray(F, np.int64)):
            parts.append((pad, ring, kind, n, count, v, f))

    bowl = []
    for node in glb.graph.nodes_geometry:
        kind, pad = node.split("_", 1)
        T, gname = glb.graph[node]
        g = glb.geometry[gname].copy()
        g.apply_transform(T)
        if kind == "carrier":
            bowl.append(np.asarray(g.vertices))
        add(pad, kind, g.vertices, g.faces)
    lids = {}
    for t in tiles:
        L = MT.plan_tile(t, sizes)
        MT.build_skin3d(t, L, surf)                 # sets L["piezo_pocket"]
        for kind, (m, count) in small_parts(t, L, surf).items():
            V, F = mesh_of(m)
            if len(F):
                add(t["pad"], kind, to_world(t, V), F, count)
        import carrier as CR
        c = np.asarray(L["to_pan"](L.get("cav_out_u", CR.CAV_OUT_U) + CR.WIRE_HOLE_R - 1.0, 0.0), float)   # the bowl's wire hole
        lids[t["pad"]] = to_world(t, [[c[0], c[1], -L["H"] - 0.5]])[0]
    hub_parts, wires = electronics(tiles, lids, np.vstack(bowl))
    for sub, name, kind in (("wall", "wall_world.glb", "wallp"), ("wall", "rails_world.glb", "rail"),
                            ("bowl_joints", "plates_world.glb", "plate"), ("bowl_joints", "pins_world.glb", "pin")):
        f = os.path.join(HERE, "print", sub, name)
        if os.path.exists(f):
            g = trimesh.load(f, force="mesh", process=False)
            add("", kind, g.vertices, g.faces)
    for kind, V, F in hub_parts:
        add("", kind, V, F)
    for pad, core, V, F in wires:
        kind = core if core.startswith(("ribbon", "pz")) else ("wire_" + tmap[pad]["ring"] if core == "sig" else "wire_gnd")
        parts.append((pad, tmap[pad]["ring"], kind, [0, 1, 0], 1, V, F))
    for kind, lst in scan_ghosts().items():
        for V, F in lst:
            add("", kind, V, F)

    # pack: int16 positions (SCALE mm), uint16 indices, per part offsets
    Q, I, meta = [], [], []
    v0 = i0 = 0
    for pad, ring, kind, n, count, V, F in parts:
        q = np.clip(np.round(V / SCALE), -32767, 32767).astype(np.int16)
        Q.append(q.ravel())
        I.append(F.astype(np.uint16).ravel())
        meta.append({"pad": pad, "ring": ring, "kind": kind, "n": n, "count": count,
                     "v0": v0, "nv": len(V), "i0": i0, "ni": F.size})
        v0 += len(V)
        i0 += F.size
    Q = np.concatenate(Q)
    I = np.concatenate(I)
    blob = Q.tobytes() + I.tobytes()
    head = {"nverts": v0, "nidx": i0, "scale": SCALE, "parts": meta}
    html = open(os.path.join(HERE, "view_template.html")).read()
    html = html.replace("__META__", json.dumps(head, separators=(",", ":")))
    html = html.replace("__GEO__", base64.b64encode(blob).decode())
    with open(OUT, "w") as f:
        f.write(html)
    kinds = {}
    for p in meta:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + p["ni"] // 3
    print(f"wrote {os.path.relpath(OUT, HERE)}: {v0} vertices, {i0 // 3} triangles, "
          f"{len(html) / 1e6:.1f} MB")
    print("  triangles by kind: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
