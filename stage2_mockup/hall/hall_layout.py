#!/usr/bin/env python3
"""Where the Hall sensors go on each pad, and how well they tell which pad was hit.

Simulates hits over every pad of the stage 2 pan (tiles3d.json: each pad's plane and cell
outline) with the stick-tip magnet at contact, reads Bz at every Hall sensor on the pan
(sensor flat in a pocket in its skin's underside, reading the field normal to its own pad), and
scores two things for each layout:

  seen   the struck pad's strongest sensor reads |Bz| above B_TH (the hit is confirmed)
  right  the struck pad holds the strongest sensor on the whole pan (pad identified by Hall alone)

Hits are drawn inside each cell, weighted to the middle (players aim at the note's centre):
uniform in the cell shrunk to 75 % about its centre. The stick meets the pad at 25-50 degrees
from a random direction.

    python hall_layout.py --compare    # table for the candidate layouts (slow)
    python hall_layout.py              # plan every pad (plan_pad), score it, write
                                       # ../hardware/hall_sensors.json and hall_layout.png

The plan (owner's choice, 16 Dec): a sensor at each pad's centre, plus a ring of 4 on the outer
pads and 2 on the central pads (101 in all). The piezo moves off the centre to clear the centre
sensor, as close to it as the tile allows. Clearances come from make_tiles.py, so the tiles and
skins it builds from hall_sensors.json match.
"""
import json
import os
import sys

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.affinity import scale as sscale

from hall_field import field3d

HERE = os.path.dirname(os.path.abspath(__file__))
TILES = os.path.join(HERE, "..", "hardware", "tiles3d.json")

TIP_H = 6.0        # magnet centre above the playing surface at contact (rubber + half the magnet): MEASURE
COVER = 2.5        # over a sensor: 1.0 mm PLA (make_tiles HALL_COVER) + 1.5 mm TPU top layer
DIE = 0.5          # sensor face to Hall element
B_TH = 0.5e-3      # confirm threshold, T
NOISE = 0.05e-3    # rms, T (sensor + ADC)
PIEZO_D = 27.0     # disc under the pad centre
RING_MIN = PIEZO_D / 2 + 3.0  # ring sensors clear the piezo pocket
EDGE = 9.0         # sensor centre at least this far inside the cell outline (magnets, rim, gap)

rng = np.random.default_rng(1)

sys.path.insert(0, os.path.join(HERE, "..", "hardware"))
import make_tiles as MT  # noqa: E402

SKIN_POCKET_R = 3.7   # round part of the sensor pocket in the skin underside (make_tiles HALL_POCKET)
TILE_HOLE_R = 2.6     # wire hole through the tile under each sensor (make_tiles HALL_HOLE)
SENS_SEP = 10.0       # sensor to sensor, centre to centre
PZ_WALL = 1.2         # skin left between the piezo pocket and a sensor pocket
LID_ZONE = 6.0        # keep the tile's lid-screw bosses (on the cavity box) clear
RINGS = {"outer": (4, 27.0), "central": (2, 18.0), "inner": (0, 0.0)}


def plan_pad(t, sizes):
    """Centre sensor, piezo and ring sensors for one pad, in its own frame."""
    from shapely import contains_xy
    cell = Polygon(t["polygon"]).buffer(-MT.GAP_EXTRA, join_style=2)
    if cell.geom_type != "Polygon":
        cell = max(cell.geoms, key=lambda g: g.area)
    p = t["pose"]
    cav_in = MT.sh_rect(np.array([p["x"], p["y"]]), MT.CAV[0], MT.CAV[1], p["angle"])
    cav_out = cav_in.buffer(MT.CAV_WALL, join_style=2)
    under = p["layer"] == "under"
    # a sensor's tile hole may drop into the cavity, or sit clear of the box and its lid bosses
    ok = cell.buffer(-(MT.RIM_W + TILE_HOLE_R + 0.8)).difference(cav_out.buffer(LID_ZONE))
    ok = ok.union(cav_in.buffer(-(TILE_HOLE_R + 0.6)).intersection(cell))
    inner_rim = cell.buffer(-MT.RIM_W)

    def grid(region, step, rmax=None):
        b = region.bounds
        gx, gy = np.meshgrid(np.arange(b[0], b[2] + step, step), np.arange(b[1], b[3] + step, step))
        G = np.c_[gx.ravel(), gy.ravel()]
        G = G[contains_xy(region, G[:, 0], G[:, 1])]
        if rmax is not None:
            G = G[np.hypot(*G.T) <= rmax]
        return G[np.argsort(np.hypot(*G.T))]

    def piezo_for(s0):
        for k, name in enumerate(("large", "small")):
            disc, ceramic = sizes[name]
            seat_r = (disc + MT.SEAT_CLEAR) / 2
            pocket_r = disc / 2 + MT.PIEZO_CLEAR
            hole_r = (ceramic + MT.CERAMIC_CLEAR) / 2
            region = inner_rim.buffer(-(seat_r + MT.SEAT_MARGIN))
            if region.is_empty:
                continue
            for q in grid(region, 1.0):
                if np.hypot(*(q - s0)) < pocket_r + SKIN_POCKET_R + PZ_WALL:
                    continue
                if not under and cav_in.distance(Point(q)) < hole_r + 1.0:
                    continue
                return name, q, pocket_r, k
        return None

    best = None
    for s0 in grid(ok, 1.0, rmax=16.0):
        if best is not None and (4.0 if t["ring"] == "inner" else 2.0) * np.hypot(*s0) > best[0]:
            break
        r = piezo_for(s0)
        if r is None:
            continue
        name, q, pocket_r, k = r
        w = 4.0 if t["ring"] == "inner" else 2.0          # small pads: the sensor matters more
        cost = w * np.hypot(*s0) + np.hypot(*q) + (8 if t["ring"] == "inner" else 25) * k
        if best is None or cost < best[0]:
            best = (cost, s0, name, q, pocket_r)
    if best is None:
        raise RuntimeError(f"{t['pad']}: no room for a centre sensor and a piezo")
    _, s0, name, pz, pocket_r = best
    sensors = [s0]
    k, r0 = RINGS[t["ring"]]

    def valid(q, chosen):
        return (ok.contains(Point(q)) and np.hypot(*(q - pz)) >= pocket_r + SKIN_POCKET_R + PZ_WALL
                and all(np.hypot(*(q - c)) >= SENS_SEP for c in chosen))

    if k:
        hub = np.array(t["hub"]); a0 = np.arctan2(hub[1], hub[0])
        bestring = None
        for phi in np.radians(np.arange(0, 360 / k, 3)):
            chosen, dev = [s0], 0.0
            for i in range(k):
                a = a0 + phi + 2 * np.pi * i / k
                for dr in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8]:
                    q = (r0 + dr) * np.array([np.cos(a), np.sin(a)])
                    if valid(q, chosen):
                        chosen.append(q); dev += abs(dr)
                        break
            sc = (len(chosen), -dev)
            if bestring is None or sc > bestring[0]:
                bestring = (sc, chosen)
        sensors = bestring[1]
    return dict(pad=t["pad"], ring=t["ring"], piezo=[round(float(v), 2) for v in pz], disc=name,
                hall=[[round(float(v), 2) for v in q] for q in sensors], wanted=1 + k)


def load():
    pads = json.load(open(TILES))
    for t in pads:
        f = t["frame"]
        t["O"] = np.array(f["origin"]); t["e1"] = np.array(f["e1"]); t["e2"] = np.array(f["e2"])
        t["n"] = np.array(f["n"]); t["poly"] = Polygon(t["polygon"])
    return pads


def ring_sensors(t, k, r):
    """k sensors on a circle of radius r about the pad centre, the first pointing at the hub
    (towards the pan centre), each pulled inside the cell if it falls too close to the edge."""
    poly = t["poly"]
    hub = np.array(t["hub"]); a0 = np.arctan2(hub[1], hub[0])
    out = []
    inner = poly.buffer(-EDGE)
    for i in range(k):
        a = a0 + 2 * np.pi * i / k
        p = np.array([r * np.cos(a), r * np.sin(a)])
        while not inner.contains(Point(p)) and np.linalg.norm(p) > RING_MIN:
            p *= 0.95
        if inner.contains(Point(p)) and np.linalg.norm(p) >= RING_MIN - 1e-6:
            out.append(p)
    return out


def layout(pads, rule):
    """rule(t) -> list of local 2D sensor points; returns per-pad arrays."""
    return {t["pad"]: np.array(rule(t)).reshape(-1, 2) for t in pads}


def to3d(t, p2, depth):
    return t["O"] + p2[..., :1] * t["e1"] + p2[..., 1:] * t["e2"] - depth * t["n"]


def score(pads, sens, mag, n_hits=60):
    P, owner, normals = [], [], []
    for i, t in enumerate(pads):
        s = sens[t["pad"]]
        if len(s):
            P.append(to3d(t, s, COVER + DIE)); owner += [i] * len(s); normals.append(np.repeat(t["n"][None], len(s), 0))
    P = np.vstack(P); owner = np.array(owner); normals = np.vstack(normals)
    res = {}
    for i, t in enumerate(pads):
        c = t["poly"].centroid
        zone = sscale(t["poly"], 0.75, 0.75, origin=c)
        x0, y0, x1, y1 = zone.bounds
        seen = right = 0
        k = 0
        while k < n_hits:
            q = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            if not zone.contains(Point(q)):
                continue
            k += 1
            hit = to3d(t, q, 0.0)
            az = rng.uniform(0, 2 * np.pi); al = np.radians(rng.uniform(25, 50))
            d = np.cos(al) * (np.cos(az) * t["e1"] + np.sin(az) * t["e2"]) - np.sin(al) * t["n"]
            pole = 1 if rng.random() < 0.5 else -1          # left or right stick
            B = field3d(mag, hit + TIP_H * t["n"], pole * d, P)
            bz = np.abs(np.sum(B * normals, 1) + rng.normal(0, NOISE, len(P)))
            mine = bz[owner == i]
            seen += mine.size > 0 and mine.max() > B_TH
            right += owner[np.argmax(bz)] == i
        res[t["pad"]] = (seen / n_hits, right / n_hits)
    return res


LAYOUTS = {
    "1 per pad (centre)": lambda t: [(0.0, 0.0)],
    "centre + outer ring 3": lambda t: [(0.0, 0.0)] + (ring_sensors(t, 3, 26) if t["ring"] == "outer" else []),
    "centre + outer ring 4 + central ring 2": lambda t: [(0.0, 0.0)] + (
        ring_sensors(t, 4, 27) if t["ring"] == "outer" else ring_sensors(t, 2, 18) if t["ring"] == "central" else []),
    "centre + outer ring 6 + central ring 3": lambda t: [(0.0, 0.0)] + (
        ring_sensors(t, 6, 28) if t["ring"] == "outer" else ring_sensors(t, 3, 18) if t["ring"] == "central" else []),
}

def write_plan():
    pads = load()
    sizes = MT.disc_sizes()
    plans = []
    for t in pads:
        pl = plan_pad(t, sizes)
        plans.append(pl)
        print(f"{pl['pad']:4s} {pl['disc']:5s} piezo at {np.hypot(*pl['piezo']):4.1f} mm, "
              f"{len(pl['hall'])}/{pl['wanted']} sensors, centre one {np.hypot(*pl['hall'][0]):4.1f} mm off", flush=True)
    out = os.path.join(HERE, "..", "hardware", "hall_sensors.json")
    json.dump(plans, open(out, "w"), indent=1)
    print(f"wrote {os.path.relpath(out, HERE)}: {sum(len(p['hall']) for p in plans)} sensors")
    sens = {p["pad"]: np.array(p["hall"]) for p in plans}
    r = score(pads, sens, MAGNET)
    for ring in ("outer", "central", "inner"):
        v = np.array([r[t["pad"]] for t in pads if t["ring"] == ring])
        print(f"  {ring:8s} seen {v[:, 0].mean() * 100:3.0f}%  right {v[:, 1].mean() * 100:3.0f}%  "
              f"(worst pad seen {v[:, 0].min() * 100:3.0f}%)")
    draw(pads, plans)


def draw(pads, plans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon as MPoly
    fig, axs = plt.subplots(5, 6, figsize=(16, 14), constrained_layout=True)
    for ax, t, pl in zip(axs.ravel(), pads, plans):
        ax.add_patch(MPoly(np.array(t["polygon"]), closed=True, fc="#f4efe6", ec="k", lw=0.8))
        p = t["pose"]
        cav = MT.sh_rect(np.array([p["x"], p["y"]]), MT.CAV[0], MT.CAV[1], p["angle"])
        ax.add_patch(MPoly(np.array(cav.exterior.coords), closed=True, fc="#d0d8e8", ec="#506080", lw=0.6))
        d = MT.disc_sizes()[pl["disc"]][0]
        ax.add_patch(Circle(pl["piezo"], d / 2, fc="#e8c870", ec="#806020", lw=0.6, alpha=0.8))
        for i, q in enumerate(pl["hall"]):
            ax.add_patch(Circle(q, SKIN_POCKET_R, fc="#c03030" if i == 0 else "#e07050", ec="k", lw=0.5))
        ax.plot(0, 0, "k+", ms=5)
        ax.set_title(f"{t['pad']} {t['note']}: {len(pl['hall'])} Hall, {d:.0f} mm piezo", fontsize=8)
        ax.set_aspect("equal"); ax.autoscale_view(); ax.axis("off")
    for ax in axs.ravel()[len(pads):]:
        ax.axis("off")
    fig.suptitle("Hall sensors (red; dark = centre sensor), piezo (gold) and circuit cavity (blue) per pad, "
                 "in each pad's own plane; + = pad centre", fontsize=11)
    fig.savefig(os.path.join(HERE, "hall_layout.png"), dpi=110)
    print("wrote hall_layout.png")


MAGNET = "5x10 N52"

if __name__ == "__main__" and "--compare" not in sys.argv:
    write_plan()
elif __name__ == "__main__":
    pads = load()
    mags = sys.argv[1:] and [a for a in sys.argv[1:] if not a.startswith("--")] or ["6x3 N52", "6x6 N52"]
    for name, rule in LAYOUTS.items():
        sens = layout(pads, rule)
        n = sum(len(v) for v in sens.values())
        for mag in mags:
            r = score(pads, sens, mag)
            line = f"{name:42s} {n:3d} sensors  {mag}:"
            for ring in ("outer", "central", "inner"):
                v = np.array([r[t["pad"]] for t in pads if t["ring"] == ring])
                line += f"  {ring} seen {v[:,0].mean()*100:3.0f}% right {v[:,1].mean()*100:3.0f}%"
            print(line, flush=True)
