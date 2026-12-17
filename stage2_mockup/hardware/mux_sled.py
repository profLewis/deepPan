#!/usr/bin/env python3
"""Mux sleds and hub sled for the stage 2 pad controller with Hall sensors (16 Dec 2026).

Replaces the 3 stacked mux_box.scad boxes: 10 muxes now (3 piezo, 7 Hall), see ../hall/HALL.md.
Each mux breakout (TS-YM-305 style, 41 x 18.5 mm) plugs onto a stripboard FILTER CARD
(CARD below) that carries the per-channel RC filters (Hall cards) or plain links (P-O, P-C piezo cards). The P-I card carries the
inner pads' peak-hold circuits (1k, 1N4728, 1N4148, 10 nF || 1M on channels 0-4): their tiles only
have a junction cavity (make_tiles.CAV_JUNCTION).
Each card sits in an open-top printed SLED:

  * 4 posts for the card (M2 x 6 self-tappers through 2.2 mm holes drilled in the card corners)
  * front wall: a comb of 16 numbered slots (one per mux channel, 2.54 mm pitch, the card's input
    strips) that the pad wires drop into from above; outside it a tie bar for the ribbons
  * back wall: a notch for the 8-wire control lead to the hub (GND 3V3 EN S0-S3 SIG)
  * side wall: a notch for the Hall supply pair (3V3H, GND) from the hub sled
  * 2 ears with countersunk M3 holes to screw it to the bottom plate (or M3 heat-set inserts)
  * its name, ADC line and EN line engraved on the back wall, and each pad's channels on the floor

The HUB SLED holds the Pico 2 (4 posts on its 47 x 11.4 mm hole grid), 2 AMS1117-3.3 regulator
modules (one per Hall supply rail), a 5 V input terminal and a small bus card, each in a pocket
with cable-tie slots. Module sizes vary: measure yours and edit the numbers below.

Usage:  python mux_sled.py        # print/mux_sleds/*.3mf, renders/mux_sleds.png, ../hall/hall_channels.csv
"""
import csv
import json
import os

import numpy as np
from manifold3d import CrossSection, Manifold

from make_tiles import text_cs, to_trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "print", "mux_sleds")
HALL = os.path.join(HERE, "hall_sensors.json")

# ---------------- parts (measure yours) ----------------
CARD = (46.0, 46.0, 1.6)    # stripboard filter card: x along the comb, y front to back, thickness.
                            # 46 x 46 (17 Dec): 4 cards from a 95 x 127 board whichever way its
                            # strips run (2 x 46 + saw cuts in 95). Channel strips run front to back.
CARD_HOLE_IN = 3.0          # card corner holes this far in from each edge
PITCH = 2.54
COMB_X0 = (CARD[0] - 15 * PITCH) / 2   # channel 0 input strip, from the card's left edge
PICO = (51.0, 21.0, (47.0, 11.4), 2.1)    # Pico 2: L, W, hole grid, hole diameter
REG = (23.0, 12.0)          # AMS1117-3.3 module pocket (blue 3-pin modules are about 22 x 11)
TERM = (11.0, 8.5)          # 2-way 5.08 mm screw terminal for the 5 V supply
BUS = (40.0, 26.0)          # bus card: 5V, 3V3H_A, 3V3H_B, GND rails (stripboard)
# ---------------------------------------------------------
CLR = 0.6                   # card to wall
WALL, FLOOR = 2.0, 2.0
POST_H = 4.0                # card underside above the floor (room for solder tails)
WALL_H = FLOOR + POST_H + CARD[2] + 6.0
EAR = 8.0
M3_CS = (3.4, 6.6)          # countersunk M3: hole, head diameter

SLEDS = [  # name, ADC line, EN line, what it reads
    ("P-O", "ADC0 GP26", "EN0", "piezo O0-O11"),
    ("P-C", "ADC0 GP26", "EN1", "piezo C0-C11"),
    ("P-I", "ADC0 GP26", "EN2", "piezo I0-I4"),
    ("H-O0", "ADC1 GP27", "EN0", "Hall O0 O1 O2"),
    ("H-O1", "ADC1 GP27", "EN1", "Hall O3 O4 O5"),
    ("H-O2", "ADC1 GP27", "EN2", "Hall O6 O7 O8"),
    ("H-O3", "ADC1 GP27", "EN3", "Hall O9 O10 O11"),
    ("H-C0", "ADC2 GP28", "EN0", "Hall C0-C4"),
    ("H-C1", "ADC2 GP28", "EN1", "Hall C5-C9"),
    ("H-C2", "ADC2 GP28", "EN2", "Hall C10 C11 I0-I4"),
]


def channel_map():
    """(sled, channel) -> what is wired there, for every channel of every mux."""
    hall = {h["pad"]: len(h["hall"]) for h in json.load(open(HALL))}
    slots = {"outer": 5, "central": 3, "inner": 1}
    ring = lambda p: {"O": "outer", "C": "central", "I": "inner"}[p[0]]
    groups = {
        "P-O": [f"O{i}" for i in range(12)], "P-C": [f"C{i}" for i in range(12)], "P-I": [f"I{i}" for i in range(5)],
        "H-O0": ["O0", "O1", "O2"], "H-O1": ["O3", "O4", "O5"], "H-O2": ["O6", "O7", "O8"], "H-O3": ["O9", "O10", "O11"],
        "H-C0": [f"C{i}" for i in range(5)], "H-C1": [f"C{i}" for i in range(5, 10)],
        "H-C2": ["C10", "C11", "I0", "I1", "I2", "I3", "I4"],
    }
    spare = {"H-O0": "3V3H_A / 2 (rail monitor)", "H-C0": "3V3H_B / 2 (rail monitor)",
             "H-O1": "GND (reference)", "H-C1": "GND (reference)"}
    rows = []
    for name, adc, en, _ in SLEDS:
        ch = 0
        for p in groups[name]:
            if name.startswith("P"):
                rows.append((name, adc, en, ch, p, "piezo", "")); ch += 1
            else:
                for k in range(slots[ring(p)]):
                    used = k < hall[p]
                    rows.append((name, adc, en, ch, p, f"H{k}" if used else f"H{k} (not fitted)", ""))
                    ch += 1
        while ch < 16:
            what = spare.get(name, "GND (unused)") if ch == 15 else "GND (unused)"
            rows.append((name, adc, en, ch, "", what, "")); ch += 1
    return rows, groups


def box(x0, y0, z0, x1, y1, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def cyl(x, y, z0, h, r, n=32):
    return Manifold.cylinder(h, r, r, n).translate((x, y, z0))


def text_on_wall(s, size, x, z, y_face, depth=0.6, outward=-1):
    """Text engraved into a wall face that faces -y (outward=-1) or +y (outward=+1)."""
    t = Manifold.extrude(text_cs(s, size, (0, 0), 0, mirror=False), depth + 1)   # in xy, up z
    t = t.rotate((90, 0, 0)) if outward < 0 else t.rotate((-90, 0, 180))
    return t.translate((x, y_face + (depth if outward < 0 else -depth), z))


def ears(Lx, Ly):
    """Mounting ears on both ends with countersunk M3 holes; returns (solid, cuts)."""
    solid, cuts = Manifold(), Manifold()
    for x in (-EAR, Lx):
        solid += box(x, Ly / 2 - 7, 0, x + EAR, Ly / 2 + 7, FLOOR + 1.0)
        cx = x + EAR / 2
        cuts += cyl(cx, Ly / 2, -1, 10, M3_CS[0] / 2)
        cuts += Manifold.cylinder(M3_CS[1] / 2 - M3_CS[0] / 2 + 0.01, M3_CS[0] / 2, M3_CS[1] / 2, 32).translate(
            (cx, Ly / 2, FLOOR + 1.0 - (M3_CS[1] - M3_CS[0]) / 2))
    return solid, cuts


def sled(name, adc, en, what, chans):
    Lx = CARD[0] + 2 * CLR + 2 * WALL
    Ly = CARD[1] + 2 * CLR + 2 * WALL
    m = box(0, 0, 0, Lx, Ly, WALL_H) - box(WALL, WALL, FLOOR, Lx - WALL, Ly - WALL, WALL_H + 1)
    e, ecut = ears(Lx, Ly)
    m += e
    cx0, cy0 = WALL + CLR, WALL + CLR                  # card corner
    for dx in (CARD_HOLE_IN, CARD[0] - CARD_HOLE_IN):
        for dy in (CARD_HOLE_IN, CARD[1] - CARD_HOLE_IN):
            m += cyl(cx0 + dx, cy0 + dy, FLOOR - 0.01, POST_H + 0.01, 2.5)
            m -= cyl(cx0 + dx, cy0 + dy, FLOOR + 0.5, POST_H, 0.8, 16)    # M2 self-tapper pilot
    zc = FLOOR + POST_H + CARD[2] + 0.8                # comb slots bottom: just above the card
    for i in range(16):
        x = cx0 + COMB_X0 + i * PITCH
        m -= box(x - 0.65, -1, zc, x + 0.65, WALL + 1, WALL_H + 1)
        m -= text_on_wall(str(i), 1.6, x, zc - 2.4, 0.0)
    # tie bar outside the comb: a rail on two legs, a cable tie passes under it
    m += box(cx0 + 2, -6, 0, cx0 + CARD[0] - 2, -4, 3.0) + box(cx0 + 2, -6, 0, cx0 + 4, -0.01, 3.0)
    m += box(cx0 + CARD[0] - 4, -6, 0, cx0 + CARD[0] - 2, -0.01, 3.0)
    m -= box(cx0 + 4, -4.01, -1, cx0 + CARD[0] - 4, 0.0, 1.6)
    # back wall: control lead notch; side wall: supply pair notch (Hall cards)
    m -= box(Lx / 2 - 11, Ly - WALL - 1, zc, Lx / 2 + 11, Ly + 1, WALL_H + 1)
    if name.startswith("H"):
        m -= box(Lx - WALL - 1, Ly / 2 - 4, zc, Lx + 1, Ly / 2 + 4, WALL_H + 1)
    m -= ecut
    # labels: back wall outside, and the floor's channel ranges per pad
    m -= text_on_wall(f"{name}  {adc}  {en}", 2.6, Lx / 2, 2.0, Ly, outward=+1)
    y = cy0 + CARD[1] - 9
    for line in chans:
        m -= Manifold.extrude(text_cs(line, 2.4, (Lx / 2, y), 0, mirror=False), 1.0).translate((0, 0, FLOOR - 0.5))
        y -= 4.0
    return m


def hub_sled():
    Lx, Ly = 112.0, 64.0
    m = box(0, 0, 0, Lx, Ly, FLOOR + 3) - box(WALL, WALL, FLOOR, Lx - WALL, Ly - WALL, FLOOR + 4)
    e, ecut = ears(Lx, Ly)
    m += e
    # Pico 2, left: 4 posts
    px, py = 6 + PICO[0] / 2, 6 + PICO[1] / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = px + sx * PICO[2][0] / 2, py + sy * PICO[2][1] / 2
            m += cyl(x, y, FLOOR - 0.01, 4.01, 2.4)
            m -= cyl(x, y, FLOOR + 0.5, 4.0, 0.85, 16)
    m -= Manifold.extrude(text_cs("PICO 2  (USB this end)", 2.4, (px, py + PICO[1] / 2 + 4), 0, mirror=False), 1.0).translate((0, 0, FLOOR - 0.5))
    # regulator pockets and the terminal: low fences, tie slots through the floor
    def pocket(x, y, w, h, label):
        nonlocal m
        m += box(x - w / 2 - 1.6, y - h / 2 - 1.6, FLOOR - 0.01, x + w / 2 + 1.6, y + h / 2 + 1.6, FLOOR + 3)
        m -= box(x - w / 2, y - h / 2, FLOOR, x + w / 2, y + h / 2, FLOOR + 4)
        for sx in (-1, 1):
            m -= box(x + sx * w / 4 - 1.5, y - h / 2 - 4.5, -1, x + sx * w / 4 + 1.5, y - h / 2 - 2.4, FLOOR + 1)
            m -= box(x + sx * w / 4 - 1.5, y + h / 2 + 2.4, -1, x + sx * w / 4 + 1.5, y + h / 2 + 4.5, FLOOR + 1)
        m -= Manifold.extrude(text_cs(label, 2.2, (x, y), 0, mirror=False), 1.0).translate((0, 0, FLOOR - 0.5))
    pocket(76, 13, REG[0], REG[1], "3V3H_A")
    pocket(76, 32, REG[0], REG[1], "3V3H_B")
    pocket(100, 13, TERM[0], TERM[1], "5V")
    # bus card on 4 posts
    bx, by = 30, 46
    for dx in (-BUS[0] / 2 + 3, BUS[0] / 2 - 3):
        for dy in (-BUS[1] / 2 + 3, BUS[1] / 2 - 3):
            if by + dy < Ly - WALL - 2:
                m += cyl(bx + dx, by + dy - 6, FLOOR - 0.01, 4.01, 2.4)
                m -= cyl(bx + dx, by + dy - 6, FLOOR + 0.5, 4.0, 0.8, 16)
    m -= ecut
    # notches for leads in the long walls
    m -= box(60, -1, FLOOR + 0.8, 108, WALL + 1, FLOOR + 4)
    m -= box(4, Ly - WALL - 1, FLOOR + 0.8, 100, Ly + 1, FLOOR + 4)
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, groups = channel_map()
    out_csv = os.path.join(HERE, "..", "hall", "hall_channels.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sled", "adc", "en", "channel", "pad", "signal", "note"])
        w.writerows(rows)
    parts = {}
    for name, adc, en, what in SLEDS:
        chans = []
        for p in groups[name]:
            cs = [r[3] for r in rows if r[0] == name and r[4] == p]
            chans.append(f"{p}: {cs[0]}" + (f"-{cs[-1]}" if len(cs) > 1 else ""))
        lines = [" ".join(chans[i:i + 4]) for i in range(0, len(chans), 4)]
        m = sled(name, adc, en, what, lines)
        to_trimesh(m).export(os.path.join(OUT, f"mux_sled_{name}.3mf"))
        parts[name] = m
        bb = m.bounding_box()
        print(f"{name:5s} {adc} {en}: {what:20s} {bb[3] - bb[0]:5.1f} x {bb[4] - bb[1]:5.1f} x {bb[5] - bb[2]:4.1f} mm, "
              f"{m.volume() / 1000 * 1.24:4.1f} g, genus {m.genus()}")
    h = hub_sled()
    to_trimesh(h).export(os.path.join(OUT, "hub_sled.3mf"))
    bb = h.bounding_box()
    print(f"hub sled: {bb[3] - bb[0]:5.1f} x {bb[4] - bb[1]:5.1f} mm, {h.volume() / 1000 * 1.24:4.1f} g")
    print(f"wrote {os.path.relpath(OUT, HERE)}/ and {os.path.relpath(out_csv, HERE)}")
    render(parts, h)


def zbuffer(tm, size=900, elev=35, azim=-60, base=(0.62, 0.72, 0.86)):
    """Shaded orthographic image of a mesh with a real depth buffer (matplotlib can't sort faces)."""
    e, a = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # towards the eye
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(view, right)
    V = tm.vertices - tm.bounds.mean(axis=0)
    P = np.stack([V @ right, V @ up, V @ view], axis=1)
    span = np.abs(P[:, :2]).max() * 1.05
    px = (P[:, 0] / span + 1) * size / 2
    py = (1 - P[:, 1] / span) * size / 2
    light = view * 0.6 + up * 0.5 + right * -0.3; light /= np.linalg.norm(light)
    n = tm.face_normals
    shade = 0.3 + 0.7 * np.abs(n @ light)
    img = np.ones((size, size, 3)); depth = np.full((size, size), -np.inf)
    for f, s_ in zip(tm.faces, shade):
        x, y, z = px[f], py[f], P[f, 2]
        x0, x1 = max(int(x.min()), 0), min(int(np.ceil(x.max())), size - 1)
        y0, y1 = max(int(y.min()), 0), min(int(np.ceil(y.max())), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(d) < 1e-12:
            continue
        w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
        w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        m &= zz > sub
        sub[m] = zz[m]
        img[y0:y1 + 1, x0:x1 + 1][m] = np.clip(np.array(base) * s_ + 0.08, 0, 1)
    return img


def render(parts, hub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (title, m) in zip(axs, [("mux sled H-O0 (Hall, outer pads O0-O2)", parts["H-O0"]),
                                    ("mux sled P-O (piezo, outer ring)", parts["P-O"]), ("hub sled", hub)]):
        ax.imshow(zbuffer(to_trimesh(m))); ax.set_title(title, fontsize=10); ax.set_axis_off()
    fig.tight_layout()
    p = os.path.join(HERE, "renders", "mux_sleds.png")
    fig.savefig(p, dpi=110)
    print(f"wrote {os.path.relpath(p, HERE)}")


if __name__ == "__main__":
    main()
