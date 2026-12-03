#!/usr/bin/env python3
"""Lay out the 29 piezo modules under the mock-up, from the real deepPan pad positions.

Rule (stage 2, cardboard):
  * each piezo is glued under its pad's centre;
  * outer and central pads: the module sits radially inside its piezo, OUT end towards
    the pan centre, IN end a few mm from the piezo;
  * inner pads (and any pad whose module would run into the centre): the module joins a
    stacked strip beside the mux, using the dovetails, and the piezo leads run to it.
The mux/Pico box sits under the pan centre.

Writes:  layout_modules.png  and  wire_lengths.csv  (cut lengths with 40 mm slack).

Stage 3 note: on the printed pan the module bolts straight onto each pad's mount base
(M2 bosses on the same 16 mm grid), so only the SIG/GND run to the mux changes.

Run from anywhere:  python stage2_mockup/hardware/layout.py
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "stage1_sticks", "host"))
from pan_geometry import load_pads  # noqa: E402

MOD_L, MOD_W = 42.0, 24.0   # module footprint (mm), from piezo_module.scad
PIEZO_D = 27.0              # Pi Hut large enclosed piezo / bare disc, approx.
MUX_BOX = (70.0, 45.0)      # Pico + 2 x CD74HC4067 tray, approx.
GAP = 4.0
SLACK = 40.0
STACK_R = 95.0              # modules whose centre would fall inside this radius go to the strip


def rect_corners(c, u, length, width):
    v = np.array([-u[1], u[0]])
    h, w = length / 2, width / 2
    return [c + u * h + v * w, c + u * h - v * w, c - u * h - v * w, c - u * h + v * w]


def main():
    pads = load_pads()
    order = sorted(pads, key=lambda k: ("OCI".index(k[0]), int(k[1:])))
    rows = []
    fig, ax = plt.subplots(figsize=(10, 10))
    ringc = {"outer": "#c53030", "central": "#2b6cb0", "inner": "#2f855a"}
    ax.add_patch(Circle((0, 0), 270, fc="none", ec="#222", lw=1.5))
    # mux box at the centre
    mw, mh = MUX_BOX
    ax.add_patch(Rectangle((-mw / 2, -mh / 2), mw, mh, fc="#e2e8f0", ec="#222", lw=1.5, zorder=3))
    ax.text(0, 0, "Pico 2 +\n2 x mux", ha="center", va="center", fontsize=8, zorder=4)
    strip = []
    for k in order:
        p = pads[k]
        c = np.array([p.centroid[0], p.centroid[2]])  # top view: x right, z up (O0 at top)
        r = np.linalg.norm(c)
        u = -c / r                                    # unit vector towards the centre
        piezo = c
        mod_c = piezo + u * (PIEZO_D / 2 + GAP + MOD_L / 2)
        col = ringc[p.ring]
        ax.add_patch(Circle(c, p.half_size, fc=col, alpha=0.12, ec=col))
        ax.add_patch(Circle(piezo, PIEZO_D / 2, fc="#ecc94b", ec="#975a16", lw=0.8, zorder=2))
        if np.linalg.norm(mod_c) < STACK_R:
            strip.append((k, piezo, col))
            continue
        out_pt = mod_c + u * MOD_L / 2
        in_pt = mod_c - u * MOD_L / 2
        ax.add_patch(Polygon(rect_corners(mod_c, u, MOD_L, MOD_W), fc="white", ec=col, lw=1.4, zorder=3))
        ang = np.degrees(np.arctan2(u[1], u[0]))
        ax.text(*mod_c, k, ha="center", va="center", fontsize=7, rotation=ang if abs(ang) <= 90 else ang - 180, zorder=4)
        target = np.clip(out_pt, [-mw / 2, -mh / 2], [mw / 2, mh / 2])
        ax.plot(*zip(out_pt, target), color="#2f855a", lw=0.8, zorder=1)
        rows.append([k, p.note + str(p.octave), "radial", round(np.linalg.norm(in_pt - piezo)), round(np.linalg.norm(target - out_pt) + SLACK)])
    # stacked strip beside the mux (dovetailed side by side), two columns either side
    for i, (k, piezo, col) in enumerate(strip):
        side = -1 if i % 2 == 0 else 1
        j = i // 2
        mod_c = np.array([side * (mw / 2 + 6 + MOD_L / 2), mh / 2 - MOD_W / 2 - j * (MOD_W + 1)])
        u = np.array([-side, 0.0])
        ax.add_patch(Polygon(rect_corners(mod_c, u, MOD_L, MOD_W), fc="white", ec=col, lw=1.4, zorder=3))
        ax.text(*mod_c, k, ha="center", va="center", fontsize=7, zorder=4)
        in_pt = mod_c - u * MOD_L / 2
        ax.plot(*zip(piezo, in_pt), color="#c53030", lw=0.8, ls="--", zorder=1)
        out_pt = mod_c + u * MOD_L / 2
        rows.append([k, pads[k].note + str(pads[k].octave), "strip", round(np.linalg.norm(in_pt - piezo) + 20), round(SLACK)])
        _ = out_pt
    ax.set_xlim(-290, 290)
    ax.set_ylim(-290, 290)
    ax.set_aspect("equal")
    ax.set_title("Module layout under the mock-up (top view, mm): radial modules point OUT to the mux;\n"
                 "inner and central-ring modules that would crowd the centre stack in dovetailed strips beside it",
                 fontsize=10, loc="left")
    ax.text(-285, -285, "yellow: piezo under each pad centre   white: module   green: SIG/GND to mux   red dashed: piezo leads to a strip module",
            fontsize=7.5, color="#444")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "layout_modules.png"), dpi=170)
    with open(os.path.join(HERE, "wire_lengths.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pad", "note", "placement", "piezo_lead_mm", "sig_gnd_lead_mm"])
        w.writerows(sorted(rows, key=lambda r: ("OCI".index(r[0][0]), int(r[0][1:]))))
    print(f"{len(rows)} modules: {sum(r[2] == 'radial' for r in rows)} radial, {sum(r[2] == 'strip' for r in rows)} in strips")


if __name__ == "__main__":
    main()
