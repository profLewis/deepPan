#!/usr/bin/env python3
"""Wiring diagrams for the stage 2 Hall + piezo pad controller (16 Dec 2026).

    python hall_circuit.py   # hall_pad_wiring.png, hall_hub_wiring.png, hall_lid_wiring.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"3v3h": "#c03030", "gnd": "#222222", "sig": "#2060c0", "pz": "#c08000", "ctl": "#30a060", "5v": "#e07000"}


def box(ax, x, y, w, h, text, fc="#f2f2f2", ec="#444", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else None)


def wire(ax, pts, c, lw=1.4, label=None, lx=None, ly=None, fs=7):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round")
    if label:
        ax.text(lx if lx is not None else xs[0], ly if ly is not None else ys[0] + 0.12, label, color=c, fontsize=fs)


def pad_figure():
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.set_title("One pad (outer pads: 5 Hall sensors H0-H4; central 3; inner 1). Everything left of the "
                 "dashed line is in the pad; right of it, the hub.", fontsize=10)
    # skin + sensors
    box(ax, 0.2, 5.4, 4.6, 1.5, "SKIN (PLA, TPU top)\nsensor pocket under each Hall position:\n"
        "seat 4.4 x 3.4 mm, 1.0 mm PLA over the sensor", fc="#f4efe6", fs=8)
    for k in range(3):
        x = 0.6 + k * 1.4
        box(ax, x, 3.9, 1.1, 1.0, f"H{k}\nDRV5055A1\nTO-92", fc="#ffd8d0", fs=7)
        ax.text(x + 0.55, 3.72, "1 VCC  2 GND  3 OUT", ha="center", fontsize=5.5)
        ax.text(x + 0.55, 5.05, "100 nF across\nVCC-GND at the legs", ha="center", fontsize=5.5, color="#555")
    ax.text(4.75, 4.4, "...", fontsize=14)
    # piezo
    box(ax, 0.6, 1.0, 1.6, 1.0, "piezo disc\n27 mm (20 inner)\nglued in skin", fc="#f3e1a8", fs=7)
    # lid board
    box(ax, 5.4, 0.6, 3.4, 5.0, "", fc="#e8eef6", ec="#506080")
    ax.text(7.1, 5.35, "LID BOARD (tile cavity)", ha="center", fontsize=8, weight="bold")
    ax.text(7.1, 4.9, "3V3H bus      GND bus", ha="center", fontsize=7)
    ax.text(7.1, 1.85, "piezo peak-hold (unchanged; inner\npads: on the hub P-I card):\n1 kOhm, 1N4728 zener, 1N4148,\n10 nF || 1 MOhm", ha="center", fontsize=7)
    # wires sensor -> lid
    for k in range(3):
        x = 0.6 + k * 1.4
        wire(ax, [(x + 0.25, 3.9), (x + 0.25, 3.45 - k * 0.1), (5.4, 3.45 - k * 0.1)], COL["3v3h"], lw=1)   # pin 1 VCC
        wire(ax, [(x + 0.55, 3.9), (x + 0.55, 3.05 - k * 0.1), (5.4, 3.05 - k * 0.1)], COL["gnd"], lw=1)    # pin 2 GND
        wire(ax, [(x + 0.85, 3.9), (x + 0.85, 2.65 - k * 0.1), (5.4, 2.65 - k * 0.1)], COL["sig"])          # pin 3 OUT
    ax.text(0.3, 2.25, "3 x 30 AWG per sensor (VCC red, GND black, OUT blue), down the tile's 5.2 mm hole", fontsize=7, color="#555")
    wire(ax, [(2.2, 1.5), (5.4, 1.5)], COL["pz"], label="red", lx=2.5, ly=1.6)
    wire(ax, [(2.2, 1.2), (5.4, 1.2)], COL["gnd"], label="black", lx=2.5, ly=0.9)
    # ribbon
    pins = [("1", "3V3H", "3v3h"), ("2", "GND", "gnd"), ("3", "H0", "sig"), ("4", "H1", "sig"), ("5", "H2", "sig"),
            ("6", "H3", "sig"), ("7", "H4", "sig"), ("8", "GND", "gnd"), ("9", "PZ (node B; inner: raw)", "pz"), ("10", "GND", "gnd")]
    ax.text(9.95, 6.55, "10-way ribbon, pad to hub\n(28 AWG; soldered at the lid)", ha="center", fontsize=8, weight="bold")
    for i, (n, s, c) in enumerate(pins):
        y = 6.0 - i * 0.52
        wire(ax, [(8.8, y), (11.0, y)], COL[c], lw=1.8)
        ax.text(9.0, y + 0.08, f"{n}  {s}", fontsize=7, color=COL[c])
    ax.plot([11.2, 11.2], [0.3, 7.0], "k--", lw=0.8)
    # hub end
    box(ax, 11.4, 4.4, 1.5, 1.6, "Hall sled\nRC filter per\nchannel:\n1 kOhm series,\n100 nF to GND\n-> mux Cn", fc="#dff0e4", fs=6.5)
    box(ax, 11.4, 1.1, 1.5, 1.6, "piezo sled\nPZ -> mux Cn\n(no filter: the\n10 nF holds it;\nP-I: peak-hold\nfor I0-I4 here)", fc="#fbefd0", fs=6.5)
    box(ax, 11.4, 2.9, 1.5, 1.2, "hub sled\nbus card:\n3V3H_A or _B,\nGND", fc="#f6d6d6", fs=6.5)
    ax.text(0.2, 0.25, "Sensor face: branded side up, toward the stick. DRV5055: B > 0 (output rises) for a SOUTH pole at the "
            "branded face. Right stick N-out reads DOWN, left stick S-out reads UP (the firmware learns the sign).",
            fontsize=7.5)
    fig.savefig(os.path.join(HERE, "hall_pad_wiring.png"), dpi=130, bbox_inches="tight")


def hub_figure():
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13); ax.set_ylim(-0.3, 8); ax.axis("off")
    ax.set_title("Hub: Pico 2, 10 x CD74HC4067 on 3 ADC lines, 2 Hall supply rails", fontsize=11)
    box(ax, 0.2, 6.7, 1.8, 0.9, "5 V 2 A supply\n(in at control box)", fc="#ffe6cc")
    box(ax, 2.6, 7.3, 2.6, 0.55, "AMS1117-3.3 A -> 3V3H_A (outer pads, 60 sensors)", fc="#f6d6d6", fs=6.5)
    box(ax, 2.6, 6.65, 2.6, 0.55, "AMS1117-3.3 B -> 3V3H_B (central + inner, 41)", fc="#f6d6d6", fs=6.5)
    wire(ax, [(2.0, 7.15), (2.6, 7.57)], COL["5v"]); wire(ax, [(2.0, 7.15), (2.6, 6.92)], COL["5v"])
    box(ax, 0.2, 2.2, 2.6, 3.6, "PICO 2\n\nGP10-13: S0-S3 (all muxes)\nGP14: EN0  GP15: EN1\nGP16: EN2  GP17: EN3\n"
        "GP26 ADC0: piezo line\nGP27 ADC1: Hall outer line\nGP28 ADC2: Hall C+I line\n\n3V3(OUT): mux VCC\nVSYS <- 5 V via 1N5817\n"
        "GP4/GP5 UART1: hits -> control box\nUSB: flashing + logging\nGP0/GP1 UART0: spare (ESB XIAO)", fc="#e3ecfa", fs=7)
    wire(ax, [(1.1, 6.7), (1.1, 5.8)], COL["5v"], label=" 5 V", lx=1.15, ly=6.2)
    box(ax, 6.0, 6.75, 4.2, 1.05, "CONTROL BOX (in the wall): 2nd Pico 2 on the Pico Audio board\n"
        "plays each hit, OLED + knob, USB-MIDI to the computer\n"
        "lead (GX16-10): 5 V x2, GND x2, hub GP4 TX -> box GP1 RX,\nbox GP0 TX -> hub GP5 RX (1 Mbaud), 4 spare",
        fc="#ede3fa", fs=6.5)
    wire(ax, [(6.0, 7.0), (5.5, 7.0), (5.5, 6.62), (2.45, 6.62), (2.45, 5.0), (2.8, 5.0)], "#7a4fb5", lw=1.4)
    lines = [("ADC0 GP26  (piezo)", ["P-O\nEN0\nO0-O11", "P-C\nEN1\nC0-C11", "P-I\nEN2\nI0-I4"], COL["pz"], 5.4),
             ("ADC1 GP27  (Hall, outer)", ["H-O0\nEN0\nO0-O2", "H-O1\nEN1\nO3-O5", "H-O2\nEN2\nO6-O8", "H-O3\nEN3\nO9-O11"], COL["sig"], 3.6),
             ("ADC2 GP28  (Hall, central + inner)", ["H-C0\nEN0\nC0-C4", "H-C1\nEN1\nC5-C9", "H-C2\nEN2\nC10 C11\nI0-I4"], COL["sig"], 1.8)]
    for title, muxes, c, y in lines:
        ax.text(3.4, y + 1.05, title, fontsize=8, weight="bold", color=c)
        wire(ax, [(2.8, 2.6 + (y - 1.8) * 0.8), (3.3, 2.6 + (y - 1.8) * 0.8), (3.3, y - 0.25), (12.6, y - 0.25)], c, lw=2)
        for i, mname in enumerate(muxes):
            x = 3.6 + i * 2.25
            box(ax, x, y - 0.05, 1.9, 1.0, mname, fc="#dff0e4" if "H" in mname[:1] else "#fbefd0", fs=7)
            wire(ax, [(x + 0.95, y - 0.05), (x + 0.95, y - 0.25)], c, lw=1.2)
    ax.text(3.4, 0.9, "Every mux: S0-S3 shared (GP10-13); its EN to the EN line shown (low = on; one EN line "
            "enables one mux on each ADC line); VCC 3.3 V from the Pico, 100 nF at each mux; unused channels to GND.\n"
            "Spare C15: H-O0 reads 3V3H_A/2 and H-C0 reads 3V3H_B/2 (10k/10k dividers) for ratiometric correction; "
            "H-O1 and H-C1 read GND.\nPiezo and Hall channels never share an ADC line: the Hall outputs (1.65 V at rest) "
            "would charge the piezo peak-hold caps through the line's capacitance.\n"
            "Scan: for EN0..EN3, for ch 0..15: set S, wait 3 us, read GP26, GP27, GP28 -> 64 steps, ~0.6 ms per full scan.",
            fontsize=7.2, va="top")
    fig.savefig(os.path.join(HERE, "hall_hub_wiring.png"), dpi=130, bbox_inches="tight")


def lid_figure():
    """The lid board of an outer or central pad, to scale (make_tiles.py constants), seen from
    above (the side the parts lie on): where every wire is soldered (step H3)."""
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "hardware"))
    import make_tiles as MT
    from matplotlib.patches import Rectangle, Circle
    fig, ax = plt.subplots(figsize=(13, 6.4))
    W, H = MT.CAV
    ax.add_patch(Rectangle((-W / 2 - MT.CAV_WALL, -H / 2 - MT.CAV_WALL), W + 2 * MT.CAV_WALL, H + 2 * MT.CAV_WALL,
                           fc="#e8eef8", ec="#556", lw=1.2))
    ax.add_patch(Rectangle((-W / 2, -H / 2), W, H, fc="none", ec="#889", lw=0.8, ls="--"))
    for (u, v, l, w, _), name in zip(MT.TROUGHS, ["R1 1k", "D1 1N4148", "Z1 1N4728", "R2 1M", "signal row", "GND bus (bare tinned wire)"]):
        ax.add_patch(Rectangle((u - l / 2, v - w / 2), l, w, fc="#c9d3e6" if "row" not in name and "bus" not in name else
                               ("#c08000" if "signal" in name else "#333"), ec="none", alpha=0.9 if "bus" in name or "row" in name else 1))
        if "row" not in name and "bus" not in name:
            ax.text(u, v + (w / 2 + 0.6 if v >= 0 else -w / 2 - 1.1), name, ha="center", fontsize=8)
    ax.text(-W / 2, -H / 2 - MT.CAV_WALL - 0.6, "GND bus (along the bottom): ribbon pins 2, 8, 10 and every sensor's GND", fontsize=8, va="top")
    ax.add_patch(Circle(MT.CAP[:2], MT.CAP[2] / 2, fc="#c9d3e6", ec="none"))
    ax.text(MT.CAP[0], MT.CAP[1], "C1\n10 nF", ha="center", va="center", fontsize=7)
    for u, v in MT.WELLS:
        ax.add_patch(Rectangle((u - 1.5, v - 1.5), 3, 3, fc="none", ec="#a33", lw=1))
    u, v, l, w = MT.V3H_WELL
    ax.add_patch(Rectangle((u - l / 2, v - w / 2), l, w, fc="#f3c4c4", ec=COL["3v3h"], lw=1.4))
    ax.add_patch(Circle(MT.POST[:2], MT.POST[2] / 2 + 0.3, fc="#bbb", ec="#555"))
    ax.text(MT.POST[0], MT.POST[1] - 2.0, "post", ha="center", fontsize=7)
    ax.text(MT.X_IN - 3.2, MT.SIG_V, "piezo red\n(IN)", ha="right", va="center", fontsize=8, color=COL["pz"])
    ax.text(MT.X_IN - 3.2, MT.GND_V, "piezo black", ha="right", va="center", fontsize=8)
    # ribbon in through the OUT-end notch, fanned out
    x0 = W / 2 + MT.CAV_WALL
    ax.add_patch(Rectangle((x0 - 0.2, -MT.RIBBON_NOTCH / 2), 0.4, MT.RIBBON_NOTCH, fc="white", ec="#556", ls=":"))
    pins = [("1 3V3H", COL["3v3h"], (u, v)), ("2 GND", COL["gnd"], (18.5, MT.GND_V)), ("3 H0", COL["sig"], None),
            ("4 H1", COL["sig"], None), ("5 H2", COL["sig"], None), ("6 H3", COL["sig"], None), ("7 H4", COL["sig"], None),
            ("8 GND", COL["gnd"], (18.8, MT.GND_V)), ("9 PZ", COL["pz"], (MT.X_OUT, MT.SIG_V)), ("10 GND", COL["gnd"], (19.1, MT.GND_V))]
    for i, (name, c, dest) in enumerate(pins):
        y = 5.7 - i * 1.27
        ax.plot([38, 30], [y, y], color=c, lw=1.6)
        ax.text(38.3, y, name + ("" if dest is not None else "  -> splice to that sensor's OUT wire"), va="center", fontsize=8, color=c)
        if dest is not None:
            ax.plot([30, 24, dest[0]], [y, dest[1] + (0.0 if dest[1] > -4 else -0.0), dest[1]], color=c, lw=1.2)
    ax.annotate("3V3H well: ribbon pin 1\n+ every sensor's VCC", xy=(u, v - w / 2), xytext=(22, -10.5), fontsize=7.5,
                color=COL["3v3h"], arrowprops=dict(arrowstyle="-", color=COL["3v3h"], lw=0.8))
    ax.text(38, 7.4, "10-way ribbon\nto the hub", ha="left", fontsize=9, weight="bold")
    ax.text(-W / 2, -H / 2 - MT.CAV_WALL - 6.0,
            "Lid board, outer and central pads, seen from above, to scale (mm). Sensor wires come in through channels in "
            "the tile's underside; the ribbon through the 13.6 mm notch at the OUT end (roll it to pass the bowl's 6 mm hole).\n"
            "Inner pads (I0-I4): no lid board. Their junction lid is plain; splice the ribbon straight to the piezo "
            "and sensor wires, and the peak-hold circuit is on the hub's P-I card.", fontsize=8, va="top")
    ax.set_xlim(-26, 70); ax.set_ylim(-17, 9)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Lid board with Hall sensors: where every wire is soldered", fontsize=11)
    fig.savefig(os.path.join(HERE, "hall_lid_wiring.png"), dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    pad_figure()
    hub_figure()
    lid_figure()
    print("wrote hall_pad_wiring.png, hall_hub_wiring.png, hall_lid_wiring.png")
