#!/usr/bin/env python3
"""template.pdf (print at 100 %, A4 landscape: where the sensors go) and wiring.png, wiring_no_mux.png."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import rig

R, K, B, G, O = "#c03030", "#222222", "#2060c0", "#2a9050", "#e07000"


def template():
    fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    x0 = (rig.OUTLINE["C3"][:, 0].min() + rig.OUTLINE["O3"][:, 0].max()) / 2
    ax.set_xlim(x0 - 148.5, x0 + 148.5); ax.set_ylim(-105, 105)
    for p, o in rig.OUTLINE.items():
        ax.plot(*o.T, "k", lw=0.8)
        ax.text(*(rig.OFFSET[p] + [8, -33 if p == "O3" else -28]), p, fontsize=20, weight="bold", ha="center")
    for i, (name, _, (x, y)) in enumerate(rig.SENSORS):
        ax.add_patch(Rectangle((x - 2, y - 1.6), 4, 3.2, fc="#ffd8d0", ec=R, lw=0.8))
        ax.plot([x - 5, x + 5], [y, y], color=R, lw=0.3); ax.plot([x, x], [y - 5, y + 5], color=R, lw=0.3)
        for dx, c in ((-1.27, R), (0, K), (1.27, B)):
            ax.plot([x + dx] * 2, [y - 1.6, y - 5], color=c, lw=0.8)
        ax.text(x + 4, y + 2.5, f"C{i}  {name}", fontsize=8)
    ax.plot([x0 - 50, x0 + 50], [-88, -88], "k", lw=1)
    for d in (-50, 50):
        ax.plot([x0 + d] * 2, [-90, -86], "k", lw=1)
    ax.text(x0, -86, "this line must measure 100 mm: print at 100 %, not 'fit to page'", ha="center", fontsize=8)
    ax.text(x0, 90, "deepPan one-stick rig, seen from above. Body centred on each cross, MARKED (55A1) face UP, legs towards you:\n"
            "red = 1 VCC, black = 2 GND, blue = 3 OUT. Punch the legs through and wire underneath.", ha="center", fontsize=9)
    fig.savefig(os.path.join(rig.HERE, "template.pdf")); plt.close(fig)


def wiring():
    fig, ax = plt.subplots(figsize=(14, 8.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 8.2); ax.axis("off")

    def box(x, y, w, h, fc):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="#444", lw=1.2))

    def w(pts, c, lw=1.6):
        ax.plot(*zip(*pts), color=c, lw=lw, solid_capstyle="round")

    def dot(x, y, c):
        ax.plot(x, y, "o", color=c, ms=5)

    ax.text(0.2, 7.95, "One-stick rig: 8 x DRV5055A1QLPG, 1 x CD74HC4067, 1 x Pico 2", fontsize=13, weight="bold")
    # rails
    w([(0.4, 7.3), (13.6, 7.3)], R, 3); ax.text(0.4, 7.4, "3V3, from the Pico's 3V3(OUT), pin 36 (NOT 5 V)", color=R, fontsize=9)
    w([(0.4, 0.5), (13.6, 0.5)], K, 3); ax.text(0.4, 0.2, "GND", color=K, fontsize=9)
    # sensor
    box(0.9, 4.2, 1.7, 1.5, "#ffd8d0"); ax.text(1.75, 5.15, "DRV5055A1\nmarked face\ntowards you", ha="center", va="center", fontsize=9)
    ax.text(1.75, 6.1, "ONE OF 8, all wired the same", ha="center", fontsize=9, weight="bold")
    for x, n in ((1.2, "1\nVCC"), (1.75, "2\nGND"), (2.3, "3\nOUT")):
        ax.text(x, 4.27, n, ha="center", fontsize=7.5)
    w([(1.2, 4.2), (1.2, 3.7), (0.5, 3.7), (0.5, 7.3)], R); dot(0.5, 7.3, R)
    w([(1.75, 4.2), (1.75, 0.5)], K); dot(1.75, 0.5, K)
    w([(0.5, 3.7), (0.5, 2.95)], R); w([(0.5, 2.8), (0.5, 2.2), (1.75, 2.2)], K); dot(0.5, 3.7, R); dot(1.75, 2.2, K)
    for y in (2.8, 2.95):
        w([(0.28, y), (0.72, y)], K, 2.5)
    ax.text(0.8, 2.8, "100 nF\nat the legs", fontsize=8, va="center")
    w([(2.3, 4.2), (2.3, 3.6), (3.0, 3.6)], B); box(3.0, 3.45, 0.9, 0.3, "#f3e1a8"); ax.text(3.45, 3.6, "1 kΩ", ha="center", va="center", fontsize=9)
    w([(3.9, 3.6), (5.9, 3.6), (5.9, 5.9), (6.4, 5.9)], B); dot(4.6, 3.6, B)
    w([(4.6, 3.6), (4.6, 2.65)], B); w([(4.6, 2.5), (4.6, 0.5)], K); dot(4.6, 0.5, K)
    for y in (2.5, 2.65):
        w([(4.38, y), (4.82, y)], K, 2.5)
    ax.text(4.95, 2.57, "100 nF\nat the mux", fontsize=8, va="center")
    # mux
    box(6.4, 1.2, 2.5, 5.4, "#dff0e4"); ax.text(7.65, 6.35, "CD74HC4067", ha="center", fontsize=10, weight="bold")
    for i in range(8):
        y = 5.9 - 0.33 * i
        ax.text(6.5, y, f"C{i}  {rig.SENSORS[i][0]}", fontsize=8.5, va="center")
        if i:
            w([(6.15, y), (6.4, y)], B)
    ax.text(5.35, 4.65, "C1-C7:\nthe other\n7 sensors", fontsize=8, color=B, ha="center", va="center")
    for y, t in ((2.9, "C8-C13"), (2.4, "C15"), (1.9, "C14")):
        ax.text(6.5, y, t, fontsize=8.5, va="center")
    w([(6.4, 2.9), (6.1, 2.9), (6.1, 0.5)], K); w([(6.4, 2.4), (6.1, 2.4)], K); dot(6.1, 2.4, K); dot(6.1, 0.5, K)
    ax.text(6.95, 1.9, "to 3V3 (self-test)", fontsize=8, color=R, va="center")
    # pico
    box(11.0, 1.2, 2.2, 5.4, "#e3ecfa"); ax.text(12.1, 6.35, "PICO 2", ha="center", fontsize=10, weight="bold")
    for y, a, b, c in ((5.7, "SIG", "GP27 (ADC1), pin 32", B), (5.0, "S0", "GP10, pin 14", G), (4.5, "S1", "GP11, pin 15", G),
                       (4.0, "S2", "GP12, pin 16", G), (3.5, "S3", "GP13, pin 17", G), (3.0, "EN", "GP14, pin 19", G)):
        w([(8.9, y), (11.0, y)], c); ax.text(8.8, y, a, ha="right", va="center", fontsize=9); ax.text(11.1, y, b, va="center", fontsize=9)
    ax.text(8.8, 2.3, "VCC", ha="right", va="center", fontsize=9); w([(8.9, 2.3), (9.5, 2.3), (9.5, 2.85)], R); w([(9.5, 3.15), (9.5, 7.3)], R)
    w([(9.5, 2.8), (9.5, 7.3)], R); dot(9.5, 7.3, R)
    ax.text(8.8, 1.6, "GND", ha="right", va="center", fontsize=9); w([(8.9, 1.6), (9.5, 1.6), (9.5, 0.5)], K); dot(9.5, 0.5, K)
    ax.text(9.65, 1.95, "100 nF across\nVCC and GND", fontsize=8, va="center")
    ax.text(11.1, 2.3, "3V3(OUT), pin 36", va="center", fontsize=9); w([(13.2, 2.3), (13.5, 2.3), (13.5, 7.3)], R); dot(13.5, 7.3, R)
    ax.text(11.1, 1.6, "GND, pin 38", va="center", fontsize=9); w([(13.2, 1.6), (13.5, 1.6), (13.5, 0.5)], K); dot(13.5, 0.5, K)
    ax.text(12.1, 0.85, "USB to the Mac", ha="center", fontsize=9)
    ax.text(10.0, 0.2, "Wires cross without joining unless there is a dot.", fontsize=8)
    fig.savefig(os.path.join(rig.HERE, "wiring.png"), dpi=120, bbox_inches="tight")



def direct():
    """The no-mux first go: 3 sensors into GP26-28."""
    fig, ax = plt.subplots(figsize=(12, 7.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 7.4); ax.axis("off")
    w = lambda pts, c, lw=1.6: ax.plot(*zip(*pts), color=c, lw=lw, solid_capstyle="round")
    dot = lambda x, y, c: ax.plot(x, y, "o", color=c, ms=5)
    ax.text(0.2, 7.1, "First go, no mux: 3 x DRV5055A1QLPG straight into the Pico 2", fontsize=13, weight="bold")
    w([(0.4, 6.5), (11.6, 6.5)], R, 3); ax.text(0.4, 6.6, "3V3, from the Pico's 3V3(OUT), pin 36 (NOT 5 V)", color=R, fontsize=9)
    w([(0.4, 0.5), (11.6, 0.5)], K, 3); ax.text(0.4, 0.2, "GND", color=K, fontsize=9)
    ax.add_patch(Rectangle((9.0, 1.2), 2.2, 4.7, fc="#e3ecfa", ec="#444")); ax.text(10.1, 5.6, "PICO 2", ha="center", weight="bold")
    for k, (name, gp, pin, yp) in enumerate((("O3.H0  (template C0)", 26, 31, 2.55), ("C3.H0  (template C5)", 27, 32, 2.2), ("O4.H0  (third pad)", 28, 34, 1.85))):
        x = 0.9 + 2.7 * k
        ax.add_patch(Rectangle((x, 4.2), 1.5, 1.4, fc="#ffd8d0", ec="#444"))
        ax.text(x + 0.75, 5.75, name, ha="center", fontsize=9, weight="bold")
        ax.text(x + 0.75, 5.1, "marked face\ntowards you", ha="center", va="center", fontsize=8.5)
        for dx, n in ((0.25, "1\nVCC"), (0.75, "2\nGND"), (1.25, "3\nOUT")):
            ax.text(x + dx, 4.27, n, ha="center", fontsize=7.5)
        w([(x + 0.25, 4.2), (x + 0.25, 3.8), (x - 0.3, 3.8), (x - 0.3, 6.5)], R); dot(x - 0.3, 6.5, R); dot(x - 0.3, 3.8, R)
        w([(x - 0.3, 3.8), (x - 0.3, 3.45)], R); w([(x - 0.3, 3.3), (x - 0.3, 3.0), (x + 0.75, 3.0)], K); dot(x + 0.75, 3.0, K)
        w([(x + 0.75, 4.2), (x + 0.75, 0.5)], K); dot(x + 0.75, 0.5, K)
        for y in (3.3, 3.45):
            w([(x - 0.5, y), (x - 0.1, y)], K, 2.5)
        ax.text(x - 0.02, 3.37, "100 nF", fontsize=8, va="center")
        w([(x + 1.25, 4.2), (x + 1.25, 3.85)], B)
        ax.add_patch(Rectangle((x + 1.1, 3.15), 0.3, 0.7, fc="#f3e1a8", ec="#444")); ax.text(x + 1.46, 3.5, "1 kΩ", fontsize=8, va="center")
        w([(x + 1.25, 3.15), (x + 1.25, yp), (9.0, yp)], B); dot(x + 1.25, yp, B)
        w([(x + 1.25, yp), (x + 1.25, 1.25)], B); w([(x + 1.25, 1.1), (x + 1.25, 0.5)], K); dot(x + 1.25, 0.5, K)
        for y in (1.1, 1.25):
            w([(x + 1.05, y), (x + 1.45, y)], K, 2.5)
        ax.text(x + 1.5, 1.17, "100 nF", fontsize=8, va="center")
        ax.text(9.1, yp, f"GP{gp}, pin {pin}", va="center", fontsize=9)
    ax.text(11.1, 4.6, "3V3(OUT), pin 36", ha="right", va="center", fontsize=9); w([(11.2, 4.6), (11.5, 4.6), (11.5, 6.5)], R); dot(11.5, 6.5, R)
    ax.text(11.1, 1.45, "GND, pin 38", ha="right", va="center", fontsize=9); w([(11.2, 1.45), (11.5, 1.45), (11.5, 0.5)], K); dot(11.5, 0.5, K)
    ax.text(7.2, 0.2, "Wires cross without joining unless there is a dot.", fontsize=8)
    fig.savefig(os.path.join(rig.HERE, "wiring_no_mux.png"), dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    template(); wiring(); direct()
