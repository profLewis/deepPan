"""Diagrams for the active steel pan stick plan. Writes PNGs to ./figs."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse, Polygon, Wedge, FancyArrowPatch

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))
from pan_geometry import load_pads

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

INK = "#222"
QUIET = "#666"
BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
RED = "#c53030"
PURPLE = "#6b46c1"
WOOD = "#d9a066"
GREY = "#e2e8f0"
BOARD = "#1f4e3d"


def box(ax, x, y, w, h, text, fc="white", ec=INK, fs=10, bold=False, tc=INK, lw=1.2, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, wrap=True)


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.3, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- roadmap
def fig_roadmap():
    fig, ax = blank(10, 3.4)
    ax.text(0.1, 3.15, "Three phases: each one reuses the last one's hardware and data",
            fontsize=12, fontweight="bold", color=INK)
    phases = [
        ("Phase 1\nActive sticks", "XIAO IMU on the stick\nhits, velocity, note location\ncalibrated on a mock-up\nBLE MIDI out", BLUE),
        ("Phase 2\nSensed mock-up", "piezos under the cardboard\nPico 2 reads them\nfuse stick + drum signals\nauto-labels retrain the stick", ORANGE),
        ("Phase 3\nThe instrument", "3D-printed drum\na sensor per note (\"pixels\")\nactive sticks + fusion model", GREEN),
    ]
    for i, (title, body, c) in enumerate(phases):
        x = 0.2 + i * 3.3
        ax.add_patch(FancyBboxPatch((x, 0.35), 2.8, 2.45, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=c, alpha=0.10, ec=c, lw=2))
        ax.text(x + 1.4, 2.35, title, ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
        ax.text(x + 1.4, 1.2, body, ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.5)
        if i < 2:
            arrow(ax, x + 2.85, 1.6, x + 3.25, 1.6, lw=2)
    ax.text(3.15, 0.1, "gate: M6 passes (6 zones ≥ 90%)", ha="center", fontsize=8.5, color=QUIET)
    ax.text(6.45, 0.1, "gate: fusion beats either signal alone", ha="center", fontsize=8.5, color=QUIET)
    save(fig, "01_roadmap")


# ---------------------------------------------------------------- stick assembly
def fig_stick():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(-1.5, 25.0)
    ax.set_ylim(-3.6, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-1.3, 4.8, "Stick 1, side view: board on the butt end, battery under the grip",
            fontsize=12, fontweight="bold")
    ax.text(-1.3, 4.15, "Schematic, roughly to scale (cm). PP458: 18.8 cm hardwood shaft, rubber ring tip.",
            fontsize=9, color=QUIET)
    # tip
    ax.add_patch(Circle((0.9, 0), 1.25, fc="#333", ec=INK))
    ax.add_patch(Circle((0.9, 0), 0.55, fc="#777", ec=INK))
    # shaft
    ax.add_patch(Rectangle((1.6, -0.45), 18.8, 0.9, fc=WOOD, ec=INK))
    # overgrip
    for k in range(13):
        x0 = 11.2 + k * 0.72
        ax.add_patch(Polygon([[x0, -0.62], [x0 + 0.5, -0.62], [x0 + 0.85, 0.62], [x0 + 0.35, 0.62]],
                             fc="#444", ec="#222", lw=0.5, alpha=0.85))
    # battery on top of shaft under grip
    ax.add_patch(Rectangle((14.0, 0.62), 4.4, 0.85, fc="#3182ce", ec=INK, lw=1))
    ax.text(16.2, 1.05, "150 mAh LiPo", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    # switch
    ax.add_patch(Rectangle((12.2, 0.62), 1.1, 0.5, fc="#a0aec0", ec=INK))
    ax.add_patch(Rectangle((12.55, 1.12), 0.35, 0.35, fc="#4a5568", ec=INK))
    # wires
    ax.plot([13.3, 14.0], [0.85, 0.85], color=RED, lw=1.5)
    ax.plot([12.2, 11.8, 11.8, 19.8, 19.8], [0.85, 0.85, 1.75, 1.75, 1.0], color=RED, lw=1.5)
    ax.plot([18.4, 19.6, 19.6], [0.95, 0.95, 0.75], color=INK, lw=1.5)
    # XIAO on end (flat, along shaft)
    ax.add_patch(Rectangle((19.2, 0.45), 2.1, 0.25, fc=BOARD, ec=INK))
    ax.add_patch(Rectangle((19.5, 0.70), 0.6, 0.18, fc="#999", ec=INK, lw=0.6))  # shield
    ax.add_patch(Rectangle((21.1, 0.47), 0.7, 0.32, fc="#bbb", ec=INK))  # USB-C
    # epoxy / cap
    ax.add_patch(Rectangle((19.0, -0.55), 2.6, 1.0, fc="none", ec=PURPLE, lw=1.3, ls="--"))
    # labels
    def lab(x, y, tx, ty, text, c=INK):
        ax.annotate(text, (x, y), (tx, ty), fontsize=9, color=c, ha="center",
                    arrowprops=dict(arrowstyle="-", color=QUIET, lw=0.8))
    lab(0.9, -1.25, 0.9, -2.5, "rubber ring tip\n(strikes the pan)")
    lab(6.5, -0.45, 6.5, -2.5, "hardwood shaft")
    lab(15.0, -0.62, 14.0, -2.5, "Wilson overgrip wraps\nbattery + wiring")
    lab(12.7, 1.47, 11.0, 3.2, "slide switch\n(in + lead)")
    lab(16.2, 1.47, 15.6, 3.2, "battery taped to shaft\n(polyimide tape)")
    lab(20.25, 0.88, 20.6, 3.55, "XIAO nRF52840 Sense\n(IMU on the board)")
    lab(21.5, 0.79, 23.2, 1.9, "USB-C exposed\nfor charging")
    lab(20.3, -0.55, 19.2, -2.5, "rigid mount: epoxy\nor printed cap", c=PURPLE)
    # axes triad
    ox, oy = 24.0, -1.9
    arrow(ax, ox, oy, ox - 1.5, oy, color=RED, lw=1.8)
    arrow(ax, ox, oy, ox, oy + 1.3, color=GREEN, lw=1.8)
    ax.add_patch(Circle((ox, oy), 0.16, fc="white", ec=BLUE, lw=1.5))
    ax.plot(ox, oy, "o", ms=2, color=BLUE)
    ax.text(ox - 1.6, oy - 0.45, "x: along shaft", color=RED, fontsize=8.5, ha="center")
    ax.text(ox + 0.15, oy + 1.45, "z", color=GREEN, fontsize=8.5)
    ax.text(ox + 0.3, oy - 0.45, "y", color=BLUE, fontsize=8.5)
    # dimension
    ax.annotate("", (1.6, -3.3), (20.4, -3.3), arrowprops=dict(arrowstyle="<->", color=QUIET, lw=0.8))
    ax.text(11, -3.2, "18.8 cm shaft", ha="center", va="bottom", fontsize=8.5, color=QUIET)
    save(fig, "02_stick_assembly")


# ---------------------------------------------------------------- XIAO pinout
def fig_xiao():
    fig, ax = blank(11, 7.0)
    ax.text(0.2, 6.75, "XIAO nRF52840 Sense: pins, onboard parts and battery pads", fontsize=12, fontweight="bold")
    ax.text(0.2, 6.4, "Top view, USB-C up. Pins are 3.3 V logic. Phase 1 uses none of the edge pins: the IMU is internal.",
            fontsize=9, color=QUIET)
    bx, by, bw, bh = 3.3, 0.6, 2.6, 4.6
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.15", fc=BOARD, ec=INK, lw=1.5))
    ax.add_patch(Rectangle((bx + 0.85, by + bh - 0.15), 0.9, 0.55, fc="#bbb", ec=INK))
    ax.text(bx + 1.3, by + bh + 0.5, "USB-C", ha="center", fontsize=9)
    ax.add_patch(Rectangle((bx + 0.6, by + 1.7), 1.4, 1.4, fc="#2d3748", ec="#aaa"))
    ax.text(bx + 1.3, by + 2.4, "nRF52840\nmodule", ha="center", va="center", color="white", fontsize=8.5)
    ax.add_patch(Rectangle((bx + 0.35, by + 3.4), 0.55, 0.45, fc="#4a5568", ec="#aaa"))
    ax.text(bx + 0.62, by + 3.62, "IMU", ha="center", va="center", color="white", fontsize=7)
    ax.add_patch(Rectangle((bx + 1.7, by + 3.4), 0.5, 0.45, fc="#4a5568", ec="#aaa"))
    ax.text(bx + 1.95, by + 3.62, "mic", ha="center", va="center", color="white", fontsize=7)
    ax.add_patch(Circle((bx + 0.5, by + 4.25), 0.12, fc="#68d391", ec="white"))
    ax.add_patch(Rectangle((bx + 1.85, by + 4.15), 0.35, 0.22, fc="#ddd", ec=INK))
    ax.text(bx + 1.3, by + 0.95, "D0–D10 on the edges", ha="center", color="#cbd5e0", fontsize=8)
    left = [("D0 / A0", GREEN), ("D1 / A1", GREEN), ("D2 / A2", GREEN), ("D3 / A3", GREEN),
            ("D4 / SDA", BLUE), ("D5 / SCL", BLUE), ("D6 / TX", PURPLE)]
    right = [("5V", RED), ("GND", INK), ("3V3", ORANGE), ("D10 / MOSI", "#b7791f"),
             ("D9 / MISO", "#b7791f"), ("D8 / SCK", "#b7791f"), ("D7 / RX", PURPLE)]
    for i, (name, c) in enumerate(left):
        y = by + bh - 0.6 - i * 0.6
        ax.add_patch(Circle((bx + 0.12, y), 0.11, fc="#e6c35c", ec=INK, lw=0.6))
        ax.plot([bx - 0.05, bx - 0.6], [y, y], color=QUIET, lw=0.8)
        box(ax, bx - 2.25, y - 0.2, 1.6, 0.4, name, fc="white", ec=c, fs=9, tc=c, lw=1.4)
    for i, (name, c) in enumerate(right):
        y = by + bh - 0.6 - i * 0.6
        ax.add_patch(Circle((bx + bw - 0.12, y), 0.11, fc="#e6c35c", ec=INK, lw=0.6))
        ax.plot([bx + bw + 0.05, bx + bw + 0.6], [y, y], color=QUIET, lw=0.8)
        box(ax, bx + bw + 0.65, y - 0.2, 1.6, 0.4, name, fc="white", ec=c, fs=9, tc=c, lw=1.4)
    # callouts for onboard parts
    ax.annotate("LSM6DS3TR-C 6-axis IMU\n(internal I2C, 0x6A)", (bx + 0.62, by + 3.85), (1.4, 5.75),
                fontsize=8.5, ha="center", arrowprops=dict(arrowstyle="-", color=QUIET, lw=0.8))
    # underside inset
    ix, iy, iw, ih = 8.3, 0.6, 2.2, 3.9
    ax.add_patch(FancyBboxPatch((ix, iy), iw, ih, boxstyle="round,pad=0,rounding_size=0.15", fc="#2c5e4c", ec=INK, lw=1.5))
    ax.add_patch(Rectangle((ix + 0.65, iy + ih - 0.12), 0.9, 0.45, fc="#bbb", ec=INK))
    ax.text(ix + iw / 2, iy + ih + 0.45, "UNDERSIDE", ha="center", fontsize=9, fontweight="bold")
    ax.add_patch(Rectangle((ix + 0.35, iy + 2.6), 0.55, 0.45, fc="#e6c35c", ec=INK))
    ax.add_patch(Rectangle((ix + 1.3, iy + 2.6), 0.55, 0.45, fc="#e6c35c", ec=INK))
    ax.text(ix + 0.62, iy + 2.35, "BAT−", ha="center", fontsize=8.5, color="white", fontweight="bold")
    ax.text(ix + 1.57, iy + 2.35, "BAT+", ha="center", fontsize=8.5, color="white", fontweight="bold")
    ax.text(ix + iw / 2, iy + 1.1, "pad positions and\npolarity: follow the\nsilkscreen on your\nboard, and check\nwith a meter", ha="center",
            fontsize=7.5, color="#e2e8f0", linespacing=1.3)
    ax.text(ix + iw / 2, 0.15, "the LiPo solders here", ha="center", fontsize=9, color=RED)
    # legend
    leg = [("analog / GPIO", GREEN), ("I2C", BLUE), ("UART", PURPLE), ("SPI", "#b7791f"), ("power", RED)]
    for i, (t, c) in enumerate(leg):
        ax.add_patch(Rectangle((0.2 + i * 1.55, 0.05), 0.22, 0.22, fc=c))
        ax.text(0.5 + i * 1.55, 0.16, t, va="center", fontsize=8.5)
    save(fig, "03_xiao_pinout")


# ---------------------------------------------------------------- power wiring
def fig_power():
    fig, ax = blank(10, 4.6)
    ax.text(0.2, 4.3, "Battery wiring: the switch breaks the + lead; USB-C charges through the board",
            fontsize=12, fontweight="bold")
    # LiPo
    ax.add_patch(FancyBboxPatch((0.4, 1.2), 1.8, 1.9, boxstyle="round,pad=0,rounding_size=0.08", fc="#3182ce", ec=INK))
    ax.text(1.3, 2.35, "E-flite LiPo\n1S 3.7 V\n150 mAh", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(1.3, 1.45, "PH 1.25 plug cut off", ha="center", fontsize=7.5, color="#e2e8f0")
    ax.text(2.35, 3.0, "+", fontsize=14, color=RED, fontweight="bold")
    ax.text(2.3, 1.25, "−", fontsize=14, color=INK, fontweight="bold")
    # switch
    sx, sy = 4.4, 2.9
    ax.add_patch(Rectangle((sx - 0.7, sy - 0.45), 1.9, 0.9, fc=GREY, ec=INK))
    for k, lab in enumerate(["A", "COM", "B"]):
        px = sx - 0.35 + k * 0.6
        ax.add_patch(Circle((px, sy - 0.45), 0.08, fc="#e6c35c", ec=INK))
        ax.text(px, sy + 0.15, lab, ha="center", fontsize=8)
    ax.text(sx + 0.25, sy + 0.62, "SPDT slide switch", ha="center", fontsize=9)
    ax.text(sx + 0.25, sy - 1.0, "use COM + one outer pin;\nleave the other unconnected", ha="center", fontsize=8, color=QUIET)
    # wires
    ax.plot([2.2, 2.9, 2.9, sx - 0.35, sx - 0.35], [2.9, 2.9, 2.2, 2.2, sy - 0.53], color=RED, lw=2)
    ax.plot([sx + 0.25, sx + 0.25, 7.0], [sy - 0.53, 2.2, 2.2], color=RED, lw=2)
    ax.plot([2.2, 7.0], [1.35, 1.35], color=INK, lw=2)
    ax.plot(sx + 0.85, sy - 0.45, "x", color=QUIET, ms=8)
    # XIAO
    box(ax, 7.0, 0.8, 2.6, 2.6, "", fc=BOARD, ec=INK)
    ax.text(8.3, 3.1, "XIAO nRF52840 Sense", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.add_patch(Rectangle((7.0, 2.05), 0.45, 0.3, fc="#e6c35c", ec=INK))
    ax.add_patch(Rectangle((7.0, 1.2), 0.45, 0.3, fc="#e6c35c", ec=INK))
    ax.text(7.55, 2.2, "BAT+", va="center", color="white", fontsize=8.5)
    ax.text(7.55, 1.35, "BAT−", va="center", color="white", fontsize=8.5)
    box(ax, 8.35, 1.45, 1.1, 0.65, "BQ25101\ncharger", fc="#2d3748", ec="#aaa", fs=7.5, tc="white")
    ax.add_patch(Rectangle((8.6, 3.4), 0.6, 0.35, fc="#bbb", ec=INK))
    ax.text(8.9, 3.95, "USB-C (5 V in)", ha="center", fontsize=8.5)
    ax.text(8.3, 0.95, "charge LED on while charging", ha="center", fontsize=7.5, color="#cbd5e0")
    # notes
    notes = ["1. Check polarity with a meter before soldering.",
             "2. Cut and strip one lead at a time.",
             "3. Heatshrink or polyimide tape over each joint.",
             "4. Glue strain relief where wires leave the pads.",
             "5. Charging needs the switch ON (it sits in the battery lead)."]
    for i, n in enumerate(notes):
        ax.text(0.4, 0.75 - i * 0.0, "", fontsize=8)
    ax.text(0.4, 0.15, "   ".join(notes[:3]) + "\n" + "   ".join(notes[3:]), fontsize=8, color=INK, linespacing=1.6)
    save(fig, "04_power_wiring")


# ---------------------------------------------------------------- firmware pipeline
def fig_firmware():
    fig, ax = blank(11, 3.6)
    ax.text(0.2, 3.4, "Firmware loop: every IMU sample updates orientation; only hits produce notes",
            fontsize=12, fontweight="bold")
    steps = [("Sample", "IMU at 833 Hz\n±16 g, ±2000 dps\ntimestamp"),
             ("Condition", "subtract gyro bias\n200 ms ring buffer"),
             ("Orientation", "6-axis Mahony /\nMadgwick\nquaternion"),
             ("Hit detector", "arm on downstroke\nimpact spike +\nrebound"),
             ("On a hit", "velocity, features\nGaussian classifier\nyaw-offset update")]
    w, h, y = 1.85, 1.6, 1.5
    for i, (t, b) in enumerate(steps):
        x = 0.2 + i * 2.15
        c = BLUE if i < 3 else ORANGE
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=c, alpha=0.1, ec=c, lw=1.6))
        ax.text(x + w / 2, y + h - 0.3, t, ha="center", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + 0.65, b, ha="center", va="center", fontsize=8.5, linespacing=1.4)
        if i < 4:
            arrow(ax, x + w + 0.02, y + h / 2, x + 2.13, y + h / 2, lw=1.6)
    ax.text(0.2 + 3 * 2.15 + w / 2, 1.25, "no hit: loop", ha="center", fontsize=8.5, color=QUIET)
    # outputs
    outs = [("BLE MIDI\nnote-on/off", GREEN, 6.3), ("BLE UART / USB\nhit windows (log mode)", PURPLE, 8.5)]
    for t, c, x in outs:
        box(ax, x, 0.05, 2.0, 0.75, t, fc="white", ec=c, fs=8.5, tc=c, lw=1.5)
        arrow(ax, 8.8 + 0.9, 1.5, x + 1.0, 0.82, color=c)
    box(ax, 0.2, 0.05, 4.2, 0.75, "Modes from host: play · log · calibrate · stream", fc=GREY, ec=QUIET, fs=9)
    save(fig, "05_firmware_pipeline")


# ---------------------------------------------------------------- hit signals
def fig_hit():
    t = np.linspace(-120, 80, 2000)  # ms
    stroke = -1100 * np.exp(-((t + 35) / 30) ** 2) * (t < 0) + (t < 0) * 0
    stroke = np.where(t < 0, -1100 * np.exp(-((t + 8) / 35) ** 2), 0)
    reb = np.where(t >= 0, 650 * np.exp(-t / 18) * np.sin(np.pi * np.clip(t, 0, 40) / 40) + 0, 0)
    gyro = stroke + reb
    gyro = np.where((t >= 0), reb - 1045 * np.exp(-t / 1.5), gyro)
    acc = np.where(t >= 0, 11 * np.exp(-t / 3.5) * np.abs(np.cos(2 * np.pi * t / 4.5)), 0) + 0.15 * np.abs(np.sin(t / 7))
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 5.2))
    fig.suptitle("A hit, as the stick sees it (illustrative shapes, not measured data)", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    a1.plot(t, gyro, color=BLUE, lw=1.8)
    a1.axhline(-500, color=ORANGE, ls="--", lw=1)
    a1.text(-118, -560, "arming threshold", color=ORANGE, fontsize=8.5, va="top")
    a1.axvspan(-30, 0, color=GREEN, alpha=0.12)
    a1.text(-15, 380, "velocity window\n(peak rate, last 30 ms)", ha="center", fontsize=8.5, color=GREEN)
    i = np.argmin(gyro)
    a1.plot(t[i], gyro[i], "o", color=GREEN)
    a1.text(70, 330, "rebound", ha="right", fontsize=8.5, color=QUIET)
    a1.set_ylabel("stroke-axis gyro (dps)")
    a1.set_ylim(-1300, 700)
    a2.plot(t, acc, color=RED, lw=1.5)
    a2.axhline(4, color=ORANGE, ls="--", lw=1)
    a2.text(-118, 4.4, "impact threshold", color=ORANGE, fontsize=8.5)
    a2.axvspan(0, 25, color=QUIET, alpha=0.12)
    a2.text(27, 6.5, "\u2190 refractory ~25 ms", fontsize=8.5, color=INK)
    a2.set_ylabel("high-passed |accel| (g)")
    a2.set_xlabel("time relative to impact (ms)")
    for a in (a1, a2):
        a.axvline(0, color=INK, lw=1)
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    a2.text(27, 10.8, "\u2190 impact time = first\n   sample over threshold", fontsize=8.5, va="top")
    fig.tight_layout()
    save(fig, "06_hit_signals")


# ---------------------------------------------------------------- frames: yaw and pitch
def fig_frames():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    fig.suptitle("Which note? The stick's heading (yaw) and tilt (pitch) at impact", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    # top view
    a1.set_title("Top view: yaw picks the direction around the pan", fontsize=9.5, color=QUIET)
    a1.add_patch(Circle((0, 0), 2.0, fc=GREY, ec=INK, lw=1.5))
    for k in range(6):
        ang = np.deg2rad(90 + k * 60)
        a1.text(1.35 * np.cos(ang), 1.35 * np.sin(ang), f"Z{k+1}", ha="center", va="center", fontsize=9)
        a1.plot([0, 2 * np.cos(np.deg2rad(60 + k * 60))], [0, 2 * np.sin(np.deg2rad(60 + k * 60))], color="white", lw=2)
    a1.add_patch(Circle((0, 0), 0.4, fc="white", ec=INK))
    a1.add_patch(Ellipse((0, -3.6), 2.2, 1.0, fc="#cbd5e0", ec=INK))
    a1.text(0, -3.6, "player", ha="center", va="center", fontsize=9)
    # stick
    hx, hy = 0.5, -3.0
    tx, ty = 1.1, 1.1
    a1.plot([hx, tx], [hy, ty], color=WOOD, lw=5, solid_capstyle="round")
    a1.plot(tx, ty, "o", color="#333", ms=9)
    a1.plot([hx, hx], [hy, 0.6], color=QUIET, ls="--", lw=1)
    a1.add_patch(Wedge((hx, hy), 1.4, 74, 90, fc=ORANGE, alpha=0.3))
    a1.text(hx + 0.35, hy + 1.6, "yaw", color=ORANGE, fontsize=10, fontweight="bold")
    a1.text(0, 2.35, "drifts: needs anchoring", ha="center", fontsize=8.5, color=RED)
    a1.set_xlim(-3, 3)
    a1.set_ylim(-4.4, 2.8)
    a1.set_aspect("equal")
    a1.axis("off")
    # side view
    a2.set_title("Side view: pitch picks near vs far rings", fontsize=9.5, color=QUIET)
    a2.plot([-0.3, 3.6], [0.6, 1.1], color=INK, lw=3)
    a2.text(3.4, 1.35, "pan surface (tilted)", fontsize=8.5, rotation=7, ha="right")
    a2.add_patch(Rectangle((1.55, -1.5), 0.15, 2.3, fc="#a0aec0"))
    a2.text(1.9, -1.2, "stand", fontsize=8.5, color=QUIET)
    wx, wy = -1.6, 2.0
    a2.add_patch(Circle((wx - 0.3, wy + 0.1), 0.25, fc="#cbd5e0", ec=INK))
    a2.text(wx - 0.3, wy + 0.55, "wrist", ha="center", fontsize=8.5)
    for (px, py, c, l) in [(0.7, 0.73, BLUE, "near ring"), (2.6, 0.97, GREEN, "far ring")]:
        a2.plot([wx, px], [wy, py + 0.05], color=c, lw=4, solid_capstyle="round", alpha=0.85)
        a2.plot(px, py + 0.05, "o", color="#333", ms=7)
        a2.text(px, py - 0.35, l, ha="center", fontsize=8.5, color=c, fontweight="bold")
    a2.plot([wx, wx + 2.2], [wy, wy], color=QUIET, ls="--", lw=1)
    a2.add_patch(Wedge((wx, wy), 1.0, -32, 0, fc=ORANGE, alpha=0.3))
    a2.text(wx + 1.1, wy - 0.35, "pitch", color=ORANGE, fontsize=10, fontweight="bold")
    a2.text(-2.4, -0.9, "pitch and roll come from gravity:\nthey don't drift", fontsize=8.5, color=GREEN, ha="left")
    a2.set_xlim(-2.6, 3.8)
    a2.set_ylim(-1.6, 3.0)
    a2.set_aspect("equal")
    a2.axis("off")
    fig.tight_layout()
    save(fig, "07_yaw_pitch")


# ---------------------------------------------------------------- mock-up layouts
def fig_mockup():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 5.2))
    fig.suptitle("The cardboard mock-up: prove the method on 6 zones, then the real 29-pad layout", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    cols = plt.cm.tab10.colors
    a1.set_title("Stage 1: 6 large zones (milestone M6)", fontsize=9.5, color=QUIET)
    a1.add_patch(Circle((0, 0), 2.6, fc="#f7fafc", ec=INK, lw=2))
    for k in range(6):
        a1.add_patch(Wedge((0, 0), 2.45, 60 + 60 * k + 2, 60 + 60 * (k + 1) - 2, width=1.6, fc=cols[k], alpha=0.35, ec=cols[k]))
        ang = np.deg2rad(90 + 60 * k)
        a1.text(1.65 * np.cos(ang), 1.65 * np.sin(ang), f"Z{k+1}", ha="center", va="center", fontsize=11, fontweight="bold")
    a1.add_patch(Circle((0, 0), 0.8, fc="white", ec=QUIET))
    a1.text(0, 0, "home\n(anchor)", ha="center", va="center", fontsize=8.5, color=RED)
    a1.text(0, -3.05, "player sits here ↓  (mark the stool position)", ha="center", fontsize=8.5, color=QUIET)
    a1.set_xlim(-3, 3)
    a1.set_ylim(-3.3, 3)
    a1.set_aspect("equal")
    a1.axis("off")
    a2.set_title("Stage 2: the real deepPan layout, 29 pads (level frame, mm)", fontsize=9.5, color=QUIET)
    pads = load_pads()
    ringc = {"outer": RED, "central": BLUE, "inner": GREEN}
    for p in pads.values():
        x, z = p.centroid[0], p.centroid[2]
        a2.add_patch(Circle((x, z), p.half_size, fc=ringc[p.ring], alpha=0.22, ec=ringc[p.ring]))
        a2.text(x, z + 4, p.note, ha="center", va="center", fontsize=7.5, fontweight="bold")
        a2.text(x, z - 9, p.index, ha="center", va="center", fontsize=6.3, color=QUIET)
    a2.add_patch(Circle((0, 0), 270, fc="none", ec=INK, lw=1.5))
    a2.text(0, -300, "circles: centroid + conservative radius from stage 3 data\n(outlines: docs/tenor_pan_layout.png)",
            ha="center", fontsize=8, color=QUIET, va="top")
    a2.set_xlim(-290, 290)
    a2.set_ylim(-340, 290)
    a2.set_aspect("equal")
    a2.axis("off")
    fig.tight_layout()
    save(fig, "08_mockup_layouts")


# ---------------------------------------------------------------- calibration clusters
def fig_clusters():
    rng = np.random.default_rng(3)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.suptitle("Calibration fits one Gaussian per note; a new hit gets a posterior over notes",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    cols = plt.cm.tab10.colors
    centres = [(0, 22), (-30, 28), (-30, 41), (0, 48), (30, 41), (30, 28)]
    for k, (cy, cp) in enumerate(centres):
        cov = np.array([[16, 4], [4, 6]]) * rng.uniform(0.7, 1.3)
        pts = rng.multivariate_normal([cy, cp], cov, 18)
        a1.scatter(pts[:, 0], pts[:, 1], s=14, color=cols[k], alpha=0.8)
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        a1.add_patch(Ellipse((cy, cp), 2 * 2 * np.sqrt(vals[1]), 2 * 2 * np.sqrt(vals[0]), angle=ang,
                             fc="none", ec=cols[k], lw=1.5))
        a1.text(cy, cp + 6, f"Z{k+1}", ha="center", fontsize=9, fontweight="bold", color=cols[k])
    hit = (-21, 33.5)
    a1.plot(*hit, "*", ms=16, color="black")
    a1.annotate("new hit", hit, (-12, 15.5), fontsize=9, arrowprops=dict(arrowstyle="->", color=INK))
    a1.annotate("", (-42, 47), (-52, 47), arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
    a1.text(-56, 50.5, "yaw drift slides every\ncluster sideways;\nthe offset filter undoes it", fontsize=8.5, color=RED)
    a1.set_xlabel("yaw at impact, relative to home (deg)")
    a1.set_ylabel("pitch at impact (deg)")
    a1.set_xlim(-58, 58)
    a1.set_ylim(12, 60)
    a1.grid(alpha=0.25)
    a1.spines[["top", "right"]].set_visible(False)
    a1.text(56, 13.5, "illustrative data", ha="right", fontsize=8, color=QUIET)
    post = np.array([0.03, 0.58, 0.36, 0.02, 0.005, 0.005])
    a2.barh([f"Z{k+1}" for k in range(6)][::-1], post[::-1], color=[cols[k] for k in range(6)][::-1], alpha=0.8)
    a2.set_xlim(0, 1)
    a2.set_title("p(note | hit)", fontsize=10)
    a2.axvline(0.5, color=QUIET, ls=":", lw=1)
    a2.text(0.52, 4.6, "confidence\nthreshold", fontsize=8, color=QUIET)
    a2.text(0.97, 1.0, "Z2 wins, but Z3 is close:\nlow-confidence hits don't\nupdate the yaw offset", ha="right",
            fontsize=8.5, va="center")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "09_calibration_clusters")


# ---------------------------------------------------------------- drift
def fig_drift():
    rng = np.random.default_rng(7)
    t = np.linspace(0, 300, 3001)
    true_off = np.cumsum(rng.normal(0, 0.09, t.size)) + 0.012 * t
    hits_t = np.sort(rng.uniform(5, 300, 70))
    est = np.zeros_like(t)
    P, Q, R = 1.0, 0.02, 2.0
    x = 0.0
    j = 0
    for i in range(1, t.size):
        P += Q
        while j < hits_t.size and hits_t[j] <= t[i]:
            z = true_off[i] + rng.normal(0, np.sqrt(R))
            K = P / (P + R)
            x += K * (z - x)
            P *= (1 - K)
            j += 1
        est[i] = x
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.set_title("Yaw offset over a 5-minute session: tracked from confident hits (illustrative)",
                 loc="left", fontsize=12, fontweight="bold")
    ax.plot(t, true_off, color=RED, lw=1.5, label="true yaw drift (unknown to the stick)")
    ax.plot(t, est, color=BLUE, lw=2, label="Kalman estimate, updated at each confident hit")
    ax.plot(hits_t, np.interp(hits_t, t, est), "|", color=INK, ms=8, label="hits")
    ax.axvline(0, color=GREEN, lw=2)
    ax.text(4, ax.get_ylim()[0] + 0.3, "anchor at t = 0:\nhome-note double tap", color=GREEN, fontsize=8.5, va="bottom")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("yaw offset (deg)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 1.0), fontsize=8.5, frameon=False)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "10_yaw_drift")


# ---------------------------------------------------------------- calibration flow
def fig_calflow():
    fig, ax = blank(11, 2.9)
    ax.text(0.2, 2.65, "Calibration session (about 10 minutes for 6 zones)", fontsize=12, fontweight="bold")
    steps = [("1  Hold still", "2 s: gyro bias\n+ gravity", BLUE),
             ("2  Anchor", "double tap\nhome note", GREEN),
             ("3  Prompted hits", "each zone\n15–20 hits, mixed\nstrength + approach", ORANGE),
             ("4  Fit", "Gaussian per zone\nheld-out accuracy\nconfusion matrix", PURPLE),
             ("5  Write", "parameters\nto stick flash", BLUE)]
    for i, (t, b, c) in enumerate(steps):
        x = 0.2 + i * 2.18
        ax.add_patch(FancyBboxPatch((x, 0.25), 1.9, 2.0, boxstyle="round,pad=0,rounding_size=0.08", fc=c, alpha=0.1, ec=c, lw=1.5))
        ax.text(x + 0.95, 1.9, t, ha="center", fontsize=10, fontweight="bold")
        ax.text(x + 0.95, 1.0, b, ha="center", va="center", fontsize=8.5, linespacing=1.4)
        if i < 4:
            arrow(ax, x + 1.93, 1.25, x + 2.16, 1.25, lw=1.6)
    arrow(ax, 0.2 + 3 * 2.18 + 0.95, 0.25, 0.2 + 2 * 2.18 + 0.95, 0.25, color=RED, rad=-0.35, ls="--")
    ax.text(0.2 + 2.5 * 2.18 + 0.95, -0.45, "accuracy < 90%? add hits to the confused zones", ha="center",
            fontsize=8, color=RED)
    ax.set_ylim(-0.6, 2.9)
    save(fig, "11_calibration_flow")


# ---------------------------------------------------------------- phase 2 wiring
def fig_phase2():
    fig, ax = blank(11, 7.4)
    ax.text(0.2, 7.15, "Phase 2 wiring: every pad clamped, peak-held, then into two 16:1 multiplexers", fontsize=12, fontweight="bold")
    ax.text(0.2, 6.8, "Two CD74HC4067s on 2 ADC pins cover up to 32 pads (29 for a full tenor). The Pico scans all channels in a loop.",
            fontsize=8.8, color=QUIET)
    # one conditioned channel, drawn in detail
    cy = 5.7
    gnd = lambda x, y: ax.plot([x - 0.1, x + 0.1], [y, y], color=INK, lw=1.5)
    ax.add_patch(Circle((0.5, cy), 0.28, fc="#ecc94b", ec=INK))
    ax.add_patch(Circle((0.5, cy), 0.15, fc="#f6e05e", ec=INK))
    ax.text(0.5, cy + 0.36, "piezo", ha="center", fontsize=8)
    # red wire (ceramic side, signal) to the 1 kohm; black wire (brass side) to GND
    ax.plot([0.78, 1.0], [cy, cy], color=RED, lw=2)
    ax.text(0.8, cy + 0.12, "red", fontsize=6.8, color=RED)
    ax.plot([0.5, 0.5], [cy - 0.28, cy - 0.6], color="black", lw=2)
    gnd(0.5, cy - 0.6)
    ax.text(0.56, cy - 0.45, "black", fontsize=6.8, color="black")
    ax.text(0.5, cy - 0.78, "GND", ha="center", fontsize=7.5, fontweight="bold")
    ax.add_patch(Rectangle((1.0, cy - 0.1), 0.38, 0.2, fc="white", ec=INK))
    ax.text(1.19, cy + 0.2, "1 k\u03a9", ha="center", fontsize=7.5)
    ax.plot([1.38, 1.95], [cy, cy], color=INK, lw=1.2)
    # zener: cathode to the input node, anode to GND
    zx = 1.68
    ax.plot([zx, zx], [cy, cy - 0.2], color=INK, lw=1.2)
    ax.add_patch(Polygon([[zx - 0.13, cy - 0.46], [zx + 0.13, cy - 0.46], [zx, cy - 0.2]], fc="white", ec=RED, lw=1.3))
    ax.plot([zx - 0.15, zx - 0.13, zx + 0.13, zx + 0.15], [cy - 0.16, cy - 0.2, cy - 0.2, cy - 0.24], color=RED, lw=1.5)
    ax.plot([zx, zx], [cy - 0.46, cy - 0.6], color=INK, lw=1.2)
    gnd(zx, cy - 0.6)
    ax.text(zx, cy - 0.82, "1N4728\n3.3 V zener", ha="center", fontsize=7, color=RED, va="top")
    # rectifier
    ax.add_patch(Polygon([[1.95, cy - 0.15], [1.95, cy + 0.15], [2.25, cy]], fc="white", ec=INK))
    ax.plot([2.25, 2.25], [cy - 0.15, cy + 0.15], color=INK, lw=1.2)
    ax.text(2.1, cy + 0.25, "1N4148", ha="center", fontsize=7.5)
    ax.text(2.1, cy - 0.3, "signal\ndiode", ha="center", fontsize=6.5, color=QUIET, va="top")
    ax.plot([2.25, 3.35], [cy, cy], color=INK, lw=1.2)
    ax.plot([2.6, 2.6], [cy, cy - 0.3], color=INK, lw=1.2)
    ax.plot([2.45, 2.75], [cy - 0.3, cy - 0.3], color=INK, lw=1.5)
    ax.plot([2.45, 2.75], [cy - 0.38, cy - 0.38], color=INK, lw=1.5)
    ax.plot([2.6, 2.6], [cy - 0.38, cy - 0.6], color=INK, lw=1.2)
    gnd(2.6, cy - 0.6)
    ax.text(2.6, cy - 0.8, "10 nF", ha="center", fontsize=7.5)
    ax.plot([3.0, 3.0], [cy, cy - 0.15], color=INK, lw=1.2)
    ax.add_patch(Rectangle((2.9, cy - 0.5), 0.2, 0.35, fc="white", ec=INK))
    ax.plot([3.0, 3.0], [cy - 0.5, cy - 0.6], color=INK, lw=1.2)
    gnd(3.0, cy - 0.6)
    ax.text(3.15, cy - 0.38, "1 M\u03a9", fontsize=7.5)
    ax.text(3.4, cy, "\u2192 mux", va="center", fontsize=7.5)
    ax.text(2.45, cy - 0.98, "\u22a5 = GND, shared\nwith the Pico", fontsize=6.8, color=QUIET, va="center")
    ax.add_patch(Rectangle((0.15, cy - 1.15), 3.65, 1.75, fc="none", ec=PURPLE, ls="--", lw=1.2))
    ax.text(3.95, cy + 0.4, "per pad: the zener clamps\nthe input to 3.3 V (and\n\u22120.7 V), so the capacitor\nstays \u2264 ~2.7 V: safe for\nthe mux and ADC. The cap\nholds the peak ~10 ms\n(1 M\u03a9 \u00d7 10 nF) for the scan.",
            fontsize=7.4, color=PURPLE, va="top")
    # stack of channel blocks
    labels = ["pad 1", "pad 2", "pad 3", "\u22ee", "pad 16"]
    ys = [4.1, 3.6, 3.1, 2.65, 2.2]
    for lab, y in zip(labels, ys):
        if lab == "\u22ee":
            ax.text(1.0, y, lab, ha="center", va="center", fontsize=12)
            continue
        box(ax, 0.3, y - 0.18, 1.4, 0.36, lab + " + peak-hold", fc="white", ec=PURPLE, fs=7.5, tc=PURPLE)
        ax.plot([1.7, 3.0], [y, y], color=PURPLE, lw=1.2)
    box(ax, 0.3, 1.0, 1.4, 0.36, "pads 17\u201329", fc="white", ec=PURPLE, fs=7.5, tc=PURPLE)
    ax.plot([1.7, 3.0], [1.18, 1.18], color=PURPLE, lw=1.2)
    # muxes
    box(ax, 3.0, 1.95, 1.6, 2.4, "", fc=GREY, ec=INK)
    ax.text(3.8, 3.75, "MUX A", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(3.8, 3.3, "CD74HC4067\nC0\u2013C15 \u2192 SIG", ha="center", va="center", fontsize=7.8)
    ax.text(3.8, 2.4, "VCC 3V3\nEN \u2192 GND", ha="center", va="center", fontsize=7.3, color=QUIET)
    box(ax, 3.0, 0.75, 1.6, 0.85, "MUX B\nCD74HC4067", fc=GREY, ec=INK, fs=8)
    # pico
    px, py = 6.4, 0.5
    ax.add_patch(FancyBboxPatch((px, py), 2.1, 5.0, boxstyle="round,pad=0,rounding_size=0.1", fc="#276749", ec=INK, lw=1.5))
    ax.text(px + 1.05, py + 4.6, "Raspberry Pi\nPico 2", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.add_patch(Rectangle((px + 0.7, py + 4.95), 0.7, 0.35, fc="#bbb", ec=INK))
    ax.text(px + 1.5, py + 5.45, "USB to laptop", fontsize=8.5)
    pins = [("31  GP26 / ADC0", GREEN, 3.4), ("32  GP27 / ADC1", GREEN, 2.95),
            ("14  GP10  S0", BLUE, 2.15), ("15  GP11  S1", BLUE, 1.8), ("16  GP12  S2", BLUE, 1.45), ("17  GP13  S3", BLUE, 1.1)]
    pin_y = {}
    for name, c, y in pins:
        ax.add_patch(Circle((px + 0.15, py + y), 0.09, fc="#e6c35c", ec=INK, lw=0.6))
        ax.text(px + 0.32, py + y, "pin " + name, va="center", fontsize=7.6, color="white")
        pin_y[name.split()[0]] = py + y
    ax.text(px + 1.05, py + 0.3, "pin numbers as printed;\npositions schematic", ha="center", fontsize=7, color="#c6f6d5")
    # SIG lines
    ax.plot([4.6, 5.3, 5.3, px + 0.06], [3.75, 3.75, pin_y["31"], pin_y["31"]], color=GREEN, lw=1.6)
    ax.text(4.65, 3.83, "SIG A", fontsize=7.5, color=GREEN)
    ax.plot([4.6, 5.55, 5.55, px + 0.06], [1.35, 1.35, pin_y["32"], pin_y["32"]], color=GREEN, lw=1.6)
    ax.text(4.65, 1.5, "SIG B", fontsize=7.5, color=GREEN)
    # select bus
    for k, pin in enumerate(["14", "15", "16", "17"]):
        y = pin_y[pin]
        x = 5.8 + k * 0.12
        ax.plot([px + 0.06, x, x], [y, y, 0.35], color=BLUE, lw=1)
    ax.plot([3.8, 6.2], [0.35, 0.35], color=BLUE, lw=2.5)
    ax.plot([3.8, 3.8], [0.35, 0.75], color=BLUE, lw=2.5)
    ax.plot([4.3, 4.3], [0.35, 0.2], color=BLUE, lw=0)
    ax.plot([4.75, 4.75, 4.6], [0.35, 2.2, 2.2], color=BLUE, lw=2.5)
    ax.text(5.0, 0.1, "S0\u2013S3 shared by both muxes", fontsize=7.6, color=BLUE, ha="center")
    # right
    box(ax, 9.0, 4.3, 1.9, 1.0, "laptop host\nmatches hits by time", fc="white", ec=BLUE, fs=8.5, tc=BLUE)
    box(ax, 9.0, 2.3, 1.9, 1.0, "active sticks\n(BLE)", fc="white", ec=ORANGE, fs=8.5, tc=ORANGE)
    arrow(ax, px + 1.4, py + 5.2, 9.0, 5.0, color=BLUE, rad=-0.2)
    arrow(ax, 9.95, 3.3, 9.95, 4.3, color=ORANGE, ls="--")
    ax.text(10.05, 3.7, "BLE", fontsize=8, color=ORANGE)
    ax.text(9.0, 1.95, "Per pad: 1N4728 zener\n(have), 1 k\u03a9, 1N4148\ndiode, 10 nF, 1 M\u03a9.\nTo buy: 2 \u00d7 CD74HC4067\nbreakouts + the R, C, D.\nTune values on real pads.",
            fontsize=7.8, color=QUIET, va="top")
    save(fig, "12_phase2_wiring")


# ---------------------------------------------------------------- fusion
def fig_fusion():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    fig.suptitle("Phase 2 fusion: stick posterior × piezo likelihood → a confident label (illustrative)",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    z = [f"Z{k+1}" for k in range(6)]
    stick = np.array([0.03, 0.58, 0.36, 0.02, 0.005, 0.005])
    piezo = np.array([0.05, 0.25, 0.6, 0.05, 0.03, 0.02])
    fused = stick * piezo
    fused /= fused.sum()
    for a, v, t, c in zip(axs, [stick, piezo, fused], ["stick: p(note | IMU)", "piezos: p(zone | amplitudes)", "fused"],
                          [BLUE, ORANGE, GREEN]):
        a.bar(z, v, color=c, alpha=0.8)
        a.set_title(t, fontsize=10)
        a.set_ylim(0, 1)
        a.spines[["top", "right"]].set_visible(False)
    axs[2].text(2, fused[2] + 0.05, "Z3 → auto-label\nfor retraining", ha="center", fontsize=8.5)
    fig.tight_layout()
    save(fig, "13_fusion")


# ---------------------------------------------------------------- strike position within a pad
def fig_padpos():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle("Where on the note: regress the strike point onto the drum surface, with uncertainty",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    a1.set_title("One note pad: calibration dots and predicted strikes", fontsize=9.5, color=QUIET)
    W, H = 4.0, 3.0
    a1.add_patch(Ellipse((0, 0), W * 2, H * 2, fc="#ebf4ff", ec=BLUE, lw=2))
    a1.add_patch(Ellipse((0, 0), W, H, fc=BLUE, alpha=0.18, ec=BLUE, ls="--"))
    a1.text(0, 0.55, "centre region", ha="center", fontsize=8.5, color=BLUE)
    a1.text(2.4, 2.35, "edge region", ha="center", fontsize=8.5, color=BLUE)
    dots = [(0, 0)] + [(0.8 * W * np.cos(a), 0.8 * H * np.sin(a)) for a in np.deg2rad(np.arange(0, 360, 45))]
    for x, y in dots:
        a1.plot(x, y, "o", ms=9, mfc="white", mec=INK, mew=1.5)
        a1.plot(x, y, "o", ms=3, color=INK)
    a1.text(-W, -H - 0.65, "\u25cb calibration dots: centre + 8 near the rim, at measured (u, v) in cm", fontsize=8.5)
    for (x, y, sx, sy, c, t) in [(1.9, -0.9, 0.35, 0.28, GREEN, "tight: centre vs edge\nresolvable \u2192 effect"),
                                 (-2.1, 1.0, 0.85, 0.65, ORANGE, "loose: note is sure,\nposition is not")]:
        a1.add_patch(Ellipse((x, y), 2 * 2 * sx, 2 * 2 * sy, fc=c, alpha=0.2, ec=c, lw=1.5))
        a1.plot(x, y, "*", ms=13, color=c)
        a1.text(x + (0.2 if x > 0 else -0.3), y - 2 * sy - 0.45, t, fontsize=8, color=c, ha="center", va="top")
    a1.set_xlim(-W - 0.6, W + 0.6)
    a1.set_ylim(-H - 1.0, H + 0.4)
    a1.set_aspect("equal")
    a1.axis("off")
    # error budget
    a2.set_title("Strike-point error from orientation error alone", fontsize=9.5, color=QUIET)
    d = np.linspace(0, 4, 50)
    for L, c in [(0.25, GREEN), (0.35, ORANGE), (0.45, RED)]:
        a2.plot(d, 1000 * L * np.deg2rad(d), color=c, lw=2, label=f"pivot to tip {L*100:.0f} cm")
    a2.set_xlabel("orientation error at impact (deg)")
    a2.set_ylabel("strike-point error (mm)")
    a2.legend(frameon=False, fontsize=8.5, loc="upper left")
    a2.grid(alpha=0.25)
    a2.spines[["top", "right"]].set_visible(False)
    a2.text(3.95, 2, "error = lever \u00d7 angle. Forearm and\nwrist movement add to this: a 2nd\nIMU on the wrist (spare XIAO)\nmeasures it.",
            ha="right", fontsize=8, color=INK)
    fig.tight_layout()
    save(fig, "14_strike_position")


# ---------------------------------------------------------------- self-calibration loop
def fig_selfcal():
    fig, ax = blank(11, 4.6)
    ax.text(0.2, 4.35, "Self-calibration: confident hits plus the known surface keep the stick calibrated",
            fontsize=12, fontweight="bold")
    clues = [("stick IMU\norientation, stroke", BLUE, 3.2), ("piezos\namplitudes (crosstalk!)", ORANGE, 2.15),
             ("timing\nstick vs drum", PURPLE, 1.1)]
    for t, c, y in clues:
        box(ax, 0.2, y, 1.9, 0.8, t, fc="white", ec=c, fs=8.5, tc=c, lw=1.5)
        arrow(ax, 2.12, y + 0.4, 2.85, 2.55, color=c)
    box(ax, 2.9, 2.05, 1.9, 1.0, "joint posterior\nwhich pad, where", fc="#ebf8ff", ec=BLUE, fs=9, bold=True)
    ax.add_patch(Polygon([[5.55, 2.55], [6.1, 3.1], [6.65, 2.55], [6.1, 2.0]], fc="white", ec=INK, lw=1.3))
    ax.text(6.1, 2.55, "confident?", ha="center", va="center", fontsize=8.5)
    arrow(ax, 4.82, 2.55, 5.53, 2.55)
    box(ax, 5.2, 0.35, 1.8, 0.75, "play note only;\nno update", fc=GREY, ec=QUIET, fs=8)
    arrow(ax, 6.1, 1.98, 6.1, 1.12)
    ax.text(6.2, 1.5, "no", fontsize=8.5, color=QUIET)
    box(ax, 7.3, 2.05, 1.7, 1.0, "3D surface model\nCAD / measured\ncardboard", fc="white", ec=GREEN, fs=8.3, tc=GREEN)
    arrow(ax, 6.67, 2.55, 7.28, 2.55)
    ax.text(6.8, 2.68, "yes", fontsize=8.5, color=INK)
    box(ax, 9.25, 1.85, 1.6, 1.4, "update\ncalibration\nyaw offset, pivot,\nlength, mount", fc="#f0fff4", ec=GREEN, fs=8.2, bold=False)
    arrow(ax, 9.02, 2.55, 9.23, 2.55)
    ax.text(8.15, 1.75, "tip must lie on\nthe surface", ha="center", fontsize=7.8, color=GREEN, va="top")
    ax.add_patch(FancyArrowPatch((10.05, 3.27), (1.15, 4.02), connectionstyle="arc3,rad=0.12", arrowstyle="-|>",
                                 mutation_scale=12, color=GREEN, lw=1.5, ls="--"))
    ax.text(5.6, 3.75, "better-calibrated features for the next hit", ha="center", fontsize=8.5, color=GREEN)
    ax.text(10.9, 0.45, "EKF or sliding-window least squares\n(a data assimilation loop)", ha="right", fontsize=8, color=QUIET)
    save(fig, "15_self_calibration")


# ---------------------------------------------------------------- real pad sizes vs strike error
def fig_padsizes():
    pads = load_pads()
    order = sorted(pads, key=lambda k: ("OCI".index(k[0]), int(k[1:])))
    ringc = {"outer": RED, "central": BLUE, "inner": GREEN}
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_title("Pad half-sizes against strike error: position-in-pad suits the outer ring; inner pads only fit note ID",
                 loc="left", fontsize=11.5, fontweight="bold")
    hs = [pads[k].half_size for k in order]
    ax.bar(range(len(order)), hs, color=[ringc[pads[k].ring] for k in order], alpha=0.75)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{k}\n{pads[k].note}" for k in order], fontsize=6.8)
    for deg, ls in [(1, ":"), (2, "--"), (3, "-.")]:
        e = 350 * np.deg2rad(deg)
        ax.axhline(e, color=INK, ls=ls, lw=1)
        ax.text(-0.5, e + 0.8, f"{deg}\u00b0 at 35 cm = {e:.0f} mm", ha="left", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_ylabel("pad half-size (mm, conservative)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.7, 28.7)
    for t, c, x in [("outer ring", RED, 5.5), ("central ring", BLUE, 17.5), ("inner", GREEN, 26)]:
        ax.text(x, 68, t, ha="center", color=c, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 74)
    fig.tight_layout()
    save(fig, "16_pad_sizes")


# ---------------------------------------------------------------- diode orientation (physical parts)
def fig_diodes():
    fig, ax = blank(10.5, 4.7)
    ax.text(0.2, 4.45, "Which way round: the band (cathode) faces the mux on the 1N4148, and the signal node on the 1N4728",
            fontsize=10.5, fontweight="bold")
    # 1N4148
    y1 = 2.85
    ax.text(0.2, 3.95, "1N4148 signal diode (the rectifier)", fontsize=10, fontweight="bold")
    ax.text(0.2, 3.68, "small orange-red glass body, black band at one end", fontsize=8.5, color=QUIET)
    x, w, h = 1.4, 1.3, 0.38
    ax.plot([x - 0.6, x], [y1, y1], color="#999", lw=2.5)
    ax.plot([x + w, x + w + 0.6], [y1, y1], color="#999", lw=2.5)
    ax.add_patch(FancyBboxPatch((x, y1 - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="#e8604c", ec=INK, lw=1))
    ax.add_patch(Rectangle((x + w - 0.22, y1 - h / 2), 0.14, h, fc="black", ec="black"))
    ax.text(0.75, y1 - 0.4, "from the 1 k\u03a9 /\nzener node", ha="center", fontsize=8, va="top")
    ax.text(3.45, y1 - 0.4, "to 10 nF, 1 M\u03a9\nand the mux", ha="center", fontsize=8, va="top")
    ax.annotate("black band = cathode, towards the mux", (2.55, y1 - 0.2), (1.05, y1 - 1.25), fontsize=8.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    sx = 4.75
    ax.plot([sx - 0.4, sx], [y1, y1], color=INK, lw=1.3)
    ax.add_patch(Polygon([[sx, y1 - 0.17], [sx, y1 + 0.17], [sx + 0.34, y1]], fc="white", ec=INK))
    ax.plot([sx + 0.34, sx + 0.34], [y1 - 0.17, y1 + 0.17], color=INK, lw=2)
    ax.plot([sx + 0.34, sx + 0.74], [y1, y1], color=INK, lw=1.3)
    ax.text(sx + 0.17, y1 - 0.4, "in the diagram:\nthe bar is the band", ha="center", fontsize=8, va="top", color=QUIET)
    # 1N4728, vertical
    zx, zy = 9.4, 2.35
    ax.text(6.4, 3.95, "1N4728 zener (the clamp)", fontsize=10, fontweight="bold")
    ax.text(6.4, 3.68, "larger body, band at one end", fontsize=8.5, color=QUIET)
    ax.plot([zx, zx], [zy + 0.65, zy + 1.0], color="#999", lw=2.5)
    ax.plot([zx, zx], [zy - 0.65, zy - 1.0], color="#999", lw=2.5)
    ax.add_patch(FancyBboxPatch((zx - 0.22, zy - 0.65), 0.44, 1.3, boxstyle="round,pad=0,rounding_size=0.08", fc="#333", ec=INK))
    ax.add_patch(Rectangle((zx - 0.22, zy + 0.38), 0.44, 0.14, fc="#ddd", ec="#ddd"))
    ax.text(zx, zy + 1.1, "to the signal node", ha="center", fontsize=8, va="bottom")
    ax.text(zx, zy - 1.1, "GND", ha="center", fontsize=8.5, va="top", fontweight="bold")
    ax.annotate("band = cathode,\nup to the signal node", (zx - 0.24, zy + 0.45), (6.4, zy + 0.75), fontsize=8.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.text(6.4, zy - 0.35, "band colour varies by maker:\na black body has a grey or\nwhite band; a glass body\nhas a black band", fontsize=7.8, color=QUIET, va="top")
    ax.text(0.2, 0.2, "Check with a meter on diode test: about 0.6 V with the red probe on the plain end (anode) and black on the band (cathode); nothing the other way round.",
            fontsize=8.3, color=INK)
    save(fig, "17_diode_orientation")


for f in [fig_roadmap, fig_stick, fig_xiao, fig_power, fig_firmware, fig_hit, fig_frames,
          fig_mockup, fig_clusters, fig_drift, fig_calflow, fig_phase2, fig_fusion, fig_padpos, fig_selfcal, fig_padsizes, fig_diodes]:
    f()
print(sorted(os.listdir(OUT)))
