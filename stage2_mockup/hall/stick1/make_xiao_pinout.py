#!/usr/bin/env python3
"""Pinout of the hub XIAO nRF52840 seen from above, with the wire for each pin -> xiao_pinout.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

OFF = "#9a9a9a"
LEFT = [("D0", "Sensor 1 signal", "#1f6fb2"), ("D1", "Sensor 2 signal", "#1f6fb2"), ("D2", "Sensor 3 signal", "#1f6fb2"),
        ("D3", "empty", OFF), ("D4", "empty", OFF), ("D5", "empty", OFF), ("D6", "Sound box GP0", "#c97a00")]
RIGHT = [("5V", "Sound box VCC\n(unplug while USB is in)", "#c0392b"), ("GND", "Sensors'  \u2212  and sound box GND", "#111111"),
         ("3V3", "Sensors'  +", "#c0392b"), ("D10", "empty", OFF), ("D9", "empty", OFF), ("D8", "empty", OFF), ("D7", "empty", OFF)]

fig, ax = plt.subplots(figsize=(13, 9))
ax.set(xlim=(0, 13), ylim=(0, 9)); ax.axis("off")
ax.text(6.5, 8.65, "XIAO nRF52840 from above, USB at the top", ha="center", va="center", fontsize=21, weight="bold")
ax.add_patch(FancyBboxPatch((4.6, 0.5), 3.8, 7.0, boxstyle="round,pad=0,rounding_size=0.3", fc="#22262b", ec="black"))
ax.add_patch(FancyBboxPatch((5.75, 6.95), 1.5, 1.1, boxstyle="round,pad=0,rounding_size=0.12", fc="#c9ccd0", ec="black"))
ax.text(6.5, 7.5, "USB-C", ha="center", va="center", fontsize=14, weight="bold")
for k, (side, x, xt, ha) in enumerate(((LEFT, 4.85, 5.2, "left"), (RIGHT, 8.15, 7.8, "right"))):
    s = -1 if k == 0 else 1
    for i, (pin, use, c) in enumerate(side):
        y = 6.4 - i * 0.88
        used = c != OFF
        ax.add_patch(Circle((x, y), 0.17, fc="#e8b93a", ec="black", zorder=3))
        ax.text(xt, y, pin, color="white" if used else OFF, ha=ha, va="center", fontsize=19, weight="bold")
        if used:
            ax.plot([x + s * 0.17, x + s * 0.95], [y, y], color=c, lw=5, solid_capstyle="round")
        ax.text(x + s * 1.1, y, use, color=c, ha="right" if k == 0 else "left", va="center", fontsize=15, weight="bold" if used else "normal")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xiao_pinout.png"), dpi=110, bbox_inches="tight", facecolor="white")
