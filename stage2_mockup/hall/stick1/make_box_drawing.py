#!/usr/bin/env python3
"""Wiring of the stand-alone player (BOX.md) -> wiring_box.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

RED, BLK, SIG, TX = "#c0392b", "#222222", "#1f6fb2", "#d17c00"
fig, ax = plt.subplots(figsize=(13, 7.6))
ax.set(xlim=(0, 130), ylim=(0, 76)); ax.axis("off")


def box(x, y, w, h, c, title, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=c, ec="#444"))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", weight="bold", fontsize=size)


def wire(p, c, lw=2):
    ax.plot(*zip(*p), color=c, lw=lw, solid_joinstyle="round")


ax.text(65, 73, "Stand-alone 3-pad player: stick (Bluetooth) + spare XIAO + sound box", ha="center", fontsize=14, weight="bold")

for i, y in enumerate((52, 34, 16)):                                    # sensors
    box(2, y - 6, 17, 13, "#eef3f8", f"Sensor {i + 1}: {'CFG'[i]}")
    for k, (t, c) in enumerate((("left leg", RED), ("middle leg", BLK), ("right leg", SIG))):
        ax.text(18.3, y + 2 - 3 * k, t, ha="right", va="center", fontsize=8, color=c)
    wire([(19.3, y + 2), (24 , y + 2), (24, 62)], RED, 1.6)
    wire([(19.3, y - 1), (27, y - 1), (27, 7)], BLK, 1.6)
    ax.plot([31, 31], [y + 2, y + 0.9], color=RED, lw=1.4)              # 104 across left and middle legs
    ax.plot([24, 31], [y + 2, y + 2], color=RED, lw=1.4)
    ax.plot([27, 31], [y - 1, y - 1], color=BLK, lw=1.4)
    ax.plot([31, 31], [y - 1, y + 0.1], color=BLK, lw=1.4)
    for dy in (0.9, 0.1):
        ax.plot([29.6, 32.4], [y + dy, y + dy], color="#444", lw=2)
    ax.text(33, y + 0.5, "104, left to middle leg", fontsize=7.5, va="center")
    ax.add_patch(Rectangle((33, y - 5), 8, 2, fc="#f3e2b3", ec="#444"))
    ax.text(37, y - 4, "1 k", ha="center", va="center", fontsize=8)
    wire([(19.3, y - 4), (33, y - 4)], SIG)
    ty = 45 - 4 * i
    x = 51 + 1.6 * (i if i < 2 else 1.0) if i else 51
    x = (54.5, 53, 51.5)[i]
    wire([(41, y - 4), (x, y - 4), (x, ty), (59, ty)], SIG)
    ax.plot([45, 45], [y - 4, y - 5.6], color=SIG, lw=1.4)              # 104 to GND
    for dy in (5.6, 6.4):
        ax.plot([43.6, 46.4], [y - dy, y - dy], color="#444", lw=2)
    ax.plot([45, 45], [y - 6.4, y - 8], color=BLK, lw=1.4)
    ax.text(47, y - 7.4, "104\nto GND", fontsize=7.5, va="center")
wire([(24, 62), (57, 62), (57, 49), (59, 49)], RED)
wire([(27, 7), (56.5, 7), (56.5, 29), (59, 29)], BLK)
ax.text(40, 63, "+ rail: 3V3 only, never 5 V", color=RED, fontsize=9, ha="center")
ax.text(41, 4.4, "- rail: GND", fontsize=9, ha="center")
ax.text(2, 1.2, "Six 104s in all: two per sensor. Put the left-to-middle one close to the sensor.", fontsize=9)

box(59, 26, 19, 30, "#e7f4ea", "Spare XIAO nRF52840", 8.5)
for t, y in (("3V3", 49), ("D0", 45), ("D1", 41), ("D2", 37), ("GND", 29)):
    ax.text(60, y, t, va="center", fontsize=9)
for t, y in (("5V", 45), ("GND", 41), ("D6 (TX)", 37)):
    ax.text(77.3, y, t, va="center", ha="right", fontsize=9)
box(59, 64, 19, 5.5, "#fdf1dd", "Stick (TenorStick-L)", 9)
ax.annotate("", (68.5, 57), (68.5, 63.5), arrowprops=dict(arrowstyle="->", ls="--", color="#1f6fb2", lw=2))
ax.text(69.7, 60.3, "Bluetooth", fontsize=8.5, color="#1f6fb2", va="center")

box(95, 14, 33, 50, "#ececf2", "SEENGREAT expansion board", 9)
ax.add_patch(Rectangle((105.5, 27), 18, 28, fc="#cfe0f5", ec="#444"))
ax.text(114.5, 41, "Pico H\n(on top)\n\nPico-Audio\n(middle)\n\nUSB ends\nall together", ha="center", va="center", fontsize=9)
ax.text(114.5, 23.5, "VCC jumper: 5V side\nMIC and BUZZER caps: off", ha="center", va="center", fontsize=8.5)
for t, y in (("VCC", 45), ("GND", 41), ("GP0", 37), ("GP1", 33)):
    ax.text(96, y, t, va="center", fontsize=9)
ax.text(100, 48.4, "GP0/GP1\nconnector", fontsize=8, ha="center", va="center")
wire([(78.3, 45), (94.7, 45)], RED); wire([(78.3, 41), (94.7, 41)], BLK); wire([(78.3, 37), (94.7, 37)], TX)
ax.text(86.5, 46.1, "5 V", color=RED, fontsize=8.5, ha="center")
ax.text(86.5, 38.1, "hits", color=TX, fontsize=8.5, ha="center")
ax.text(86.5, 32.6, "GP1: leave\nunconnected", fontsize=8, ha="center", va="center")

box(95, 1.5, 15, 8, "#fbe6e4", "3.7 V LiPo", 9)
ax.text(102.5, 3.6, "500 mAh or more", ha="center", fontsize=8)
wire([(101.5, 9.8), (101.5, 13.7)], RED); wire([(103.5, 9.8), (103.5, 13.7)], BLK)
ax.text(105, 11.7, "3.7V BAT socket (check + and -)", fontsize=8, va="center")
box(113, 66, 15, 4.5, "#f3f3f3", "Speakers", 9)
wire([(125.5, 65.7), (125.5, 50), (123.7, 50)], RED); wire([(127, 65.7), (127, 48), (123.7, 48)], BLK)
fig.savefig("wiring_box.png", dpi=130, bbox_inches="tight")
