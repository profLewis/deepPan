#!/usr/bin/env python3
"""Close-up of one joint between two bowl pieces, to scale: (1) cut across the joint,
(2) seen from below with a splice plate, (3) the same joint with a spider-frame rib instead.
Writes renders/joint_detail.png."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
PLA, TPU, TILE, STEEL, BRASS = "#d9d4c7", "#a78bdb", "#efe3b8", "#6b7280", "#c8a24a"


def bowl_section(ax, under_plate=True, rib=False):
    T = 10.0                                  # bowl piece thickness at this joint (>= 6)
    # two bowl pieces, joint face at x = 0
    ax.add_patch(Rectangle((-40, 0), 40, T, fc=PLA, ec="k"))
    ax.add_patch(Rectangle((0, 0), 40, T, fc=PLA, ec="k"))
    ax.text(-28, T / 2 + 1.5, "bowl piece C3", ha="center", fontsize=9)
    ax.text(28, T / 2 + 1.5, "bowl piece O3", ha="center", fontsize=9)
    ax.plot([0, 0], [0, T], color="#b45309", lw=2.5)
    ax.annotate("joint face, epoxied", (0, T * 0.8), (8, T + 9), fontsize=8, color="#b45309",
                arrowprops=dict(arrowstyle="->", color="#b45309"))
    # above: TPU trays and tiles (context)
    ax.add_patch(Rectangle((-40, T), 38.8, 2, fc=TPU, ec="none")); ax.add_patch(Rectangle((1.2, T), 38.8, 2, fc=TPU, ec="none"))
    ax.add_patch(Rectangle((-1.2, T), 2.4, 9, fc=TPU, ec="none"))
    ax.add_patch(Rectangle((-40, T + 2), 38.8, 7, fc=TILE, ec="#999")); ax.add_patch(Rectangle((1.2, T + 2), 38.8, 7, fc=TILE, ec="#999"))
    ax.text(-20, T + 5.5, "tile (on its TPU tray)", ha="center", fontsize=8, color="#555")
    ax.text(0, T + 10, "groove", ha="center", fontsize=8, color="#6d28d9")
    # pin: horizontal, across the joint, 3 mm above the underside
    ax.add_patch(Rectangle((-6.5, 3 - 1.6), 13, 3.2, fc="white", ec="#555", ls="--"))
    ax.add_patch(Rectangle((-6, 3 - 1.5), 12, 3.0, fc=STEEL, ec="k"))
    ax.annotate("steel pin 3 x 12 mm, lying flat ACROSS the joint:\n6 mm into each piece (hole 3.2 x 6.5 each side)",
                (-4, 3), (-44, -21), fontsize=8, arrowprops=dict(arrowstyle="->"))
    if under_plate:
        ax.add_patch(Rectangle((-18, -4), 36, 4, fc="#93c5fd", ec="k"))
        ax.text(0, -2, "splice plate (PLA)", ha="center", va="center", fontsize=8)
        for x in (-10, 10):
            ax.add_patch(Rectangle((x - 2, 0), 4, 5, fc=BRASS, ec="k"))                 # insert
            ax.add_patch(Rectangle((x - 1.5, -4), 3, 8.5, fc=STEEL, ec="k"))             # screw
            ax.add_patch(Rectangle((x - 2.8, -6), 5.6, 2, fc=STEEL, ec="k"))             # head
        ax.annotate("M3 screw up into a brass\nheat-set insert in the piece", (11.5, -2), (20, -14), fontsize=8,
                    arrowprops=dict(arrowstyle="->"))
    if rib:
        ax.add_patch(Rectangle((-7, -12), 14, 12, fc="#93c5fd", ec="k"))
        ax.text(0, -9, "spider rib\n(PLA, 14 x 12)", ha="center", va="center", fontsize=8)
        for x in (-25, 25):
            pass
        ax.add_patch(Rectangle((-5.5, 0), 4, 5, fc=BRASS, ec="k"))
        ax.add_patch(Rectangle((-5, -12), 3, 16.5, fc=STEEL, ec="k"))
        ax.annotate("rib runs ALONG the joint (into the page),\nscrewed up into the pieces every ~40 mm,\nalternately into C3 and O3", (7, -6), (14, -18), fontsize=8,
                    arrowprops=dict(arrowstyle="->"))
    ax.annotate("", (-40, -24), (40, -24), arrowprops=dict(arrowstyle="<->", color="#999"))
    ax.text(0, -26.5, "80 mm", ha="center", fontsize=7, color="#999")
    ax.text(-39, -1.2 if not (under_plate or rib) else 0.6, "underside", fontsize=7, color="#555")
    ax.set_xlim(-44, 52); ax.set_ylim(-30, 24); ax.set_aspect("equal"); ax.axis("off")


def below(ax):
    ax.add_patch(Rectangle((-40, -30), 40, 60, fc=PLA, ec="k"))
    ax.add_patch(Rectangle((0, -30), 40, 60, fc=PLA, ec="k"))
    ax.plot([0, 0], [-30, 30], color="#b45309", lw=2.5)
    ax.text(-20, 24, "C3", ha="center", fontsize=10); ax.text(20, 24, "O3", ha="center", fontsize=10)
    ax.text(1.5, 27, "joint", color="#b45309", fontsize=8)
    ax.add_patch(Rectangle((-18, -12), 36, 24, fc="#93c5fd", ec="k", alpha=0.95))
    for x in (-10, 10):
        for y in (-6, 6):
            ax.add_patch(Circle((x, y), 2.8, fc=STEEL, ec="k"))
    ax.text(0, -15.5, "splice plate, 4 x M3", ha="center", fontsize=8)
    for y in (-22, 20):                                    # pins, hidden inside (dashed)
        ax.add_patch(Rectangle((-6, y - 1.5), 12, 3, fc="none", ec="#374151", ls="--", lw=1.2))
    ax.annotate("pins (inside the pieces,\nhidden): they cross the joint", (6, 20), (12, 33), fontsize=8,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-44, 52); ax.set_ylim(-34, 40); ax.set_aspect("equal"); ax.axis("off")


def main():
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.5))
    bowl_section(axs[0], under_plate=True)
    axs[0].set_title("A. Cut across a joint: pin + splice plate", fontsize=11, loc="left")
    below(axs[1])
    axs[1].set_title("A. The same joint seen from below", fontsize=11, loc="left")
    bowl_section(axs[2], under_plate=False, rib=True)
    axs[2].set_title("B. Spider frame instead: a rib under the joint", fontsize=11, loc="left")
    fig.suptitle("How two bowl pieces join (to scale, mm). Pins line the pieces up; plates or ribs underneath take the load; epoxy on the faces.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "joint_detail.png"), dpi=110)
    print("wrote renders/joint_detail.png")


if __name__ == "__main__":
    main()
