#!/usr/bin/env python3
"""TPU top layers as printed (flat, face up), lit from the side so the punch marks show.
Writes renders/tpu_tops.png.  Usage: python top_view.py [I3 O0]"""
import os
import sys

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    pads = sys.argv[1:] or ["I3", "O0"]
    fig, axs = plt.subplots(1, len(pads), figsize=(6.5 * len(pads), 6.5))
    light = np.array([-0.7, 0.5, 0.5]); light /= np.linalg.norm(light)
    for ax, pad in zip(np.atleast_1d(axs), pads):
        m = trimesh.load(os.path.join(HERE, "print", "tpu_top", f"top_{pad}.3mf"), force="mesh")
        up = m.face_normals[:, 2] > 0.05
        T = m.triangles[up]
        k = 0.3 + 0.7 * np.clip(m.face_normals[up] @ light, 0, 1)
        ax.add_collection(PolyCollection(T[:, :, :2], facecolors=np.outer(k, [0.62, 0.52, 0.86]), edgecolors="none"))
        ax.autoscale(); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        e = m.extents
        ax.set_title(f"top_{pad}.3mf: {e[0]:.0f} x {e[1]:.0f} x {e[2]:.1f} mm, {m.volume / 1000:.1f} cm3", fontsize=10, loc="left")
    fig.suptitle("TPU top layers as printed, face up: the punch marks along the note's groove", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "tpu_tops.png"), dpi=110)
    print("wrote renders/tpu_tops.png")


if __name__ == "__main__":
    main()
