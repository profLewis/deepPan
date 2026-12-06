#!/usr/bin/env python3
"""Pictures of the wall segments as printed (bottom edge on the bed): a hook segment, the
control-box segment, and the profile. Writes renders/wall_segments.png."""
import os
import sys

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def shade(ax, m, el, az, col=(0.80, 0.78, 0.72)):
    n = m.face_normals
    light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    k = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    ax.add_collection3d(Poly3DCollection(m.triangles, facecolors=np.outer(k, col), edgecolors="none"))
    b = m.bounds
    ax.set_xlim(b[0, 0], b[1, 0]); ax.set_ylim(b[0, 1], b[1, 1]); ax.set_zlim(b[0, 2], b[1, 2])
    ax.set_box_aspect(b[1] - b[0]); ax.view_init(el, az); ax.set_axis_off()


def main():
    fig = plt.figure(figsize=(18, 7.5))
    for i, (k, title, views) in enumerate([(0, "wall_0: hanging strap pad, hook and bolt holes", [(15, -20), (15, 160)]),
                                           (2, "wall_2: control-box opening, ledge", [(15, -20), (15, 160)])]):
        m = trimesh.load(os.path.join(HERE, "print", "wall", f"wall_{k}.3mf"), force="mesh")
        for j, (el, az) in enumerate(views):
            ax = fig.add_subplot(1, 4, 1 + 2 * i + j, projection="3d")
            shade(ax, m, el, az)
            ax.set_title(f"{title}\n({'outside' if j == 0 else 'inside'}, as printed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "wall_segments.png"), dpi=90)
    print("wrote renders/wall_segments.png")


if __name__ == "__main__":
    main()
