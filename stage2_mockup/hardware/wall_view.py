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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def zbuffer(m, el, az, W=700, H=600, col=(0.80, 0.78, 0.72)):
    """Flat-shaded picture of m with a depth buffer. (matplotlib's 3D polygons have none: it
    draws whole triangles in an order that is often wrong, so the wall's long 1 deg strips showed
    through each other as stripes and big triangles.) Same view angles as matplotlib's view_init."""
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = np.cross([0.0, 0.0, 1.0], d); r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(d, r), d])
    V = (m.vertices - m.bounds.mean(0)) @ R.T
    s = 0.9 * min(W, H) / np.ptp(V[:, :2], 0).max()
    P = np.c_[V[:, 0] * s + W / 2, H / 2 - V[:, 1] * s, V[:, 2]]
    light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    k = 0.3 + 0.7 * np.abs(m.face_normals @ light)
    zb = np.full((H, W), -np.inf)
    img = np.ones((H, W, 3))
    for f, kk in zip(m.faces, k):
        t = P[f]
        x0, y0 = np.maximum(np.floor(t[:, :2].min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(t[:, :2].max(0)).astype(int), (W - 1, H - 1))
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax_, ay, az_), (bx, by, bz), (cx, cy, cz) = t
        den = (by - cy) * (ax_ - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax_ - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        z = w0 * az_ + w1 * bz + w2 * cz
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        upd = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (z > sub)
        sub[upd] = z[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = kk * np.array(col)
    return img


def main():
    fig = plt.figure(figsize=(18, 7.5))
    for i, (k, title, views) in enumerate([(0, "wall_0: hanging strap pad, hook and bolt holes", [(15, -20), (15, 160)]),
                                           (2, "wall_2: control-box opening, ledge", [(15, -20), (15, 160)])]):
        m = trimesh.load(os.path.join(HERE, "print", "wall", f"wall_{k}.3mf"), force="mesh")
        for j, (el, az) in enumerate(views):
            ax = fig.add_subplot(1, 4, 1 + 2 * i + j)
            ax.imshow(zbuffer(m, el, az)); ax.set_axis_off()
            ax.set_title(f"{title}\n({'outside' if j == 0 else 'inside'}, as printed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "renders", "wall_segments.png"), dpi=90)
    print("wrote renders/wall_segments.png")


if __name__ == "__main__":
    main()
