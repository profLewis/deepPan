"""Explains the rear end (version B parts; A is the same there): where the board's seat is,
what holds the USB-C, how the cap fits. Writes rear_end_explained.png."""
import os, subprocess, tempfile
import numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from manifold3d import Manifold, Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
SCAD = os.path.join(HERE, "butt_housing.scad")
COL = {"p1Bworld": "#5b6770", "p2Bworld": "#a9b7bf", "capworld": "#3f7fbf", "boardonly": "#2e8b57"}
NAME = {"p1Bworld": "part 1B (lower)", "p2Bworld": "part 2B cover (upper)", "capworld": "cap", "boardonly": "XIAO + USB-C + switch"}


def load(part, tmp):
    f = os.path.join(tmp, part + ".stl")
    subprocess.run(["openscad", "-q", "-D", f'part="{part}"', "-o", f, SCAD], check=True)
    t = trimesh.load(f)
    return Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def fill(ax, polys, c, swap=False, alpha=1.0):
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    v, k = [], []
    for p in polys:
        p = np.asarray(p)
        if len(p) < 3:
            continue
        if swap:
            p = p[:, ::-1]
        v += list(p) + [p[0]]; k += [Path.MOVETO] + [Path.LINETO] * (len(p) - 1) + [Path.CLOSEPOLY]
    if v:
        ax.add_patch(PathPatch(Path(v, k), fc=c, ec="k", lw=0.5, alpha=alpha))


def note(ax, t, xy, xyt):
    ax.annotate(t, xy=xy, xytext=xyt, fontsize=8.5, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.7), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        M = {k: load(k, tmp) for k in COL}
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.6), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))

    # 1: rear face, cap off
    a = ax[0]
    for k in ("p1Bworld", "p2Bworld", "boardonly"):
        fill(a, M[k].slice(0.3).to_polygons(), COL[k])
    for P in M["boardonly"].slice(5.0).to_polygons():          # the board behind, dashed
        P = np.asarray(P); a.plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]], "--", color="#2e8b57", lw=0.8)
    a.set_title("1. Rear face, cap off\n(what you see in your photo)", fontsize=10)
    note(a, "USB-C shell in its opening:\nlower edge on part 1B, upper half\nboxed in by the cover's half-wall", (0, 2.3), (0, 13))
    note(a, "switch knob\nslot (part 1B)", (0, -4.7), (0, -12.5))
    note(a, "cover's half of the\nrear wall (new)", (-6, 5), (-11, 9.5))
    note(a, "board edge behind\n(dashed), flush with OD", (8.9, 0), (11.5, -6))

    # 2: across the board
    a = ax[1]
    for k in ("p1Bworld", "p2Bworld", "boardonly"):
        fill(a, M[k].slice(12.0).to_polygons(), COL[k])
    a.set_title("2. Across the board, 12 mm in:\nthe seat", fontsize=10)
    note(a, "SEAT: ledges in part 1B\n(board edges rest on them)", (8.3, -0.95), (6, -12.5))
    note(a, "cover presses the\nboard's top edges", (8.6, 0.8), (11, 8))
    note(a, "side window: gold pads\nflush, under the tape", (9.1, -0.1), (12.5, 2.5))
    note(a, "XIAO 17.8 wide\n(pocket 18.0)", (0, -0.1), (-6.5, -12.5))

    # 3: along the stick, rear end, cap on
    a = ax[2]
    for k in ("p1Bworld", "p2Bworld", "capworld", "boardonly"):
        fill(a, M[k].warp_batch(lambda V: V[:, [1, 2, 0]]).slice(0.0).to_polygons(), COL[k], swap=True)
    a.set_title("3. Along the stick, cut through the middle, cap on", fontsize=10)
    note(a, "cap clips over the round spigot\n(half on each part): holds the\ntwo halves together at the back", (-0.2, -8.6), (-8, -12.5))
    note(a, "USB-C flush with the\nrear face; cap's plug\ngoes 1.5 mm into it", (0.2, 2.3), (-9, 11))
    note(a, "cover's half-wall\nover the USB-C", (1.2, 4.5), (8, 11.5))
    note(a, "board on the ledge,\nrear edge in the wall", (10, -0.1), (16, -12.5))
    note(a, "switch, lying across", (3, -4.7), (4, -12.5))
    for x0, lim in ((0, (-11, 11)), (1, (-11, 11))):
        ax[x0].set_xlim(*lim); ax[x0].set_ylim(-14, 15)
    ax[2].set_xlim(-14, 26); ax[2].set_ylim(-14, 15)
    for a in ax:
        a.set_aspect("equal"); a.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=COL[k], ec="k", label=NAME[k]) for k in COL], loc="lower center", ncol=4, fontsize=9)
    fig.suptitle("Rear end: seat, USB-C and cap (same in versions A and B)", fontsize=13, fontweight="bold")
    out = os.path.join(HERE, "rear_end_explained.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
