"""Diagram: the v6 butt-end housing on the stick, two battery versions, to scale.
  A: 500839 100 mAh (7.6 x 4.8 x 38.8) inside a 9.5 x 65 mm bore (the brief).
  B: E-flite 150 mAh (42.5 x 12.2 x 5.5) on a half-lap flat, parts 1/2 lengthened as a sleeve.
Sections come from butt_housing.scad (OpenSCAD -> STL -> slice). Writes stick_layout_versions.png.
Run from anywhere: python stage1_sticks/hardware/butt_housing/make_layout_fig.py"""
import os, subprocess, tempfile
import numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle, Circle, Wedge, Polygon as MPoly
from manifold3d import Manifold, Mesh
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
SCAD = os.path.join(HERE, "butt_housing.scad")

# --- housing numbers (match butt_housing.scad) ---
R, R_IN, BULK, Z_CR1, Z_SH1 = 9.3, 8.4, 2.2, 23.4, 31.4
PCB_TOP, PCB_BOT, USB_Y = 0.7, -0.9, 2.3
SW_Y, TG_Z0, TG_W = -4.7, 2.8, 3.2
BAT_Z0, FLAT_Y, Z_BAY1, Z_B1, R_TIP = 30.5, -0.5, 74.0, 82.0, 7.0   # version B
RW = 12.7 / 2                                   # stick radius
TAPE = 0.5
Z_END = 135                                     # drawn length of stick

C = dict(p1="#5b6770", p2="#a9b7bf", cap="#3f7fbf", pcb="#2e8b57", metal="#c0c0c0",
         wood="#d9b77e", woodd="#b8915a", bat="#e8c33a", sw="#444444", tape="#222222",
         red="#d62728", blk="#111111", knob="#e0e0e0")


def stl(part, tmp):
    f = os.path.join(tmp, part + ".stl")
    subprocess.run(["openscad", "-q", "-D", f'part="{part}"', "-o", f, SCAD], check=True)
    t = trimesh.load(f)
    return Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32),
                         tri_verts=np.asarray(t.faces, np.uint32)))


def to_shapely(polys):
    """manifold polygons (outer + holes, any order) -> shapely, by even-odd."""
    g = Polygon()
    for p in polys:
        if len(p) > 2:
            g = g.symmetric_difference(Polygon(p).buffer(0))
    return g


def long_section(m):            # cut at x = 0 -> shapely in (z, y)
    g = to_shapely(m.warp_batch(lambda V: V[:, [1, 2, 0]]).slice(0.0).to_polygons())
    from shapely.affinity import affine_transform
    return affine_transform(g, [0, 1, 1, 0, 0, 0])        # (y, z) -> (z, y)


def cross_section(m, z):        # cut at z -> shapely in (x, y)
    return to_shapely(m.slice(z).to_polygons())


def draw(ax, g, fc, ec="k", lw=0.4, z=2, alpha=1):
    if g.is_empty:
        return
    for p in getattr(g, "geoms", [g]):
        if p.geom_type != "Polygon" or p.area < 1e-3:
            continue
        verts, codes = [], []
        for ring in [p.exterior] + list(p.interiors):
            c = np.asarray(ring.coords)
            verts += list(c); codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes), fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))


def wire(ax, pts, col, lw=1.6):
    p = np.asarray(pts, float)
    ax.plot(p[:, 0], p[:, 1], color=col, lw=lw, zorder=8, solid_capstyle="round", solid_joinstyle="round")


def label(ax, txt, xy, xytext, fs=7.5):
    ax.annotate(txt, xy=xy, xytext=xytext, fontsize=fs, ha="center", va="center", zorder=20,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#333333"),
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def switch_side(ax):
    # SS-12D00G3 lying across the stick (cut through its middle): body in the bulkhead's
    # recess, knob through the slot, middle pin into the cavity under the board
    ax.add_patch(Rectangle((1.4, SW_Y - 1.85), 3.8, 3.7, fc=C["sw"], ec="k", lw=0.4, zorder=6))
    ax.add_patch(Rectangle((-0.8, SW_Y - 0.8), 2.2, 1.6, fc=C["knob"], ec="k", lw=0.4, zorder=6))
    ax.plot([5.2, 8.2], [SW_Y, SW_Y], color="#999999", lw=1.4, zorder=6)


def profile(version):
    """outer radius along z (housing + sleeve + stick), for the outside view and the tape."""
    zs = [0, 1.5, 2.4]; rs = [8.4, 8.4, R]
    if version == "A":
        zs += [Z_CR1, Z_CR1 + 8.0, Z_END]; rs += [R, RW, RW]
    else:
        zs += [Z_BAY1, Z_B1, Z_B1 + 0.01, Z_END]; rs += [R, R_TIP, RW, RW]
    return np.array(zs), np.array(rs)


def outside(ax, version, cap):
    zs, rs = profile(version)
    z = np.linspace(TG_Z0, Z_END, 600); r = np.interp(z, zs, rs) + TAPE
    ax.fill_between(z, -r, r, color="#2b2b2b", zorder=3)                      # grip tape
    for zz in np.arange(TG_Z0 + 4, Z_END, 6.0):                              # tape wrap lines
        rr = np.interp(zz, zs, rs) + TAPE
        ax.plot([zz, zz + 3.0], [-rr, rr], color="#444444", lw=0.7, zorder=4)
    zb = np.linspace(-0.1, TG_Z0, 20); rb = np.interp(zb, zs, rs)
    ax.fill_between(zb, -rb, rb, color=C["p1"], zorder=3)                    # bare housing end
    ring = box(TG_Z0 + 0.1, -(R + 0.5), TG_Z0 + 3.1, R + 0.5)
    draw(ax, ring, C["cap"], z=5)                                             # TPU tether ring
    draw(ax, cap.convex_hull, C["cap"], z=5)                                  # TPU cap, solid from outside
    ax.plot([TG_Z0 + 1.6, TG_Z0 + 1.6, -4], [R + 0.5, R + 2.3, R + 2.3], color=C["cap"], lw=2.2, zorder=4)  # strap
    ax.text(Z_END - 2, 0, "stick continues ->", fontsize=7, ha="right", va="center", color="w", zorder=6)


def section(ax, version, P1, P2, CAP, BRD):
    zs, rs = profile(version)
    # wood
    if version == "A":
        wood = box(Z_SH1, -RW, Z_END, RW).difference(box(Z_SH1 - 1, -4.75, Z_SH1 + 65, 4.75))
        p1 = P1; p2 = P2
    else:
        wood = EXTRA['stickB']; p1 = EXTRA['p1B']; p2 = EXTRA['p2B']
    draw(ax, wood, C["wood"], z=1)
    draw(ax, p1, C["p1"], z=2)
    draw(ax, p2, C["p2"], z=2)
    draw(ax, CAP, C["cap"], z=2)
    draw(ax, BRD, C["pcb"], z=4)
    # tape over the outside
    z = np.linspace(TG_Z0, Z_END, 400); r = np.interp(z, zs, rs)
    for s in (1, -1):
        ax.fill_between(z, s * r, s * (r + TAPE), color=C["tape"], zorder=3, lw=0)
    ax.add_patch(Rectangle((TG_Z0 + 0.1, R - 0.3), 3.0, 0.8, fc=C["cap"], ec="none", zorder=4))
    ax.add_patch(Rectangle((TG_Z0 + 0.1, -R - 0.5), 3.0, 0.8, fc=C["cap"], ec="none", zorder=4))
    switch_side(ax)
    # battery + wires
    if version == "A":
        zb0, zb1 = 46.0, 46.0 + 38.8
        ax.add_patch(Rectangle((zb0, -3.8), 38.8, 7.6, fc=C["bat"], ec="k", lw=0.5, zorder=5))
        ax.add_patch(Rectangle((zb0 - 1.6, -2.2), 1.6, 4.4, fc="#6b8e23", ec="k", lw=0.4, zorder=5))  # PCM
        ax.text((zb0 + zb1) / 2, 0, "500839  3.7 V 100 mAh  (PCM)", fontsize=7, ha="center", va="center", zorder=6)
        red = [(zb0 - 1.6, 1.0), (40, 1.0), (30, 1.0), (22, -2.2), (9, -2.2), (8.4, SW_Y)]
        blk = [(zb0 - 1.6, -1.0), (40, -1.0), (30, -1.0), (21, -3.0), (6.0, -3.0), (5.0, PCB_BOT)]
    else:
        zb0, zb1 = BAT_Z0, BAT_Z0 + 42.5
        ax.add_patch(Rectangle((zb0 + 7, FLAT_Y), 35.5, 5.5, fc=C["bat"], ec="k", lw=0.5, zorder=5))
        ax.add_patch(Rectangle((zb0, FLAT_Y), 7, 5.5, fc="#111111", ec="k", lw=0.5, zorder=5))       # plug block
        ax.add_patch(Rectangle((zb0 - 5.5, FLAT_Y + 1.15), 5.5, 3.2, fc="white", ec="k", lw=0.5, zorder=5))  # pigtail plug
        ax.text(zb0 + 24, FLAT_Y + 2.75, "E-flite 150 mAh  (no PCM)", fontsize=7, ha="center", va="center", zorder=6)
        red = [(zb0 - 5.5, 3.2), (23.6, 3.2), (23.2, -2.2), (9, -2.2), (8.2, SW_Y)]
        blk = [(zb0 - 5.5, 1.8), (24.4, 1.8), (24.0, -3.0), (6.0, -3.0), (5.0, PCB_BOT)]
    wire(ax, red, C["red"]); wire(ax, blk, C["blk"])
    wire(ax, [(8.2, SW_Y), (7.4, -6.9), (4.0, -6.9), (3.0, -2.5), (3.2, PCB_BOT)], C["red"], lw=1.2)  # switch outer pin -> BAT+
    return zb0, zb1


def battery_cross(ax, version):
    if version == "A":
        ax.add_patch(Wedge((0, 0), RW + TAPE, 0, 360, width=TAPE, fc=C["tape"], zorder=1))
        ax.add_patch(Circle((0, 0), RW, fc=C["wood"], ec="k", lw=0.5, zorder=2))
        ax.add_patch(Circle((0, 0), 4.75, fc="white", ec="k", lw=0.5, zorder=3))
        ax.add_patch(Rectangle((-2.4, -3.8), 4.8, 7.6, fc=C["bat"], ec="k", lw=0.5, zorder=4))
        ax.set_title("A-A: battery\nin the 9.5 mm bore\n(0.25 mm a side)", fontsize=8)
    else:
        ax.add_patch(Wedge((0, 0), R + TAPE, 0, 360, width=TAPE, fc=C["tape"], zorder=1))
        draw(ax, cross_section(EXTRA["p1Bm"], 50.0), C["p1"], z=2)
        draw(ax, cross_section(EXTRA["p2Bm"], 50.0), C["p2"], z=2)
        draw(ax, cross_section(EXTRA["stickBm"], 50.0), C["wood"], z=3)
        ax.add_patch(Rectangle((-6.1, FLAT_Y), 12.2, 5.5, fc=C["bat"], ec="k", lw=0.5, zorder=4))
        ax.set_title("A-A: battery on\nthe half-lap flat\n(0.2 mm clear)", fontsize=8)


def board_cross(ax, P1, P2, BRD, z=12.0):
    ax.add_patch(Wedge((0, 0), R + TAPE, 0, 360, width=TAPE, fc=C["tape"], zorder=1))
    draw(ax, cross_section(P1, z), C["p1"], z=2)
    draw(ax, cross_section(P2, z), C["p2"], z=2)
    draw(ax, cross_section(BRD, z), C["pcb"], z=3)
    ax.plot([-1.0, 1.5], [-3.0, -2.2], ".", color="w", ms=0)  # keep limits
    ax.add_patch(Circle((-1.2, -2.2), 0.35, fc=C["red"], zorder=4))
    ax.add_patch(Circle((1.2, -3.0), 0.35, fc=C["blk"], zorder=4))
    ax.set_title("B-B: board\n18.6 OD, 0.9 walls\n~19.6 over tape", fontsize=8)


EXTRA = {}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        P1m, P2m, CAPm, BRDm = (stl(p, tmp) for p in ("part1", "p2world", "capworld", "boardonly"))
        for k, part in (("p1Bm", "p1Bworld"), ("p2Bm", "p2Bworld"), ("stickBm", "stickB")):
            EXTRA[k] = stl(part, tmp)
    for k in ("p1B", "p2B", "stickB"):
        EXTRA[k] = long_section(EXTRA[k + "m"])
    P1, P2, CAP, BRD = (long_section(m) for m in (P1m, P2m, CAPm, BRDm))

    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(4, 4, width_ratios=[4.2, 4.2, 1.15, 1.15], height_ratios=[0.8, 1.6, 0.8, 1.6],
                          hspace=0.35, wspace=0.12)
    for k, (ver, title) in enumerate((("A", "A  -  500839 100 mAh in a 9.5 x 65 mm bore (the brief)"),
                                      ("B", "B  -  E-flite 150 mAh on a half-lap: printed parts 1B + 2B"))):
        r0 = 2 * k
        ax0 = fig.add_subplot(gs[r0, 0:2]); ax1 = fig.add_subplot(gs[r0 + 1, 0:2])
        axa = fig.add_subplot(gs[r0:r0 + 2, 2]); axb = fig.add_subplot(gs[r0:r0 + 2, 3])
        outside(ax0, ver, CAP)
        ax0.set_title(title + ":  how it looks", fontsize=11, loc="left", fontweight="bold")
        zb0, zb1 = section(ax1, ver, P1, P2, CAP, BRD)
        pod = Z_CR1 + 8 if ver == "A" else Z_B1
        for ax in (ax0, ax1):
            ax.set_xlim(-24, Z_END); ax.set_ylim(-14, 14); ax.set_aspect("equal"); ax.axis("off")
        # dimension: pod length
        ax0.annotate("", xy=(-8.5, -12), xytext=(pod, -12), arrowprops=dict(arrowstyle="<->", lw=0.8))
        ax0.text(pod / 2 - 4, -12.9, f"{pod + 8.5:.0f} mm from the cap tip to where the stick is bare 12.7 mm (+ tape)",
                 fontsize=7.5, ha="center", va="top")
        label(ax0, "TPU cap (USB-C plug;\ncovers the switch)", (-6, -4), (-17, -10))
        label(ax0, "TPU tether ring\n+ strap", (TG_Z0 + 1.6, R + 0.5), (-14, 10))
        label(ax0, "grip tape over housing" + ("" if ver == "A" else " + sleeve") + " and stick",
              (pod - 6, R + 0.5), (pod + 30, 12.5))
        ax1.set_title("section along the stick, through the board, switch and battery.   red: battery + -> switch "
                      "centre pin, switch outer pin -> BAT+;  black: battery - -> BAT-", fontsize=9, loc="left")
        # left column
        label(ax1, "USB-C (flush\nwith rear face)", (1.0, USB_Y), (-16, 8))
        label(ax1, "switch knob\nthrough slot", (-1.0, SW_Y), (-16, -1.5))
        label(ax1, "BAT+ / BAT-\n(board underside)", (4.2, PCB_BOT), (-16, -10))
        # top row
        label(ax1, "XIAO nRF52840 Sense\n(sanded to 16.5 mm)", (14, 0.7), (10, 12))
        label(ax1, "part 2 cover" if ver == "A" else "part 2B cover", (20, 8.8), (28, 12))
        # bottom row
        label(ax1, "SS-12D00G3 lying\nacross, in recess", (3.2, SW_Y - 1.8), (10, -12))
        label(ax1, "part 1 cradle" if ver == "A" else "part 1B cradle + sleeve", (16, -8.7), (30, -12))
        if ver == "A":
            label(ax1, "tenon glued in the bore\n(5.5 mm wire hole)", (37, 4.5), (46, 12))
            label(ax1, "9.5 x 65 mm bore", (90, 4.0), (100, 12))
            label(ax1, "PCM board + 30 AWG leads", (zb0 - 0.8, 2.2), (52, -12))
        else:
            label(ax1, "pigtail plug in the\nbattery's black block", (zb0 - 3, 4.4), (46, 12.2))
            label(ax1, "1.75 mm filament pins", (35.5, 0.7), (66, 12.2))
            label(ax1, "half-lap: stick cut to a flat 0.5 mm\nbelow centre, 44 mm long", (55, -1.0), (62, -12))
            label(ax1, "collar on the round stick", (78, -7.5), (98, -12))
        ax1.axvline(zb0 + 15, ymin=0.12, ymax=0.88, color="#888888", lw=0.6, ls="--", zorder=9)
        ax1.text(zb0 + 15, 12.2, "A", fontsize=8, ha="center", color="#555555")
        ax1.axvline(12, ymin=0.12, ymax=0.88, color="#888888", lw=0.6, ls="--", zorder=9)
        ax1.text(12, 12.2, "B", fontsize=8, ha="center", color="#555555")
        battery_cross(axa, ver)
        board_cross(axb, P1m, P2m, BRDm)
        for ax in (axa, axb):
            ax.set_xlim(-11, 11); ax.set_ylim(-11, 11); ax.set_aspect("equal"); ax.axis("off")
    notes = ("A: pod 40 mm incl. cap; 100 mAh with protection; ~10-15 h with the gyro on (estimate, not measured; the brief's 20 h was gyro off).   "
             "B: pod 90 mm and the stick carved; 150 mAh but unprotected: firmware reports voltage, stop at 3.3 V.\n"
             "Both: XIAO charges at 50 mA through the rear USB-C (switch ON). Same cap, cover, switch and board end. "
             "Grip ~19.6 mm over tape at the pod (brief asked ~17.5: a 16.5 mm board can't sit in a 16.5 mm tube).")
    fig.text(0.02, 0.015, notes, fontsize=8.5, va="bottom")
    out = os.path.join(HERE, "stick_layout_versions.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
