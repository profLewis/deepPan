#!/usr/bin/env python3
"""Field of the stick-tip magnet at a Hall sensor under the pad skin.

Model: an axially magnetised cylinder (surface-charge model, faces discretised), its centre a height
H above the sensor plane and its axis along the stick, which meets the pad at ALPHA degrees.
The sensor reads Bz, the field component normal to the pad (a flat SOT-23 / flat-laid TO-92
Hall sensor). Units: mm, T (shown in mT).

    python hall_field.py          # table of detection radii + hall_field.png
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# magnets: name -> (diameter, length, Br in T)
MAGNETS = {
    "4x2 N35": (4.0, 2.0, 1.19),
    "6x2 N35": (6.0, 2.0, 1.19),
    "6x3 N52": (6.0, 3.0, 1.45),
    "6x6 N52": (6.0, 6.0, 1.45),   # two 6x3 stacked
    "8x4 N52": (8.0, 4.0, 1.45),
    "5x10 N52": (5.0, 10.0, 1.45),  # owner's suggestion, axial in the stick tip
}
B_TH = 1.0e-3      # detection threshold, T (1 mT = 60 mV on a DRV5055A1 at 3.3 V, ~75 ADC counts)
B_SAT = 21e-3      # DRV5055A1 linear range at 3.3 V (A2: 42 mT, A3: 85 mT)


def face_points(d, nr=14, nt=28):
    r = (np.arange(nr) + 0.5) / nr * d / 2
    t = (np.arange(nt) + 0.5) / nt * 2 * np.pi
    R, T = np.meshgrid(r, t)
    dA = (d / 2 / nr) * R * (2 * np.pi / nt)
    return np.stack([R * np.cos(T), R * np.sin(T)], -1).reshape(-1, 2), dA.ravel()


def field(mag, alpha_deg, H, X, Y):
    """Bz (T) at sensor-plane points (X, Y) for a magnet whose centre is H above the origin.
    The stick lies in the x-z plane, pointing down towards +x at alpha below horizontal; the
    north face is the one towards the pad (north pole out of the tip)."""
    d, L, Br = MAGNETS[mag]
    a = np.radians(alpha_deg)
    ax = np.array([np.cos(a), 0.0, -np.sin(a)])               # tip direction (N face)
    u = np.array([np.sin(a), 0.0, np.cos(a)])                  # perpendicular, in x-z
    v = np.array([0.0, 1.0, 0.0])
    c = np.array([0.0, 0.0, H])
    pts, dA = face_points(d)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], -1)
    B = np.zeros_like(P)
    for sgn, off in ((+1, L / 2), (-1, -L / 2)):               # +sigma on the N face
        src = c + off * ax + pts[:, :1] * u + pts[:, 1:] * v   # (n,3)
        rv = P[:, None, :] - src[None, :, :]
        r3 = np.linalg.norm(rv, axis=-1) ** 3
        B += sgn * Br / (4 * np.pi) * np.sum(rv * (dA / r3)[..., None], axis=1)
    return B[:, 2].reshape(X.shape)


def field3d(mag, c, ax, P):
    """B (T, 3-vector per point) at points P (n,3) from a magnet centred at c with unit axis ax
    pointing from its S face to its N face."""
    d, L, Br = MAGNETS[mag]
    ax = ax / np.linalg.norm(ax)
    u = np.cross(ax, [0.0, 0.0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0.0, 0.0]); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    pts, dA = face_points(d, 8, 16)
    B = np.zeros_like(P, dtype=float)
    for sgn, off in ((+1, L / 2), (-1, -L / 2)):
        src = c + off * ax + pts[:, :1] * u + pts[:, 1:] * v
        rv = P[:, None, :] - src[None, :, :]
        r3 = np.linalg.norm(rv, axis=-1) ** 3
        B += sgn * Br / (4 * np.pi) * np.sum(rv * (dA / r3)[..., None], axis=1)
    return B


def detect_radius(mag, alpha, H, th=B_TH):
    """Equivalent radius (sqrt(area/pi)) of the region where |Bz| > th, and the peak |Bz|."""
    s = np.linspace(-40, 40, 161)
    X, Y = np.meshgrid(s, s)
    Bz = field(mag, alpha, H, X, Y)
    area = (np.abs(Bz) > th).sum() * (s[1] - s[0]) ** 2
    pos = (Bz < -th).sum() / max((np.abs(Bz) > th).sum(), 1)   # N towards sensor -> Bz < 0
    return np.sqrt(area / np.pi), np.abs(Bz).max(), pos


if __name__ == "__main__":
    print(f"threshold {B_TH*1e3:.1f} mT; R = radius of the region a hit is seen in, peak |Bz|, "
          "share of that region with the expected sign")
    print(f"{'magnet':8s} {'H mm':>5s} " + " ".join(f"{'a=%d' % a:>17s}" for a in (20, 35, 50)))
    for m in MAGNETS:
        for H in (6, 9, 12):
            row = []
            for a in (20, 35, 50):
                R, pk, pos = detect_radius(m, a, H)
                row.append(f"R{R:5.1f} {pk*1e3:5.1f}mT {pos*100:3.0f}%")
            print(f"{m:8s} {H:5d} " + " ".join(row))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = np.linspace(-30, 30, 241)
    X, Y = np.meshgrid(s, s)
    H, a = 9, 35        # real case: magnet centre 6 mm above the playing face, sensor die 3 mm below it
    panels = [("4x2 N35", "4 x 2 mm N35 (in stock)"), ("6x3 N52", "6 x 3 mm N52"),
              ("8x4 N52", "8 x 4 mm N52"), ("5x10 N52", "5 x 10 mm N52 (CHOSEN)")]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 10), constrained_layout=True)
    for axp, (m, name) in zip(axs.ravel(), panels):
        Bz = field(m, a, H, X, Y) * 1e3
        R, pk, _ = detect_radius(m, a, H)
        im = axp.contourf(X, Y, np.clip(Bz, -15, 15), levels=np.linspace(-15, 15, 31), cmap="RdBu_r")
        axp.contour(X, Y, np.abs(Bz), levels=[B_TH * 1e3], colors="k", linewidths=1.2)
        axp.plot(0, 0, "k+")
        axp.annotate("", xy=(8, 0), xytext=(-12, 0), arrowprops=dict(arrowstyle="->"))
        axp.set_title(f"{name}\nseen within about {R:.0f} mm, peak {pk * 1e3:.0f} mT",
                      fontsize=11, fontweight="bold" if "CHOSEN" in name else "normal")
        axp.set_aspect("equal"); axp.set_xlabel("x, mm (stick travels +x)"); axp.set_ylabel("y, mm")
    fig.suptitle(f"Field at one Hall sensor from the stick-tip magnet (stick at {a}° to the pad, "
                 f"magnet centre {H} mm above the sensor)\n+ = sensor; arrow = stick direction; "
                 f"black line = {B_TH * 1e3:.0f} mT detection edge", fontsize=11)
    fig.colorbar(im, ax=axs, shrink=0.8, label="Bz at the sensor, mT (clipped at ±15)")
    fig.savefig(os.path.join(HERE, "hall_field.png"), dpi=120)
    print("wrote hall_field.png")
