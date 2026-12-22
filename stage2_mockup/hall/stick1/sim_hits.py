#!/usr/bin/env python3
"""Test the firmware's hit detector (../../firmware/p2_stick1/hit.h) on simulated strokes, before
any hardware: the tip magnet's field (hall_field.py) at the rig's 8 sensors, through the RC filter,
with noise and the A1's clipping.

    python sim_hits.py [--n 200] [--noise 0.1] [--hit 1.0] [--direct]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from matplotlib.path import Path

import rig
sys.path.insert(0, os.path.join(rig.HERE, ".."))
from hall_field import MAGNETS, field3d  # noqa: E402

MAG = "5x10 N52"
TIP_H, DEPTH = 6.0, 3.15      # magnet centre above the face at contact; face to Hall element (2.5 + 0.65)
DT = 100e-6                   # scan period, s
FC = 1 / (2 * np.pi * 1e3 * 100e-9)
HARNESS = r'''
#include <cstdio>
#include <cstdlib>
#include "hit.h"
int main(int c, char **v) { HitDetector d; int n = atoi(v[3]); d.hitMt = atof(v[1]); d.noiseMt = atof(v[2]); float b[8]; unsigned t; Hit h;
  while (scanf("%u", &t) == 1) { for (int i = 0; i < n; i++) if (scanf("%f", b + i) != 1) return 1;
    if (d.step(t, b, n, h)) printf("%u %d %f %f\n", h.t, h.sensor, h.mT, h.speed); } }
'''


def pole_field(c, ax, P):
    """Bz (mT) at P (n,3) for magnet centres c (m,3): each end face as one point pole. Much faster
    than field3d; main() checks it against field3d at contact distance."""
    d, L, Br = MAGNETS[MAG]
    out = 0
    for sg in (1, -1):
        r = P[None] - (c + sg * L / 2 * ax)[:, None]
        out = out + sg * Br * d * d / 16 * r[..., 2] / np.linalg.norm(r, axis=-1) ** 3 * 1e3
    return out


def stroke(rng, xy, speed, kind):
    """Heights and x, y of the tip against time. kind: hit, place (slow), pass (sweep over, no contact)."""
    if kind == "pass":
        t = np.arange(0, 0.12, DT)
        a = rng.uniform(0, 2 * np.pi)
        s = (t - 0.06) * speed * 1e3
        return t, np.full_like(t, rng.uniform(25, 50)), xy + s[:, None] * [np.cos(a), np.sin(a)], None
    t0 = 80.0 / (speed * 1e3)                     # starts 80 mm up
    dwell = 0.005
    t = np.arange(0, t0 + dwell + min(0.12, 160 / (speed * 1e3)), DT)
    z = np.where(t < t0, 80 * (1 - t / t0), np.where(t < t0 + dwell, 0, np.minimum((t - t0 - dwell) * speed * 500, 80)))
    return t, z, np.repeat(xy[None], len(t), 0), t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.1, help="mT rms per scan")
    ap.add_argument("--hit", type=float, default=1.0, help="hitMt")
    ap.add_argument("--direct", action="store_true", help="the no-mux build: 3 sensors")
    a = ap.parse_args()
    use = [0, 5, 1] if a.direct else list(range(8))
    rng = np.random.default_rng(3)
    tmp = tempfile.mkdtemp()
    src, exe = os.path.join(tmp, "h.cpp"), os.path.join(tmp, "h")
    open(src, "w").write(HARNESS)
    fw = os.path.join(rig.HERE, "..", "..", "firmware", "p2_stick1")
    subprocess.run(["c++", "-O2", "-std=c++17", "-I", fw, src, "-o", exe], check=True)
    P = np.c_[rig.XY[use], np.full(len(use), -DEPTH)]

    c0, ax0 = np.array([4.0, 3.0, TIP_H]), np.array([np.cos(0.65), 0, -np.sin(0.65)])
    f3 = field3d(MAG, c0, ax0, P)[:, 2] * 1e3
    print(f"point-pole field against the full model at contact: {pole_field(c0[None], ax0, P)[0][0]:.1f} / {f3[0]:.1f} mT")

    def run(kind, pad, speed, pole):
        zone = rig.OFFSET[pad] + 0.75 * (rig.OUTLINE[pad] - rig.OFFSET[pad])
        (x0, y0), (x1, y1) = zone.min(0), zone.max(0)
        while True:
            xy = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            if Path(zone).contains_point(xy):
                break
        t, z, q, t0 = stroke(rng, xy, speed, kind)
        az, al = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(25, 50))
        ax = pole * np.array([np.cos(al) * np.cos(az), np.cos(al) * np.sin(az), -np.sin(al)])
        B = pole_field(np.c_[q, z + TIP_H], ax, P)
        al_ = 1 - np.exp(-2 * np.pi * FC * DT)
        f = np.zeros_like(B); f[0] = B[0]
        for i in range(1, len(B)): f[i] = f[i - 1] + al_ * (B[i] - f[i - 1])
        # field3d: +z = up, out of a north pole below. The sensor's output rises for a south pole
        # above its marked face, and the field under a south pole points up: so dB = +Bz
        f = np.clip(f + rng.normal(0, a.noise, f.shape), -26, 26)
        n0 = 100
        f = np.r_[rng.normal(0, a.noise, (n0, len(P))), f]
        ts = (np.arange(len(f)) * DT * 1e6).astype(int)
        out = subprocess.run([exe, str(a.hit), str(a.noise / 3 ** 0.5), str(len(P))], input="\n".join(f"{u} " + " ".join(f"{x:.3f}" for x in r) for u, r in zip(ts, f)),
                             capture_output=True, text=True, check=True).stdout.split("\n")
        hits = [tuple(float(x) for x in l.split()) for l in out if l]
        return hits, None if t0 is None else (t0 + n0 * DT) * 1e6

    for pad in ("O3", "C3"):
        n = seen = one = right = hand = strong = 0
        lat, vs = [], []
        for _ in range(a.n):
            v = np.exp(rng.uniform(np.log(0.7), np.log(4)))
            pole = rng.choice([1, -1])            # +1 = N out = right stick
            hits, t0 = run("hit", pad, v, pole)
            n += 1
            if not hits: continue
            seen += 1; one += len(hits) == 1
            u, s, mT, sp = hits[0]
            right += rig.PAD[use[int(s)]] == pad
            if abs(mT) > 10: strong += 1; hand += (mT < 0) == (pole > 0)
            lat.append((u - t0) / 1e3); vs.append((v, sp))
        vs = np.log(np.array(vs))
        print(f"{pad}: detected {seen}/{n}, exactly once {one}, right pad {right}/{seen}, hand right {hand}/{strong} (|dB| > 10 mT), "
              f"\n    time vs contact median {np.median(lat):+.1f} ms (5-95 %: {np.percentile(lat, 5):+.1f}..{np.percentile(lat, 95):+.1f}), "
              f"speed correlation {np.corrcoef(vs.T)[0, 1]:.2f}")
    for kind, sp in (("place", 0.1), ("pass", 1.5)):
        m = 60
        fa = sum(bool(run("hit" if kind == "place" else "pass", rng.choice(["O3", "C3"]), sp, 1)[0]) for _ in range(m))
        print(f"false hits, {'slow placing 0.1 m/s' if kind == 'place' else 'sweeping over at 25-50 mm, 1.5 m/s'}: {fa}/{m}")


if __name__ == "__main__":
    main()
