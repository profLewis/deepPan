#!/usr/bin/env python3
"""Step H1, the Hall bench test (HALL.md): one or more DRV5055 sensors wired straight to a Pico 2
running ../firmware/p2_hall in its direct mode ('d'), each through its RC filter (1 kOhm, 100 nF)
to GP26, GP27 or GP28.

Three parts, each saved to ../results/H1_bench/<date>/:
  1. NOISE   10 s with no magnet near: rms noise per channel (the model assumes 0.05-0.2 mT;
             above 0.2 mT outer-pad detection falls to about 70%).
  2. REACH   the tip magnet held still, end face down, over the sensor at set distances from the
             sensor's face (a printed skin sample on top counts: measure from the sensor). Press
             Enter at each; 2 s are averaged. Compared with hall_field.py's model.
  3. STRIKES 30 s of free hits on the skin sample: peak |B| and pulse width per hit.

    python h1_bench.py                    # auto-detect the Pico, channel GP26, 5 x 10 N52 magnet
    python h1_bench.py --chan 1 --magnet "6x3 N52" --port /dev/cu.usbmodem1101
    python h1_bench.py --plot-only ../results/H1_bench/20261218_1015
"""
import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "H1_bench")
PICO_VID = 0x2E8A
DISTANCES = [3, 5, 7.5, 10, 12.5, 15, 20, 25, 30]      # mm, sensor face to magnet end face


def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == PICO_VID:
            return p.device
    sys.exit(f"No Pico found (ports: {', '.join(p.device for p in ports) or 'none'}). Use --port.")


class Pico:
    def __init__(self, port):
        import serial
        self.s = serial.Serial(port, 115200, timeout=0.2)
        time.sleep(0.5)
        self.s.reset_input_buffer()
        self.s.write(b"d\n")                       # direct mode: D,<t_us>,<mT 26>,<mT 27>,<mT 28>
        t0 = time.time()
        while time.time() - t0 < 5:
            if self.s.readline().startswith(b"D,"):
                return
        sys.exit("No D lines: is p2_hall flashed, and the board in direct mode?")

    def read(self, seconds):
        self.s.reset_input_buffer()
        rows, t0 = [], time.time()
        while time.time() - t0 < seconds:
            line = self.s.readline().decode(errors="ignore").strip()
            if line.startswith("D,"):
                try:
                    rows.append([float(x) for x in line.split(",")[1:5]])
                except ValueError:
                    pass
        a = np.array(rows)
        if len(a):
            a[:, 0] = (a[:, 0] - a[0, 0]) / 1e6       # seconds
        return a

    def close(self):
        self.s.write(b"m\n")
        self.s.close()


def model_mT(magnet, d):
    sys.path.insert(0, HERE)
    from hall_field import field, MAGNETS
    L = MAGNETS[magnet][1]
    X = np.zeros((1, 1))
    return np.array([abs(field(magnet, 90.0, di + L / 2, X, X)[0, 0]) * 1e3 for di in d])


def strikes(t, b, thresh):
    """Peaks of |b| above thresh, with the width above half the peak."""
    a = np.abs(b)
    above = a > thresh
    out, i = [], 0
    while i < len(a):
        if above[i]:
            j = i
            while j < len(a) and above[j]:
                j += 1
            k = i + int(np.argmax(a[i:j]))
            half = a[k] / 2
            lo, hi = k, k
            while lo > 0 and a[lo] > half:
                lo -= 1
            while hi < len(a) - 1 and a[hi] > half:
                hi += 1
            out.append((t[k], b[k], (t[hi] - t[lo]) * 1e3))
            i = j + 20
        else:
            i += 1
    return np.array(out).reshape(-1, 3)


def plot(folder, chan, magnet):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noise = np.loadtxt(os.path.join(folder, "noise.csv"), delimiter=",", skiprows=1)
    reach = np.loadtxt(os.path.join(folder, "reach.csv"), delimiter=",", skiprows=1, ndmin=2)
    hits = np.loadtxt(os.path.join(folder, "strikes.csv"), delimiter=",", skiprows=1, ndmin=2)
    raw = np.loadtxt(os.path.join(folder, "strikes_raw.csv"), delimiter=",", skiprows=1)
    rms = noise[:, 1 + chan].std()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].plot(noise[:, 0], noise[:, 1 + chan], lw=0.5)
    ax[0].set(title=f"1. Noise, GP{26 + chan}: {rms * 1000:.0f} uT rms", xlabel="s", ylabel="B (mT)")
    if len(reach):
        d = np.linspace(2, 32, 100)
        ax[1].semilogy(d, model_mT(magnet, d), "k--", label=f"model, {magnet}")
        ax[1].semilogy(reach[:, 0], np.abs(reach[:, 1]), "o", label="measured")
        ax[1].axhline(1.0, color="r", lw=0.8, label="1 mT: model's detection threshold")
        ax[1].axhline(5 * rms, color="g", lw=0.8, label="5 x noise")
        ax[1].axhline(21.0, color="m", lw=0.8, label="DRV5055A1 saturates (21 mT at 3.3 V)")
        ax[1].legend(fontsize=8)
    ax[1].set(title="2. Reach: |B| over the sensor", xlabel="sensor face to magnet face (mm)", ylabel="|B| (mT)")
    ax[2].plot(raw[:, 0], raw[:, 1], lw=0.5)
    if len(hits):
        ax[2].plot(hits[:, 0], hits[:, 1], "r.")
    ax[2].set(title=f"3. Strikes: {len(hits)} found, median width "
              f"{np.median(hits[:, 2]) if len(hits) else 0:.1f} ms", xlabel="s", ylabel="B (mT)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "h1_bench.png"), dpi=110)
    print(f"noise {rms * 1000:.0f} uT rms; plot {os.path.join(folder, 'h1_bench.png')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--chan", type=int, default=0, help="0, 1, 2 = GP26, GP27, GP28")
    ap.add_argument("--magnet", default="5x10 N52")
    ap.add_argument("--plot-only")
    a = ap.parse_args()
    if a.plot_only:
        return plot(a.plot_only, a.chan, a.magnet)
    folder = os.path.join(OUT, datetime.now().strftime("%Y%m%d_%H%M"))
    os.makedirs(folder, exist_ok=True)
    p = Pico(a.port or find_port())
    hdr = "t_s,mT_GP26,mT_GP27,mT_GP28"
    input("1. NOISE: keep magnets and steel away from the sensor, then press Enter (10 s) ")
    n = p.read(10)
    np.savetxt(os.path.join(folder, "noise.csv"), n, delimiter=",", header=hdr, comments="", fmt="%.4f")
    print(f"   {len(n)} samples, rms {n[:, 1 + a.chan].std() * 1000:.0f} uT on GP{26 + a.chan}")
    rows = []
    print("2. REACH: hold the magnet still, end face down, straight over the sensor.")
    for d in DISTANCES:
        if input(f"   {d} mm from the sensor's face: Enter to record, s to skip the rest ").strip() == "s":
            break
        r = p.read(2)
        rows.append((d, r[:, 1 + a.chan].mean(), r[:, 1 + a.chan].std()))
        print(f"   {rows[-1][1]:+.2f} mT (model {model_mT(a.magnet, [d])[0]:.2f})")
    np.savetxt(os.path.join(folder, "reach.csv"), np.array(rows).reshape(-1, 3), delimiter=",",
               header="d_mm,mT_mean,mT_std", comments="", fmt="%.4f")
    input("3. STRIKES: press Enter, then hit the skin sample over the sensor for 30 s, varied ")
    s = p.read(30)
    p.close()
    np.savetxt(os.path.join(folder, "strikes_raw.csv"), s[:, [0, 1 + a.chan]], delimiter=",",
               header="t_s,mT", comments="", fmt="%.4f")
    h = strikes(s[:, 0], s[:, 1 + a.chan], max(1.0, 5 * n[:, 1 + a.chan].std()))
    np.savetxt(os.path.join(folder, "strikes.csv"), h, delimiter=",", header="t_s,peak_mT,width_ms", comments="", fmt="%.4f")
    print(f"   {len(h)} strikes, peak |B| median {np.median(np.abs(h[:, 1])) if len(h) else 0:.1f} mT")
    plot(folder, a.chan, a.magnet)


if __name__ == "__main__":
    main()
