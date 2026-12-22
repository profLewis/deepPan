#!/usr/bin/env python3
"""Drive the one-stick rig (../../firmware/p2_stick1) from the computer.

    python stick1_log.py check     # self-test of every mux channel, then the noise. Do this first
    python stick1_log.py live      # map of the sensors with each hit marked
    python stick1_log.py test      # counted hits on O3, on C3, then waving without touching;
                                   # saves everything to ../../results/stick1/<date>/
Options: --port /dev/cu.usbmodem...   --n 20 (hits per pad)   --hit 1.0 (mT, as the 'h' command)
"""
import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

import rig

XY = {s[0]: s[2] for s in rig.SENSORS}
XY["O4.H0"] = np.array([0.0, -110.0])        # the third no-mux sensor: pad O4, next to O3


class Rig:
    def __init__(self, port):
        import serial
        if not port:
            from serial.tools import list_ports
            pico = [p for p in list_ports.comports() if p.vid == 0x2E8A]
            pico.sort(key=lambda p: p.pid != 0x000F)      # the Pico 2 first: a Pico H may be the sound box
            port = pico[0].device if pico else None
            if not port:
                sys.exit("No Pico found: plug it in, or give --port")
        self.s = serial.Serial(port, 115200, timeout=0.05)
        self.buf = b""
        self.streaming = False
        self.read(3.5)                                    # let a fresh boot finish its baselines
        ans = self.ask("?", 1)
        st = [l for l in ans if l.startswith("# p2_stick1")]
        if not st:
            sys.exit("No answer: is p2_stick1 flashed?")
        self.streaming = "stream on" in st[-1]
        self.names = [l for l in ans if l.startswith("N,")][-1].split(",")[1:]
        print("sensors:", " ".join(self.names))

    def lines(self):
        self.buf += self.s.read(self.s.in_waiting or 1)
        *full, self.buf = self.buf.split(b"\n")
        return [l.decode(errors="ignore").strip() for l in full]

    def read(self, seconds):
        out, t0 = [], time.time()
        while time.time() - t0 < seconds:
            out += self.lines()
        return out

    def ask(self, cmd, seconds):
        self.s.write(cmd.encode() + b"\n")
        return self.read(seconds)

    def stream(self, on):
        if on != self.streaming:
            self.ask("s", 0.2)
            self.streaming = on


def check(r, a):
    r.stream(False)
    t = [l.split(",", 3) for l in r.ask("c", 1) if l.startswith("T,")]
    for _, ch, v, say in t:
        print(f"  {ch if ch.startswith('GP') else 'C' + ch:>4s}  {v} V  {say}")
    want = 16 if len(r.names) == 8 else len(r.names)          # the mux build tests all 16 channels
    bad = [x for x in t if not x[3].endswith("ok")]
    print("Noise (keep the magnet away):")
    for l in r.ask("b", 2):
        if l.startswith("# noise"):
            print("  " + l[2:])
    print("ALL CHANNELS OK" if len(t) == want and not bad else f"{len(bad)} channel(s) not ok" if len(t) == want else "self-test incomplete")


def parse(l):
    f = l.split(",")
    try:
        if f[0] == "S" and len(f) > 2:
            return "S", [int(f[1]) / 1e6] + [int(x) / 100 for x in f[2:]]
        if f[0] == "H" and len(f) == 6:
            return "H", [int(f[1]) / 1e6, f[2], int(f[4]), f[5]]
        if f[0] == "I" and len(f) == 5:
            return "I", [int(f[1]) / 1e6, f[2], float(f[3]), float(f[4])]
    except ValueError:
        pass
    return None, None


def live(r, a):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    for p, o in rig.OUTLINE.items():
        ax.fill(*o.T, fc="#f4efe6", ec="k", lw=0.8)
        ax.text(*(rig.OFFSET[p] + [0, 40 if p == "O3" else 30]), p, ha="center", weight="bold")
    xy = np.array([XY[n] for n in r.names])
    sc = ax.scatter(*xy.T, c=np.zeros(len(xy)), cmap="RdBu_r", vmin=-15, vmax=15, s=350, ec="k", zorder=3)
    txt = [ax.text(x, y - 8, "", ha="center", fontsize=8) for x, y in xy]
    ring, = ax.plot([], [], "o", ms=34, mfc="none", mec="#0a0", mew=4, zorder=4)
    ax.set_aspect("equal"); ax.axis("off"); fig.colorbar(sc, label="mT (blue = N pole near, red = S)", shrink=0.7)
    r.stream(True)
    until = 0
    while plt.fignum_exists(fig.number):
        for l in r.lines():
            k, v = parse(l)
            if k == "S":
                sc.set_array(np.array(v[1:]))
                for t, b in zip(txt, v[1:]):
                    t.set_text(f"{b:+.1f}")
            elif k == "H":
                ax.set_title(f"{v[1]}  velocity {v[2]}  hand {v[3]}", fontsize=14)
            elif k == "I":
                ring.set_data(*XY[v[1]][:, None]); until = time.time() + 0.3
        if time.time() > until:
            ring.set_data([], [])
        plt.pause(0.02)
    r.stream(False)


def test(r, a):
    folder = os.path.join(rig.HERE, "..", "..", "results", "stick1", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(folder)
    r.ask(f"h{a.hit}", 0.2)
    input("Magnet well away, then Enter (new baselines) "); r.stream(False)
    status = [l for l in r.ask("b", 2) if l.startswith("#")]
    r.stream(True)
    summary, raw, hits = status + [""], [], []
    for block, cue in (("O3", f"hit O3 {a.n} times, spread over the pad, soft to loud"),
                       ("C3", f"hit C3 {a.n} times, spread over the pad, soft to loud"),
                       ("wave", "wave and stop the stick 25-50 mm above both pads, about 20 s, WITHOUT touching")):
        input(f"\nReady to {cue}? Enter to start "); r.lines()
        print("  recording; press Ctrl-C when finished")
        got = []
        try:
            while True:
                for l in r.lines():
                    k, v = parse(l)
                    if k == "S":
                        raw.append([block] + v)
                    elif k == "H":
                        got.append(v + ["", 0, 0]); print(f"  {len(got):3d}  {v[1]}  vel {v[2]:3d}  hand {v[3]}")
                    elif k == "I" and got:
                        got[-1][4:] = v[1:]
        except KeyboardInterrupt:
            print()
        hits += [[block] + g for g in got]
        if block == "wave":
            summary.append(f"wave: {len(got)} false hits")
        else:
            true = input(f"  How many times did you really hit it? [{a.n}] ").strip()
            true = int(true) if true.isdigit() else a.n
            right = sum(g[1] == block for g in got)
            hands = "".join(g[3] for g in got)
            summary.append(f"{block}: {true} real hits, {len(got)} found, {right} on the right pad; "
                           f"hands R {hands.count('R')} L {hands.count('L')} ? {hands.count('?')}")
        print("  " + summary[-1])
    r.stream(False)
    with open(os.path.join(folder, "raw.csv"), "w") as f:
        f.write("block,t_s," + ",".join(r.names) + "\n")
        f.writelines(f"{x[0]},{x[1]:.6f}," + ",".join(f"{b:.2f}" for b in x[2:]) + "\n" for x in raw)
    with open(os.path.join(folder, "hits.csv"), "w") as f:
        f.write("block,t_s,pad,vel,hand,sensor,mT,speed_m_s\n")
        f.writelines(",".join(map(str, h)) + "\n" for h in hits)
    open(os.path.join(folder, "summary.txt"), "w").write("\n".join(summary) + "\n")
    print("\n" + "\n".join(summary) + f"\nsaved in {os.path.relpath(folder)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("check", "live", "test"))
    ap.add_argument("--port")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--hit", type=float, default=1.0)
    a = ap.parse_args()
    {"check": check, "live": live, "test": test}[a.mode](Rig(a.port), a)
