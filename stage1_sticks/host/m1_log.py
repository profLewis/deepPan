#!/usr/bin/env python3
"""M1 logger: record the XIAO's raw IMU stream over USB, check it, plot it.

Usage:
    pip install pyserial numpy matplotlib
    python m1_log.py                  # 60 s, auto-detect port, save CSV, plot
    python m1_log.py -s 10 --port /dev/cu.usbmodem1101
    python m1_log.py --plot-only m1_20261203_1230.csv

During the run, tap the board on the desk a few times so the plot has
something to show. The M1 pass mark is: no dropped samples over 60 s.
"""
import argparse
import struct
import sys
import time
from datetime import datetime

import numpy as np

SYNC = b"\xA5\x5A"
PKT_LEN = 21
BODY = struct.Struct("<HI6h")  # seq, t_us, gx gy gz ax ay az
GYRO_DPS_PER_LSB = 0.070       # +/-2000 dps
ACC_G_PER_LSB = 0.000488       # +/-16 g
NOMINAL_HZ = 833.0
GYRO_SAT = 32767 * GYRO_DPS_PER_LSB * 0.99
ACC_SAT = 32767 * ACC_G_PER_LSB * 0.99
SEEED_VID = 0x2886


class Parser:
    """Turns a byte stream into rows; resyncs on bad checksums."""

    def __init__(self):
        self.buf = bytearray()
        self.bad_chk = 0

    def feed(self, data):
        self.buf += data
        rows = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                del self.buf[:-1]  # keep a possible half sync byte
                return rows
            if len(self.buf) - i < PKT_LEN:
                del self.buf[:i]
                return rows
            pkt = self.buf[i:i + PKT_LEN]
            chk = 0
            for b in pkt[2:20]:
                chk ^= b
            if chk != pkt[20]:
                self.bad_chk += 1
                del self.buf[:i + 1]  # skip this sync, look for the next
                continue
            rows.append(BODY.unpack_from(pkt, 2))
            del self.buf[:i + PKT_LEN]


def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == SEEED_VID:
            return p.device
    names = ", ".join(p.device for p in ports) or "none"
    sys.exit(f"No Seeed board found (ports: {names}). Use --port.")


def record(port, seconds):
    import serial
    parser = Parser()
    rows = []
    with serial.Serial(port, 115200, timeout=0.05) as ser:
        ser.reset_input_buffer()
        t_end = time.time() + seconds
        print(f"Recording {seconds:.0f} s from {port} - tap the board a few times...")
        while time.time() < t_end:
            rows += parser.feed(ser.read(4096))
    return np.array(rows, dtype=np.int64), parser.bad_chk


def to_physical(raw):
    seq = raw[:, 0]
    t_us = np.unwrap(raw[:, 1].astype(float), period=2.0**32)  # micros() wraps
    t = (t_us - t_us[0]) / 1e6
    gyro = raw[:, 2:5] * GYRO_DPS_PER_LSB
    acc = raw[:, 5:8] * ACC_G_PER_LSB
    return seq, t, gyro, acc


def report(seq, t, gyro, acc, bad_chk):
    n = len(seq)
    dur = t[-1] - t[0]
    rate = (n - 1) / dur if dur > 0 else float("nan")
    dseq = np.diff(seq) % 65536
    lost_usb = int(np.sum(dseq - 1))           # packets lost between board and PC
    dt = np.diff(t)
    period = 1.0 / rate
    contiguous = dseq == 1                     # ignore gaps already explained by USB loss
    missed_imu = int(np.clip(np.round(dt[contiguous] / period) - 1, 0, None).sum())  # samples the board missed
    gsat = int(np.sum(np.abs(gyro) >= GYRO_SAT))
    asat = int(np.sum(np.abs(acc) >= ACC_SAT))
    still = slice(0, min(n, int(rate)))       # first second, assume still
    bias = gyro[still].mean(axis=0)
    g_mag = np.linalg.norm(acc[still], axis=1).mean()

    print(f"\nSamples        {n} over {dur:.1f} s")
    print(f"Rate           {rate:.1f} Hz (nominal {NOMINAL_HZ:.0f}; the IMU clock can be off by a few %)")
    print(f"dt jitter      median {np.median(dt)*1e3:.3f} ms, max {dt.max()*1e3:.2f} ms")
    print(f"Lost on USB    {lost_usb}  (sequence gaps)")
    print(f"Missed by MCU  {missed_imu}  (timestamp gaps)")
    print(f"Bad checksums  {bad_chk}")
    print(f"Saturated      gyro {gsat}, accel {asat} samples")
    print(f"Gyro bias      {bias.round(2)} dps (first second, if still)")
    print(f"|g| at rest    {g_mag:.3f} g (should be close to 1)")
    ok = lost_usb == 0 and missed_imu == 0 and bad_chk == 0
    print(f"\nM1 {'PASS' if ok else 'FAIL'}: no dropped samples" + ("" if ok else " - see counts above"))
    return ok


def save_csv(path, t, gyro, acc):
    data = np.column_stack([t, gyro, acc])
    np.savetxt(path, data, delimiter=",", fmt="%.6f",
               header="t_s,gx_dps,gy_dps,gz_dps,ax_g,ay_g,az_g", comments="")
    print(f"Saved {path}")


def plot(t, gyro, acc, title):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(11, 6))
    for k, lab in enumerate("xyz"):
        a1.plot(t, gyro[:, k], lw=0.7, label=f"g{lab}")
        a2.plot(t, acc[:, k], lw=0.7, label=f"a{lab}")
    a1.set_ylabel("gyro (dps)")
    a2.set_ylabel("accel (g)")
    a2.set_xlabel("time (s)")
    for a in (a1, a2):
        a.legend(loc="upper right", ncol=3)
        a.grid(alpha=0.3)
    a1.set_title(title)
    fig.tight_layout()
    plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-s", "--seconds", type=float, default=60)
    ap.add_argument("--port")
    ap.add_argument("-o", "--out", help="CSV path (default: m1_<timestamp>.csv)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--plot-only", metavar="CSV", help="plot a saved CSV and exit")
    args = ap.parse_args()

    if args.plot_only:
        d = np.loadtxt(args.plot_only, delimiter=",", skiprows=1)
        plot(d[:, 0], d[:, 1:4], d[:, 4:7], args.plot_only)
        return

    port = args.port or find_port()
    raw, bad_chk = record(port, args.seconds)
    if len(raw) < 2:
        sys.exit("No packets received. Is the M1 sketch running (green LED blinking)?")
    seq, t, gyro, acc = to_physical(raw)
    report(seq, t, gyro, acc, bad_chk)
    out = args.out or f"m1_{datetime.now():%Y%m%d_%H%M}.csv"
    save_csv(out, t, gyro, acc)
    if not args.no_plot:
        plot(t, gyro, acc, out)


if __name__ == "__main__":
    main()
