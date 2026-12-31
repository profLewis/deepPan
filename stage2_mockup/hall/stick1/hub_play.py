#!/usr/bin/env python3
"""Play the hub XIAO (xiao_hub, on USB) through this computer: it hears the stick and picks the sensor, this makes
the sound. One note per sensor, in the pan's voice: 1 = C4, 2 = G4, 3 = C5.

    python hub_play.py                   # until Ctrl-C
    python hub_play.py --chords          # 1 = C, 2 = F, 3 = G, as the sound box plays them
Nothing else may have the XIAO's port open. The sound box's VCC wire must be off the XIAO while it is on USB.
"""
import argparse
import re
import time

import serial
from serial.tools import list_ports

import stick1_ble

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--chords", action="store_true")
ap.add_argument("--seconds", type=float, default=1e9)
ap.add_argument("--port")
a = ap.parse_args()

stick1_ble.PADS = {1: [("C", 4, 60)], 2: [("G", 4, 67)], 3: [("C", 5, 72)]}
stick1_ble.CHORDS = dict(zip((1, 2, 3), stick1_ble.CHORDS.values()))
voice = stick1_ble.Voice(a.chords)
for pad in (1, 2, 3):                                    # what each sensor will sound like
    voice.play(pad, 70)
    time.sleep(0.5)

HUB = "CAE0EE5AA7B6D6B3"                                 # the hub XIAO's serial number: the stick is the same kind of board
HIT = re.compile(r"hit velocity (\d+)  strongest sensor (\d) \(([-+\d.]+) mT\)(.*)")
t0, n = time.time(), {0: 0, 1: 0, 2: 0, 3: 0}
try:
    while time.time() - t0 < a.seconds:
        port = a.port or next((p.device for p in list_ports.comports() if p.pid == 0x8045 and p.serial_number == HUB), None)
        try:
            if not port:
                raise OSError("the hub XIAO is not on USB")
            with serial.Serial(port, 115200, timeout=0.02) as s:
                s.write(b"c")                            # which sensors are there, and is the stick connected?
                print("ready", flush=True)
                buf = b""
                while time.time() - t0 < a.seconds:
                    buf += s.read(max(1, s.in_waiting))
                    *lines, buf = buf.split(b"\n")
                    for l in lines:
                        l = l.decode(errors="replace").strip()
                        m = HIT.match(l)
                        if m:
                            pad = 0 if "silent" in m[4] else int(m[2])
                            n[pad] += 1
                            if pad:
                                voice.play(pad, int(m[1]))
                        print(l, flush=True)
        except OSError as e:                             # unplugged or restarting: look again
            print(e, flush=True)
            time.sleep(1)
except KeyboardInterrupt:
    pass
print(f"sensor 1: {n[1]}, sensor 2: {n[2]}, sensor 3: {n[3]}, none: {n[0]}")
