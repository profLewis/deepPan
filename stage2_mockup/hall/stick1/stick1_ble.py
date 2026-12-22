#!/usr/bin/env python3
"""Join the stick to the rig: the stick (tenor_stick_midi, over Bluetooth) says WHEN and HOW HARD,
the Pico (p2_stick1, over USB) says WHICH PAD. The Pico 2 has no radio, so this Mac passes each
hit on ("k<velocity>") and plays the note of the pad whose sensor saw the strongest field: O3 = A4,
C3 = A5, O4 = D4, in the pan's own calibrated voice (sound/generate_sounds.py).

    python stick1_ble.py                 # TenorStick-L, until Ctrl-C
    python stick1_ble.py --record        # also save every reading to ../../results/stick1/
    python stick1_ble.py --chords        # a chord per sensor: 1 = C, 2 = F, 3 = G
    python stick1_ble.py --box           # sound from the Pico H box (p2_audio, on USB too), not the Mac
    python stick1_ble.py --mute          # print only
    python stick1_ble.py --name TenorStick-R --port /dev/cu.usbmodem2101
Close the Arduino Serial Monitor first. If the stick isn't found, shake it to wake it.
"""
import argparse
import asyncio
import os
import sys
import time

import numpy as np
from bleak import BleakClient, BleakScanner

from stick1_log import Rig

MIDI_SVC = "03B80E5A-EDE8-4B33-A751-6CE34EC4C700"
MIDI_CHR = "7772e5db-3868-4112-a1a9-f2669d106bf3"
HIT_CHR = "19b10011-e8f2-537e-4f6c-d104768a1214"          # HitDetail: open, so the stick needn't be paired


MIN_MT = 0.7         # the strongest sensor must change by this much, or no note (idle peaks: ~0.45)
PADS = {"O3": [("A", 4, 69)], "C3": [("A", 5, 81)], "O4": [("D", 4, 62)]}
CHORDS = {"O3": [("C", 4, 60), ("G", 4, 67), ("C", 5, 72), ("E", 5, 76)],      # sensor 1: C
          "C3": [("F", 4, 65), ("A", 4, 69), ("C", 5, 72), ("F", 5, 77)],      # sensor 2: F
          "O4": [("D", 4, 62), ("G", 4, 67), ("B", 4, 71), ("G", 5, 79)]}      # sensor 3: G


class Voice:
    """The pads' notes, made once, mixed in the audio callback so ringing notes overlap."""

    def __init__(self, chords=False):
        self.damp = chords                               # a new chord fades the last one out
        import sounddevice as sd
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sound"))
        import generate_sounds as g
        self.rate = int(sd.query_devices(kind="output")["default_samplerate"])
        cal = g.load_calibration()
        self.notes = {}
        for pad, tones in (CHORDS if chords else PADS).items():
            x = 0
            for name, octave, midi in tones:
                q = dict(g.get_calibrated_params(cal, midi, g.DEFAULT_PARAMS))
                q["attack"] = min(q["attack"], 3)        # a slow attack would add to the delay
                y = g.generate_steel_pan_note(g.get_frequency(name, octave), q, self.rate)
                x = x + y / np.abs(y).max()
            n = int(0.05 * self.rate)
            x[-n:] *= np.linspace(1, 0, n)
            self.notes[pad] = (x / np.abs(x).max()).astype(np.float32)
        self.fade = np.linspace(1, 0, int(0.06 * self.rate), dtype=np.float32)
        self.on = []                                     # [samples, position, gain]
        self.out = sd.OutputStream(samplerate=self.rate, channels=1, dtype="float32", latency="low", callback=self.fill)
        self.out.start()

    def play(self, pad, vel):
        if self.damp:
            for v in self.on:                            # 60 ms fade from where each one has got to
                x = v[0][v[1]:v[1] + len(self.fade)]
                v[0], v[1] = x * self.fade[:len(x)], 0
        self.on = self.on[-15:] + [[self.notes[pad], 0, 0.15 + 0.6 * vel / 127]]

    def fill(self, buf, n, _time, _status):
        mix = np.zeros(n, np.float32)
        for v in self.on:
            part = v[0][v[1]:v[1] + n]
            mix[:len(part)] += part * v[2]
            v[1] += n
        self.on = [v for v in self.on if v[1] < len(v[0])]
        buf[:, 0] = np.tanh(mix)


class Box:
    """The sound box (../../firmware/p2_audio) on USB: it makes the sound, and chooses chords or notes."""

    def __init__(self):
        import serial
        from serial.tools import list_ports
        port = next((p.device for p in list_ports.comports() if p.vid == 0x2E8A and p.pid == 0x000A), None)
        if not port:
            sys.exit("No Pico H found: plug in the sound box")
        self.s = serial.Serial(port, 115200, timeout=0)

    def play(self, pad, vel):
        self.s.read(4096)                                # its replies aren't needed
        self.s.write(b"P,%d,%d\n" % (list(PADS).index(pad) + 1, vel))


def note_ons(d):
    """Velocities of the note-ons in one BLE MIDI packet."""
    out, i = [], 1
    while i < len(d):
        if d[i] & 0x80 and i + 1 < len(d) and d[i + 1] & 0x80:
            i += 1                                      # timestamp byte
        if d[i] & 0xF0 in (0x80, 0x90) and i + 2 < len(d):
            if d[i] & 0xF0 == 0x90 and d[i + 2]:
                out.append(d[i + 2])
            i += 3
        else:
            i += 1
    return out


async def find(name):
    try:                                                # macOS: it may already be connected to this Mac
        from bleak.backends.corebluetooth.CentralManagerDelegate import CentralManagerDelegate
        from bleak.backends.device import BLEDevice
        from CoreBluetooth import CBUUID
        m = CentralManagerDelegate()
        await m.wait_until_ready()
        for p in m.central_manager.retrieveConnectedPeripheralsWithServices_([CBUUID.UUIDWithString_(MIDI_SVC)]):
            if p.name() == name:
                return BLEDevice(p.identifier().UUIDString(), p.name(), (p, m))
    except ImportError:
        pass
    return await BleakScanner.find_device_by_name(name, timeout=20)


async def run(rig, name, seconds=None, voice=None, rec=None):
    n = {"hits": 0, "O3": 0, "C3": 0, "O4": 0, "?": 0}

    def on_midi(_, d):
        if rec:                                         # stick clock, ms (13 bits), from the packet
            ts = (d[0] & 0x3F) << 7 | d[1] & 0x7F
            rec.write(f"{time.time():.4f},M,{ts},{bytes(d).hex()}\n")
        for v in note_ons(d):
            rig.s.write(b"k%d\n" % v)

    def on_detail(_, d):                                # t_us (4 bytes), note, velocity (0 = not played), ...
        if rec:
            rec.write(f"{time.time():.4f},D,{int.from_bytes(d[:4], 'little')},{bytes(d).hex()}\n")
        if len(d) > 5 and d[5]:
            rig.s.write(b"k%d\n" % d[5])

    print(f"looking for {name} ...")
    dev = await find(name)
    if dev is None:
        raise SystemExit(f"{name} not found: shake it to wake it, and check its battery or USB")
    async with BleakClient(dev) as c:
        if c.services.get_characteristic(HIT_CHR):
            await c.start_notify(HIT_CHR, on_detail)
        else:                                           # older stick firmware: needs pairing
            await c.start_notify(MIDI_CHR, on_midi)
        print(f"{name} connected. Hit the pads; Ctrl-C to stop.")
        t0 = time.time()
        try:
            while c.is_connected and (seconds is None or time.time() - t0 < seconds):
                for l in rig.lines():
                    if rec:
                        rec.write(f"{time.time():.4f},{l}\n")
                    f = l.split(",")
                    if f[0] == "F" and len(f) == 8:
                        pad = f[6].split(".")[0] if abs(float(f[7])) >= MIN_MT else "?"   # the strongest sensor's pad
                        if voice and pad in PADS:
                            voice.play(pad, int(f[4]))
                        n["hits"] += 1; n[pad] += 1
                        print(f"  {n['hits']:3d}  pad {pad:2s}  velocity {int(f[4]):3d}  hand {f[5]}   ({f[6]} {float(f[7]):+.1f} mT)")
                await asyncio.sleep(0.002)
            if not c.is_connected:
                print("the stick disconnected")
        finally:
            print(f"\n{n['hits']} stick hits: O3 {n['O3']}, C3 {n['C3']}, O4 {n['O4']}, no pad seen {n['?']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--name", default="TenorStick-L")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--chords", action="store_true")
    ap.add_argument("--box", action="store_true")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--seconds", type=float)
    a = ap.parse_args()
    voice = None if a.mute else Box() if a.box else Voice(a.chords)
    rig = Rig(a.port)
    rec = None
    if a.record:
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "stick1")
        os.makedirs(folder, exist_ok=True)
        rec = open(os.path.join(folder, time.strftime("play_%Y%m%d_%H%M%S.csv")), "w")
        print("recording to", os.path.relpath(rec.name))
    rig.stream(a.record)
    rig.s.timeout = 0
    try:
        asyncio.run(run(rig, a.name, a.seconds, voice, rec))
    except KeyboardInterrupt:
        pass
