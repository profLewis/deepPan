#!/usr/bin/env python3
"""Stick (Bluetooth) -> this computer -> sound box (p2_audio, USB). No sensors and no XIAO hub: every hit
goes out as "no pad seen"; the box is put in pattern mode (C F G G, one chord per hit).

    python stick1_box.py [--seconds 600] [--name TenorStick-L]
The hub XIAO must be off: the stick talks to one listener at a time.
"""
import argparse
import asyncio
import time

from bleak import BleakClient

from stick1_ble import HIT_CHR, Box, find


async def main(a):
    box, t0, n = Box(), time.time(), 0
    box.s.write(b"?\n")
    await asyncio.sleep(0.3)
    r = box.s.read(500).decode(errors="replace")
    if "| pattern" not in r:                            # K1 on the board changes the mode
        box.s.write(b"p\n")
        await asyncio.sleep(0.4)
        r = box.s.read(500).decode(errors="replace")
    print(r.strip(), flush=True)

    def on_hit(_, d):
        nonlocal n
        if len(d) > 5 and d[5]:
            n += 1
            box.s.read(4096)
            box.s.write(b"P,0,%d\n" % d[5])
            print(f"hit {n}  velocity {d[5]}", flush=True)

    while time.time() - t0 < a.seconds:
        dev = await find(a.name)
        if dev is None:
            print("looking for the stick: is the XIAO off? Shake the stick", flush=True)
            continue
        try:
            async with BleakClient(dev) as c:
                await c.start_notify(HIT_CHR, on_hit)
                print("stick connected: play", flush=True)
                while c.is_connected and time.time() - t0 < a.seconds:
                    await asyncio.sleep(0.2)
        except Exception as e:                          # the stick went out of range or to sleep: look again
            print("lost the stick:", e, flush=True)
    print(n, "hits")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seconds", type=float, default=600)
ap.add_argument("--name", default="TenorStick-L")
asyncio.run(main(ap.parse_args()))
