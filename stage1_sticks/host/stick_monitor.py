"""Live monitor for the tenor_stick_midi firmware: connects over BLE, prints every MIDI note and
HitDetail packet. Usage: python stage1_sticks/host/stick_monitor.py [seconds] [name]
If the Mac is already connected to the stick (Audio MIDI Setup), the stick doesn't advertise;
on macOS the monitor then attaches to that existing connection instead."""
import asyncio, math, struct, sys, time
from bleak import BleakClient, BleakScanner

MIDI_CHR = "7772e5db-3868-4112-a1a9-f2669d106bf3"
HIT_CHR = "19b10011-e8f2-537e-4f6c-d104768a1214"
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 60
NAME = sys.argv[2] if len(sys.argv) > 2 else "TenorStick-L"
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
t0 = time.time()
hits = []


def ts():
    return f"{time.time() - t0:7.3f}s"


def on_midi(_, data: bytearray):
    i = 1                                    # skip the header byte
    while i < len(data):
        if data[i] & 0x80 and i + 1 < len(data) and data[i + 1] & 0x80:
            i += 1                           # timestamp byte
        st = data[i]
        if st & 0xF0 in (0x80, 0x90) and i + 2 < len(data):
            note, vel = data[i + 1], data[i + 2]
            on = st & 0xF0 == 0x90 and vel > 0
            nm = f"{NOTES[note % 12]}{note // 12 - 1}"
            print(f"{ts()}  MIDI {'NOTE ON ' if on else 'note off'} {nm:4s} vel {vel:3d}  {'#' * (vel // 4) if on else ''}", flush=True)
            i += 3
        else:
            i += 1


def on_hit(_, data: bytearray):
    t_us, note, vel, net, gyro, swing, qw, qx, qy, qz, gx, gy, gz, missed = struct.unpack("<IBBHHHhhhhhhhB", data[:27])
    w, x, y, z = (v / 10000 for v in (qw, qx, qy, qz))
    pitch = math.degrees(math.asin(max(-1, min(1, 2 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    if vel == 0:
        print(f"{ts()}    REBOUND ignored: peak {net / 1000:5.1f} g, swing {swing} dps", flush=True)
        return
    hits.append((vel, net / 1000, swing))
    print(f"{ts()}    detail: swing {swing:4d} dps  peak {net / 1000:5.1f} g  peak gyro {gyro:4d} dps  "
          f"orientation pitch {pitch:6.1f} roll {roll:6.1f} yaw {yaw:6.1f}  missed {missed}", flush=True)


async def already_connected():
    """macOS: a peripheral the system is already connected to (e.g. by Audio MIDI Setup)."""
    try:
        from bleak.backends.corebluetooth.CentralManagerDelegate import CentralManagerDelegate
        from bleak.backends.device import BLEDevice
        from CoreBluetooth import CBUUID
    except ImportError:
        return None
    mgr = CentralManagerDelegate()
    await mgr.wait_until_ready()
    uuid = CBUUID.UUIDWithString_("03B80E5A-EDE8-4B33-A751-6CE34EC4C700")   # BLE MIDI service
    for p in mgr.central_manager.retrieveConnectedPeripheralsWithServices_([uuid]):
        if p.name() == NAME:
            return BLEDevice(p.identifier().UUIDString(), p.name(), (p, mgr))
    return None


async def main():
    dev = await already_connected()
    if dev is not None:
        print(f"{NAME} is already connected to this Mac: attaching to that connection", flush=True)
    else:
        print(f"looking for {NAME} (shake it to wake it) ...", flush=True)
        dev = await BleakScanner.find_device_by_name(NAME, timeout=30)
    if dev is None:
        print("not found"); return
    async with BleakClient(dev) as c:
        print(f"{ts()}  connected to {NAME}; hit it ({DUR:.0f} s)", flush=True)
        await c.start_notify(MIDI_CHR, on_midi)
        await c.start_notify(HIT_CHR, on_hit)
        await asyncio.sleep(DUR)
    if hits:
        v = [h[0] for h in hits]
        print(f"\n{len(hits)} hits, velocity {min(v)}-{max(v)}, peak g "
              f"{min(h[1] for h in hits):.1f}-{max(h[1] for h in hits):.1f}, swing "
              f"{min(h[2] for h in hits)}-{max(h[2] for h in hits)} dps")
    else:
        print("\nno hits")

asyncio.run(main())
