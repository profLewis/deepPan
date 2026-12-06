# Project brief (owner, 6 Dec 2026): wireless BLE MIDI tenor stick

Kept verbatim as the reference for the v6 stick. Where the built design departs from it, see
"Notes against the brief" at the end and `README.md`.

## 1. System overview
Low-latency wireless BLE MIDI tenor stick (12.7 mm / 1/2" shaft): internal LiPo inside a drilled
hardwood dowel, slim 3D-printed butt-end housing wrapped in rubber grip tape (~17.5 mm grip).

## 2. Bill of materials
- **Shaft:** 12.7 mm hardwood dowel (hickory, ash, maple), bored axially from the butt end
  9.5 mm x 65 mm deep.
- **Battery:** 500839 1S 3.7 V 100 mAh LiPo pouch, 4.8 x 7.6 x 38.8 mm (~9.0 mm diagonal),
  built-in PCM protection, pre-soldered 30 AWG leads.
- **MCU + IMU:** Seeed XIAO nRF52840 Sense (LSM6DS3TR-C, BLE 5.0, 50 mA LiPo charger). Both long
  edges sanded from 17.8 to 16.5 mm (16.5 x 21.0 footprint; USB-C edge and the rear ceramic
  antenna untouched), sealed with Kapton tape.
- **Switch:** SS-12D00G3 micro SPDT slide (6.7 x 2.7 x 3.5 mm body, 3.0 mm knob).
- **Finish:** self-fusing silicone tape + rubberised grip tape (~0.5 mm).

## 3. Wiring and power
- Battery wrapped in one layer of Kapton (or thin foam), slid into the bore; leads exit into the pod.
- Battery red (+) -> switch centre pin; switch outer pin -> XIAO underside BAT+.
  Battery black (-) -> XIAO underside BAT-.
- **Charging:** leave P0.13 (HICHG) alone, so the XIAO charges at its default 50 mA (0.5C for
  100 mAh). The switch must be ON to charge through the rear USB-C.

## 4. Housing (3 parts)
1. **Lower cradle + stepped wood insert (PETG / tough PLA):** tenon 9.35 OD x 12 long, 5.5 wire
   bore; 8 mm taper 12.7 -> 16.5 OD into a 2.5 mm deep under-board cavity; lower half-shell
   16.5 OD x 21.2 with 0.8 mm side ledges, snap grooves, rear tether-collar groove; rear
   bulkhead 2.2 thick with USB-C stadium 9.2 x 3.4 at X = -2.3 (flush with the 1.48 mm USB-C
   overhang) and the switch (recess 6.85 x 2.85 x 0.8 + slot 2.1 x 4.6 at X = +4.7, knob 2.2 proud).
2. **Top cover (PETG / tough PLA):** 16.5 OD x 21.2 upper half-shell, 0.8 wall, 3.8 headroom
   over the PCB, metal-free over the antenna; clicks into part 1.
3. **Dome cap (TPU 95A):** 16.5 OD x 10 tall (R 8.25), USB-C dust plug at X = -2.3, blind
   pocket 3.5 x 6.5 x 3.2 at X = +4.7 over the toggle; flat strap 2.5 x 0.8 x 28 to a 16.5 ID
   ring collar under the grip tape.

## 5. Firmware (Arduino, "Seeed nRF52 Boards")
- Wire.h, Seeed Arduino LSM6DS3 (0x6A), bluefruit.h (BLEMidi + BLEDis).
- Accel +-16 g, 833 Hz, **gyro off** (~20+ h on 100 mAh).
- Advertises as `TenorStick-L` (channel 1, note 60); `TenorStick-R` note 62 for the pair.
- Trigger above 2.8 g net; peak g over a 3.5 ms window -> velocity 20-127; 35 ms retrigger
  lockout; Note Off after 25 ms; 3-byte `blemidi.send(msg, 3)`.

## Notes against the brief (Claude, 6 Dec 2026)
- **16.5 mm OD can't hold a 16.5 mm board** (pocket 16.65, no wall or ledges). The v6 housing
  is 18.6 OD, ~19.6 mm over tape, not ~17.5.
- **Battery in the bore is tight:** 9.0 mm diagonal in 9.5 mm leaves 0.25 mm a side. One layer
  of Kapton fits; foam won't.
- **Sanding to 16.5 mm removes the castellated edge pads** (0.65 mm a side), the only access to
  the GPIO pins. Fine for this stick (BAT pads underside, USB-C), but that board can't be
  reused on headers. Seal the cut edges (Kapton) as the brief says.
- **Gyro off conflicts with the project plan:** which note was struck comes from orientation at
  impact, which needs the gyro. Gyro-off suits a single-note MIDI trigger stick only. The
  battery-life figure assumes gyro off.
- **The current `tenor_pan_stick` firmware (v5) is not this:** it uses the gyro and streams. The
  BLE MIDI firmware in section 5 is still to write.
