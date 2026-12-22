# One-stick Hall prototype: 3 sensors direct, or 8 through 1 mux; 1 Pico (22 Dec 2026)

One stick with a magnet in its tip, over two pads (O3 and C3) laid flat on card with their real sensor positions. It needs no piezos, hub or printed pan, and answers: **does the tip magnet tell the pad, and roughly how hard, on real strokes?** It sits between H1 (one sensor) and H4 (two real pads) in [HALL.md](../HALL.md). Pins match the hub.

## First go: 3 sensors, no mux

A Pico has only 3 free ADC pins (GP26, GP27, GP28), so the smallest rig is 3 sensors wired straight in. This is what the sketch builds by default (`USE_MUX 0`). Set `USE_MUX 1` near the top for the 8-sensor mux rig below.

| Sensor | Template cross | Pico |
| --- | --- | --- |
| O3 centre (O3.H0) | C0 | GP26, pin 31 |
| C3 centre (C3.H0) | C5 | GP27, pin 32 |
| O4 centre (O4.H0) | not on it: put it about 110 mm from O3 | GP28, pin 34 |

Parts: 3 × DRV5055A1QLPG, 3 × 1 kΩ, 6 × 100 nF, a Pico 2, the magnet. The capacitors must be marked **104** (100 nF): with 102s (1 nF) the sensor was unstable, at 2-4 mT of noise against 0.09 mT with 104s. Wire GP26 first and run `check`: unconnected pins say "not connected" and are ignored. Send `b` (or run `check` again) after adding a sensor.

![no mux](wiring_no_mux.png)

Expect gaps: hits more than about 20 mm from a sensor are often missed. Simulated over the middle 75 % of each pad (300 hits each), the Hall sensors alone find 30 % on O3 and 61 % on C3, always on the right pad. **Aim close to the sensors.**

## With the stick's Bluetooth

`python stick1_ble.py` joins the stick (`tenor_stick_midi` on the XIAO) to the rig: the stick says when and how hard, the Pico says which pad. The Pico 2 has no radio, so the Mac passes each hit on. This replaces the Hall-only guess at contact. Each hit plays the note of the sensor with the strongest field: A4 for O3, A5 for C3, D4 for O4 (`--mute` to print only). The magnet must be on the same stick as the XIAO. "no pad seen" means the stick hit something more than about 20 mm from any sensor. Without the Mac: a spare XIAO wired to the Pico's UART as its radio, or a Pico 2 **W**.

## Parts (8-sensor mux rig)

| Part | Qty | |
| --- | --- | --- |
| DRV5055A1QLPG | 8 | From the Mouser order. Check they're marked **55A1**: 55A2 is half as sensitive |
| CD74HC4067 breakout | 1 | In hand |
| Pico 2 | 1 | In hand (a Pico 1 also works) |
| 5 × 10 mm N52 axial magnet | 1 (2 for both sticks) | Bought yet? |
| 100 nF ceramic | 17 | 8 at the sensors, 8 filters, 1 at the mux |
| 1 kΩ | 8 | Filters |
| Breadboard, wire, stiff card | | Card: a base, a 1.5 mm spacer and a 2.5 mm top sheet |

## Build

1. **Template:** print `template.pdf` at 100 % and check the 100 mm line. Glue it to the base card.
2. **One sensor first (C0, O3's centre).** Lay it flat on its cross, **marked face up**, legs towards you: left to right 1 VCC, 2 GND, 3 OUT. Bend the legs down through the card. Solder the 100 nF across VCC and GND close to the body.
3. **Wire** as below. Everything runs from the Pico's **3V3(OUT), never 5 V**: a 5 V sensor output can damage the ADC. Eight sensors draw about 50 mA, so no regulator is needed.
4. **Flash** `../../firmware/p2_stick1` (Arduino IDE, board "Raspberry Pi Pico 2"), with `USE_MUX 1`, or from `stage2_mockup/firmware`:
   `arduino-cli compile --fqbn rp2040:rp2040:rpipico2 --build-property "compiler.cpp.extra_flags=-DUSE_MUX=1" -u -p /dev/cu.usbmodemXXXX p2_stick1`
5. **`python stick1_log.py check`:** C0, C14 and C15 must say ok. Unwired C1–C7 won't yet. Then add the other 7 sensors and check again.
6. **Cover:** the spacer round the sensors, then the 2.5 mm top sheet (stands in for the skin: 1 mm PLA + 1.5 mm TPU).
7. **Stick:** drill the tip 5.2 × 10.5 mm on its axis and glue the magnet in with its **north pole out**. For a first try, tape it to the end of a dowel. North out makes the readings go **negative**.
   **Second stick (later):** the same magnet the other way round. Mark each stick once `live` shows its sign with the tip right over a sensor:

   | Stick | Pole out of the tip | Reading over a sensor | Sketch says |
   | --- | --- | --- | --- |
   | Right | North | negative (blue) | R |
   | Left | South | positive (red) | L |

   `x` swaps R and L if you fit them the other way round.

![wiring](wiring.png)

## Run

- `python stick1_log.py live`: map of the 8 sensors, with hits marked. Play with it first.
- `python stick1_log.py test`: 20 hits on each pad, then waving without touching. Saves `summary.txt`, `hits.csv` and `raw.csv` in `../../results/stick1/<date>/`.

**Pass:** at least 75 % of hits found, at least 95 % of those on the right pad, noise under 100 µT.

| If | Then |
| --- | --- |
| Hits missed near pad edges | lower the threshold: `--hit 0.7` (more false hits) |
| False hits while waving | raise it: `--hit 1.5` |
| C14 or C15 BAD | S0–S3, EN or SIG wiring |
| One sensor "off centre" | magnet or steel nearby, or its wiring |

## What to expect (`sim_hits.py`)

The sketch's own detector (`hit.h`), run on simulated strokes: 400 per pad, 0.7–4 m/s, over the middle 75 % of each pad, stick at 25–50°, 0.1 mT noise. **These figures are simulated; `hit.h` hasn't been measured on hardware.**

| | O3 | C3 |
| --- | --- | --- |
| Hits detected (each exactly once) | 79 % | 83 % |
| Right pad, of those detected | 100 % | 100 % |
| Right hand, where the field is over 10 mT (about 1 detected hit in 5) | 100 % | 100 % |
| Speed against true speed (correlation) | 0.62 | 0.71 |

False hits: 5 of 60 when placing the stick slowly, 0 of 60 when sweeping over at 25–50 mm.

- **No piezo, so no proof of contact.** A fast stroke that stops just short looks like a hit. The missed fifth are mostly weak-field hits between sensors. Velocity is rough. In the pan the piezo supplies the trigger and velocity, and the Hall sensors only name the pad.
- **The hand sign needs more than 10 mT.** At contact with the stick at 25–50°, the sign is right for 60 % of hits over 3 mT, 76 % over 5 mT and 99 % over 10 mT. `p2_hall` still uses 3 mT (`HAND_MT`).
- **Two pads flatter the pad score.** The full pan, with neighbours on all sides, is predicted at 91–96 % (HALL.md).

## Files

`rig.py` (geometry, from the pan's own data), `make_drawings.py` (template and wiring), `sim_hits.py`, `stick1_log.py`, `stick1_ble.py`, `../../firmware/p2_stick1/` (sketch and `hit.h`).

## Without the computer

The stand-alone player (spare XIAO + Pico H sound box) is in [BOX.md](BOX.md).

## First hardware results (22 Dec 2026, no-mux build)

`python stick1_ble.py --chords` plays C, F and G on sensors 1, 2 and 3. The stick's IMU triggers the hit; the sensor with the biggest field change in the last 40 ms picks the note. Below 0.7 mT the hit is silent.

- 381 stick hits: 318 played, 63 (17 %) silent. Whether each note was the right one was not checked.
- The median change was about 1.6 mT, well below the 10-20 mT expected right over a sensor.
- Sensor 1's rest voltage kept drifting (1.13-1.28 V, should be about 1.65 V): probably a poor breadboard contact.
