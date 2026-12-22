# Stage 2 with Hall sensors: which pad was hit (16 Dec 2026)

Every pad gets analog Hall sensors under its skin. Each stick gets a magnet in its tip: north pole out on the right stick, south pole out on the left. When a piezo fires, the hub checks which pad's Hall sensors see the magnet at that moment. A hit on pad A shakes the whole printed frame, so pad B's piezo may fire too, but only pad A has the magnet over it. This is the owner's "belt and braces" brief (16 Dec), with the changes below. It gives stage 2 a pad-side answer to "which note", independent of the stage 1 IMU sticks, which drift in yaw.

Decided by the owner (16 Dec):
- **101 sensors.** One at each pad's centre, plus a ring of 4 on each outer pad and 2 on each central pad.
- **No magnets in the pads.** Skins are screwed down, so nothing upsets the sensors or tugs at the tip magnet.

## What the sensors can and can't do (`hall_field.py`, `hall_layout.py`)

The field model treats the tip magnet as an axial cylinder (surface-charge model). The stick meets the pad at 25–50°. Each sensor reads Bz, the field component normal to its pad.

- **Reach.** A sensor sees the tip magnet within about 15 mm (6 × 3 mm N52) to 21 mm (8 × 4 mm N52), at a 1 mT threshold. Outer pads are about 60 mm across in equivalent radius, so **one sensor per pad sees only about a third of outer-pad hits**. That's why there are rings.
- **Polarity ("N = right hand") only holds close to a sensor.** Under a slanted stick the field has two lobes of opposite sign. One is strong, ahead of the tip; the other is weaker, behind it. So the sign is trusted only at the sensor reading the strongest field, and only if that field is above about 3 mT. The IMU sticks know which hand hit anyway; the Hall sign is a cross-check.
- **The plan as built** (`hall_sensors.json`):
  - **Magnet and depth:** a 5 × 10 mm N52 tip magnet, with its centre 6 mm above the playing surface at contact.
  - **Sensor depth:** 1.0 mm of PLA plus 1.5 mm of TPU over each sensor.
  - **Noise:** 0.05 mT rms.
  - **Hits simulated:** spread over the middle 75% of each pad.

  | Pads | Sensors | Hit seen (|Bz| > 0.5 mT) | Right pad from Hall alone |
  | --- | --- | --- | --- |
  | Outer (12) | 5 each | 87% (worst pad 78%) | 96% |
  | Central (12) | 3 each | 87% (worst 77%) | 91% |
  | Inner (5) | 1 each | 89% (worst 83%) | 89% |

  With the piezos narrowing the candidates to the pads that fired, the Hall only has to choose among those, so in practice it does better than "Hall alone".
- **Noise matters most.** At 0.2 mT rms of noise, outer-pad detection drops to about 70%. Hence an RC filter on every Hall channel, and step H1 (measure it).
- **Inner pads.** The 20 mm piezo crowds the centre sensor 4–9 mm off-centre. 12–15 mm piezo discs on I0–I4 would let it sit at the centre: consider buying them.

## Parts

| Part | Qty | Notes |
| --- | --- | --- |
| **DRV5055A1QLPG** (TI, TO-92 linear Hall, ratiometric, 60 mV/mT at 3.3 V, ±21 mT) | 101 + 10 spare | Mouser / DigiKey / Farnell, about £0.80. The **SS49E** is pin-compatible (1 VCC, 2 GND, 3 OUT) and cheaper, but about 6× less sensitive at 3.3 V. Fine for testing, not for the pan. |
| 100 nF ceramic, 0805 or leaded | 101 | Across VCC–GND at each sensor's legs |
| 1 kΩ + 100 nF | 101 each | RC filter per Hall channel on the filter cards (fc 1.6 kHz) |
| 10 kΩ | 4 | Two rail-monitor dividers |
| CD74HC4067 breakout (TS-YM-305 style) | 10 (3 in hand) | 3 piezo, 7 Hall |
| Stripboard | 10 cards, 46 × 46 mm (4 per 95 × 127 board) | Filter cards (P-O and P-C piezo cards: links only; P-I carries the inner pads' peak-hold) |
| AMS1117-3.3 module | 2 | 3V3H_A (outer, 60 sensors, about 360 mA) and 3V3H_B (central + inner, 41, about 250 mA) |
| 5 V 2 A USB-C supply + USB-C breakout, 1N5817 | 1 each | The Halls draw about 0.6 A, too much for the computer's USB |
| 10-way ribbon cable, 28 AWG | about 15 m | One per pad, pad to hub (lengths from `../hardware/wire_lengths.csv`) |
| 30 AWG wire, 3 colours | about 30 m | Sensor to lid board |
| **M2 × 6 pan self-tappers**, A2 stainless if possible | about 120 | Skin to tile (5 outer, 4 central, up to 3 inner) and sled cards |
| M3 countersunk + nuts or inserts | 22 | Sleds to the bottom plate (kit in hand) |
| **5 × 10 mm N52 axial magnets** | 2 + spares | Stick tips (owner's suggestion). Two stacked 6 × 3 mm N52 work about as well. |

No longer needed: the 700 6 × 2 mm skin magnets (PLAN.md parts list).

## The sensor in the pad (`../hardware/make_tiles.py`)

- **Location hole, in the skin.** It's a blind pocket in the flat underside:
  - a **rectangular seat** 4.4 × 3.4 mm, the full depth of the pocket, which fixes the sensor's position;
  - **1.0 mm of PLA** left over the sensor's face (`HALL_COVER`), plus the 1.5 mm TPU top layer;
  - a **leg slot** 3.4 mm wide on ONE side, for the bent legs. It's narrower than the 4.0 mm body, so the sensor fits only one way round and can't slide into it.

  It's in the skin's bed face, so it prints without supports.
- **Clamped, not just glued (16 Dec).** A soft TPU **keeper** (4.2 × 3.2 mm, 0.8–7.1 mm tall to suit the skin's thickness there) sits in the seat under the sensor's back and stands on the tile top. Screwing the skin down squeezes it 0.3 mm, which holds the sensor up against the seat's ceiling. The glue only locates it. Keepers print in TPU from `print/hall_keepers/keepers_<pad>.3mf`, each at its sensor's place, so you can see which goes where.
- **Fitting a sensor.** Bend the 3 leads down 90° about 1 mm from the body, with the branded face up. Solder the 100 nF across VCC (1) and GND (2) and the 3 wires, below the bend. Put a small drop of CA in the seat, press the sensor up into it with the legs in the slot, then push its keeper in under it.
- **Under it, in the tile.** The tile is solid under the sensor body, as a column for the keeper to stand on. The wire hole (a 5.2 × 3.2 mm slot) is under the leg slot, so the capacitor and the 3 wires go down there. Each sensor's legs point whichever of 4 ways leaves the hole most room. The wires run to the cavity in a 3.2 × 2.6 mm channel cut into the tile's underside (crossing spokes as notches), clear of the screw counterbores, pins and lid bosses: 1.7 m of channel over the 29 tiles. A sensor whose hole already opens into the cavity needs none. Every tile column is tied to a spoke or the rim, so none prints loose.
- **The piezo moves off the centre** to make room: about 18 mm on the outer and central pads, 7–11 mm on the inner pads. It's still glued in its skin pocket, as before.
- **Skins are screwed down.**
  - **Screws:** M2 × 6, from below through counterbored tile columns into pilots in the skin.
  - **Bite:** 2.5–4 mm into the skin, set by the local thickness, with the tip at least 0.8 mm under the face.
  - **Clearance:** each screw stays at least 7 mm from a sensor.
  - **Short of screws:** I2 and I3 have 2, I4 has 1 and I0 has none. Hold those with a few hot-glue dots at the rim.
- **No magnets.** They would offset the sensors by several mT, and the two beside the piezo could saturate the centre sensor.
- **Locating pins:** keep the 2 per pad, but print them (or use brass), not steel.

**Lid board (step H3, done 17 Dec):** every Hall tile's ribbon comes in through a 13.6 mm notch at the cavity's OUT end (the lid bosses keep clear of it). On outer and central lids: pin 1 3V3H to a new **3V3H well** with every sensor's VCC; pins 2, 8, 10 and every sensor's GND to the GND bus; pin 9 PZ to the OUT well (node B); H0–H4 spliced to the sensors' OUT wires. Roll the ribbon to pass the bowl's 6 mm hole.

![lid](hall_lid_wiring.png)

## Circuit

![one pad](hall_pad_wiring.png)

**Per pad:**
- **Sensors:** each has 3 wires (VCC, GND, OUT) to the **lid board** in the tile cavity.
- **Lid board:** joins the sensors' VCC to a 3V3H bus and their GND to a GND bus, and still carries the piezo peak-hold circuit, unchanged (outer and central pads).
- **Inner pads (I0–I4), 17 Dec:** too small for the piezo, a 36 mm circuit cavity, the centre sensor and skin screws (I0 had no screws or lid bosses, I4 one screw). Their peak-hold circuit (1 kΩ, 1N4728, 1N4148, 10 nF ∥ 1 MΩ) moves to the hub's P-I card, one per channel 0–4. The tile keeps a 24 × 14 mm **junction** cavity, placed under the piezo, where the ribbon is spliced (heatshrink) to the piezo and sensor wires; a plain lid closes it, and the ribbon leaves through one 13.6 mm notch. Pin 9 then carries the raw piezo, guarded by GND on pins 8 and 10. Each inner pad now has 3 skin screws, 2 pins and 2 lid screws, except I4 (the smallest): 2 skin screws, 1 pin, 2 lid screws. Inner skin screws stop 0.5 mm under the PLA face (under the 1.5 mm TPU top) because the inner skins are only 3.0–3.3 mm thick round the centre. Use A2 stainless screws: on I2 and I4 a lid screw is within 7 mm of the sensor.
- **Ribbon:** one 10-way ribbon runs to the hub. Pins: 1 3V3H, 2 GND, 3–7 H0–H4, 8 GND, 9 PZ (peak-hold node B; inner pads: the raw piezo), 10 GND. Central pads use H0–H2; inner pads use H0 only.

![hub](hall_hub_wiring.png)

**Hub:**
- **Muxes:** 10 × CD74HC4067 on the Pico 2's 3 ADC inputs.
  - **ADC0 (GP26):** the 3 piezo muxes.
  - **ADC1 (GP27):** 4 Hall muxes for the outer pads.
  - **ADC2 (GP28):** 3 Hall muxes for the central and inner pads.
  - **Selection:** S0–S3 (GP10–13) are shared by all 10. EN0–EN3 (GP14–17) each enable one mux on every line.
- **Every channel:** `hall_channels.csv`.
- **Piezos and Halls never share an ADC line.** At rest the Hall outputs sit at 1.65 V. Through the line's roughly 300 pF they would charge each piezo's 10 nF hold capacitor towards about 0.5 V and blunt it.
- **Spare channel 15:**
  - H-O0 reads 3V3H_A/2 and H-C0 reads 3V3H_B/2, for ratiometric correction (the sensors track their own supply, while the ADC uses the Pico's 3.3 V);
  - H-O1 and H-C1 read GND;
  - all other unused channels are tied to GND.
- **Two Picos:** the hub Pico on the bottom plate does all the sensing. The control box's Pico, on the Pico Audio board, plays the sound, runs the OLED and knob, and is the USB-MIDI device for the computer. The hub sends each hit to the box over a UART at 1 Mbaud: hub GP4 TX to box GP1 RX, and box GP0 TX to hub GP5 RX. The hub's own USB is for flashing and logging, with its door dropped.
- **Control lead (GX16-10 at the box):** pins 1–2 5 V, 3–4 GND, 5 hub TX, 6 box TX; 7–10 spare.
- **Power:** a 5 V 2 A brick into the control box, then down the lead to the hub. The battery option in the box (PowerBoost 1000C, 1 A) can't run the hub as well: it's for the box on its own.
  - One AMS1117-3.3 per Hall rail.
  - The Pico's VSYS gets 5 V through a 1N5817.
  - The muxes run from the Pico's 3V3.
- **Scan:** for EN0–EN3, then channels 0–15: set S, wait 3 µs, read the 3 ADCs. That's 64 steps, about 0.6 ms per full scan.

## Mux sleds (`../hardware/mux_sled.py`)

Each mux breakout plugs onto a 46 × 46 mm stripboard **filter card**, held in an open-top **sled** that's 67 × 57 × 14 mm with its ears and tie bar. Cut the cards so the copper strips run front to back (16 channel strips, plus a spare strip each side); 4 come from a 95 × 127 board whichever way its strips run. The corner holes nick the ends of strips 0 and 15, so solder the pad wires at least 6 mm in from the front edge. Each sled has:
- 4 card posts (M2 self-tappers);
- a 16-slot numbered **comb** on the front wall for the pad wires, with a cable-tie bar outside it for the ribbons;
- a back-wall notch for the 8-wire control lead;
- on Hall sleds, a side-wall notch for the 3V3H and GND pair;
- 2 ears with countersunk M3 holes to screw it to the bottom plate;
- its name, ADC line and EN line engraved on the back wall, and each pad's channels on the floor.

The **hub sled** (128 × 64 mm) holds the Pico 2 on its 4 holes, the two AMS1117 modules, the 5 V terminal and a bus card, with cable-tie slots. **Measure your regulator modules, terminal and breakouts:** the sizes are at the top of `mux_sled.py`.

Bambu projects:
- `print/mux_sleds/mux_sleds_PLA.3mf`: all 10 sleds on one plate, 4 h 22 min, 123 g;
- `print/hub_and_hall_test/`: the hub sled (45 min) and the Hall test pieces (45 min).

None needs supports and none raises slicer warnings.

## Where the electronics go: bottom plate and doors (`../hardware/hub_deck.py`)

Owner's idea (16 Dec): nothing hangs from the bowl, which is struck.
- **Ring plate:** 3 mm PLA in 4 quarters (each fits the bed), joined underneath by 4 splice strips (M3 bolts + nuts). It rests on a 5 mm **lip** round the inside of the wall's bottom edge (`wall.py`), held by 14 M3 bolts + nuts. A cut-out keeps the control box free to slide out.
- **Opening and frame:** a 301 × 204 mm opening in the middle, with a 7 mm frame round it holding M3 heat-set inserts.
- **3 doors** screw up into the frame from below (10 screws in all). The middle door carries the hub sled and 4 mux sleds; each side door carries 3. No sled straddles two doors. Undo a door's screws and it drops down on its ribbons, so leave about 100 mm of slack in each.
- **Ribbons:** a pad outside the opening drops its ribbon straight onto the ring plate. A pad over the opening runs its ribbon outward in loops on the bowl's underside (33 loops) to past the opening's edge, then drops. On the plate the ribbons follow a path round the frame, held by 12 printed clips, to their sleds' combs.
- **Print files:** `../hardware/print/bottom_plate/`. Picture: `../hardware/renders/hub_deck_view.png`.

## Firmware (hub Pico 2)

Written 17 Dec, compiles (arduino-pico 6.5.0, board "Raspberry Pi Pico 2"); not yet run on hardware.
- **Hub:** `../firmware/p2_hall/p2_hall.ino`. Its channel table `channels.h` is generated from `hall_channels.csv` by `python make_channels.py` (re-run it after `mux_sled.py`). USB serial: `?` settings, `b` baselines, `t<mV>` piezo threshold, `a<mT>` arming threshold, `s<pad>` streams a pad's Hall readings, `x` swaps the hand sign. **`d` is the H1 bench mode:** no muxes, one sensor (with its RC filter) straight on each of GP26–28, streaming mT at 1 kHz.
- **Control box:** `../firmware/p2_box/p2_box.ino` (Tools > USB Stack: Adafruit TinyUSB). It takes the hub's `H` lines, sends USB-MIDI (channel 1 right stick or unknown, channel 2 left), and plays a simple 3-partial voice through I2S. **Check the I2S pins against your audio board** (defaults: Pimoroni Pico Audio Pack, DATA 9, BCLK 10, LRCLK 11). Front panel: the SSD1306 OLED on I2C1 (SDA GP2, SCL GP3) shows the last hit; the EC11 knob (A GP6, B GP7, push GP8) runs a menu for volume, ring time, transpose and MIDI channel mode, saved in flash. Needs the Adafruit SSD1306 library.
- Build from the command line: `arduino-cli compile --fqbn rp2040:rp2040:rpipico2 p2_hall` (box: `--fqbn rp2040:rp2040:rpipico2:usbstack=tinyusb p2_box`).

The algorithm:

1. **Boot:** take 200 scans and keep each Hall channel's median as its baseline. Track it afterwards with a slow average (about 2 s), frozen while the channel is far from baseline.
2. **Every scan:**
   - work out B = (V − V_rail/2) / (S · V_rail / 3.3) for each Hall, using the rail monitor;
   - keep a ring buffer of the last 16 scans (about 10 ms);
   - when any sensor on a pad reads |B − base| > 0.5 mT, **arm** that pad for 20 ms (the owner's gate idea).
3. **Piezo rises above threshold:** start a 2 ms peak window. The candidates are the pads whose piezo crossed in that window.
4. **Score each candidate** by its strongest |ΔB| over −3 to +2 ms around the trigger, in units of that sensor's noise.
   - **Hit pad:** the armed candidate with the highest score.
   - **No candidate armed:** count it as crosstalk if another pad has a clearly bigger score; otherwise fall back to the piezo peak (and the IMU when fused).
5. **Hand:** the sign of ΔB at the strongest sensor, used only when |ΔB| > 3 mT. Check it against which stick's IMU felt the impact.
6. **Output:** a hit message over the UART to the control box (pad, velocity from the piezo peak, and the stick gyro when fused; hand), 25–35 ms retrigger mask per pad. The box plays it and sends USB-MIDI note on and off.
7. **Logging:** send every hit with all its Hall readings to the host, for the calibration loop. The sensor pattern also gives a rough strike position.

The owner's notes (16 Dec) also propose Nordic ESB from the sticks to a radio XIAO at the hub (about 1–2 ms) in place of BLE. The hub sled keeps the Pico's UART (GP0/GP1) free for that.

## Steps

| Step | What | Output |
| --- | --- | --- |
| H1 | **Bench test.** Print `hall_test` and fit one DRV5055A1 (and an SS49E if you have one) into a skin sample. Wire it to a Pico ADC with the RC filter. Fit a tip magnet to one stick. Run `python h1_bench.py` (with `p2_hall` flashed: it uses the direct mode): noise, B against distance compared with the model, then free strikes. Note the A1 saturates at 21 mT, which the 5 × 10 N52 reaches inside about 11 mm: a direct hit saturates (detection and sign still work). | `results/H1_bench/` |
| H1b | **One stick, two pads:** 8 sensors, 1 mux, 1 Pico, no piezos, on card. See [stick1/README.md](stick1/README.md). | `results/stick1/` |
| H2 | Stick tips: drill each tip on its axis for the magnet (5.2 × 10.5 mm; measure the rubber tip first), epoxy it in, **right stick N out, left stick S out** (mark them with a sensor or compass). Mark each stick. | |
| H3 | ~~Lid board: ribbon, 3V3H and GND buses~~ Done 17 Dec: `hall_lid_wiring.png`, `make_tiles.V3H_WELL`, wire channels in the tiles. | |
| H4 | Build and wire one outer pad (O3) and one central pad (C3), plus 2 Hall sleds, 1 piezo sled and the hub sled. Tap test: Hall readings, crosstalk O3 ↔ C3. | `results/` |
| H5 | Firmware as above; then the remaining pads. | |

Regenerate: `python hall_layout.py` (plan and figure, about 30 s), `cd ../hardware && python make_tiles.py` (tiles and skins), `python mux_sled.py`, `python hall_test.py`, `python make_bambu.py mux_sleds hub_and_hall_test`.

## Files

`hall_field.py` (field model, `hall_field.png`), `hall_layout.py` (placement and scoring, `hall_layout.png`), `hall_circuit.py` (the pad, hub and lid wiring figures), `hall_channels.csv` (every mux channel), `../hardware/hall_sensors.json` (per pad: piezo position and size, sensor positions), `../hardware/mux_sled.py`, `../hardware/hall_test.py`.
