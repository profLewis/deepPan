# deepPan: notes for Claude Code

An electronic tenor steel pan, built in three prototype stages. This file hands over the context from the session that planned the stick work (3 Dec 2026), so a new session can carry on without it.

## Working style

- The owner prefers direct, terse feedback, and honest acknowledgement of failures with a concrete alternative.
- Keep the website working: `index.md`, `player.html`, `synth.html`, `_config.yml`, `docs/` and `deepPan_Colab.ipynb` stay at the repo root (GitHub Pages at proflewis.github.io/deepPan, and the Colab badge links there).
- Commit or push only when asked. Branch first if on `main`.
- Narrate each step: one line before (what and why), one line after (result).
- The repo lives at `~/code/deepPan`, **outside iCloud** (iCloud Drive deleted `.git/index` repeatedly when it was in `~/Documents`). On another Mac, `git clone` it to the same place; move work between Macs with push/pull, never a synced folder.

## Layout

| Folder | What |
| --- | --- |
| `stage1_sticks/` | Active IMU sticks. `README.md` is the full plan (16 diagrams, PDF at `docs/plan.pdf`). Firmware, host tools, results. |
| `stage2_mockup/` | Cardboard mock-up with piezo hit sensors through 3 × CD74HC4067 muxes (one per ring) into a Pico 2. Build sheet and printable parts (`hardware/print/`). |
| `stage3_printed_pan/` | The original printable-pan pipeline, moved unchanged. **Run its scripts from that folder** (paths are relative to it). |
| `sound/` | Synthesis and sample tools shared by all stages. Run `python sound/generate_sounds.py` from the repo root so `sounds/` lands where the web player expects it. |

## The idea

- **Stage 1:** a Seeed XIAO nRF52840 Sense (LSM6DS3TR-C 6-axis IMU, PDM microphone, BLE, LiPo charger) on the butt end of a Percussion Plus PP458 tenor stick. The stick detects hits, velocity, **which note** it hit, and ideally **where on the pad** (for different effects). It's calibrated by hitting known points on a cardboard mock-up, with BLE MIDI out.
- **Location:** use orientation at impact, never double-integrated position. Which note is a classification (one Gaussian per pad over pitch, yaw relative to an anchor, roll and stroke direction). Where on the pad is a Gaussian process regression onto drum-surface coordinates (u, v), with uncertainty. Yaw has no magnetometer, so it drifts: track the yaw offset with a scalar Kalman filter, updated from confident hits and a home-note double tap.
- **Every sensor is a clue:** IMU, piezos (with crosstalk), timing and the microphone. Combine them as likelihoods. When the result is confident, the known 3D surface (stage 3 data, or the measured cardboard) constrains the tip position (`tip = pivot + R(q)·(L,0,0)` must lie on the struck pad), which recalibrates the yaw offset, pivot, length and mounting. Low-confidence hits update nothing. This is a data assimilation loop.
- **Pad geometry:** `stage1_sticks/host/pan_geometry.py` loads all 29 pads (O0–O11 outer, octave 4; C0–C11 central, octave 5; I0–I4 inner, octave 6) from `stage3_printed_pan/data/`, levelled with the section rotation matrix. Conservative radii: outer 36–51 mm, central 19–27 mm, inner 16–17 mm. Strike error ≈ lever × angle (about 6 mm per degree at 35 cm), so position within a pad is realistic on the outer ring only.
- **Microphone (owner's idea, not yet in the plan):** use the onboard microphone for hit onset timing, and on printed or real pads for note identity by pitch or spectral fingerprint, which doesn't drift. Compute features on the board (onset time, pitch, band energies); don't stream audio over BLE. Proposed as milestone M3b.

## Status (3 Dec 2026)

- Filament in hand: PLA, ePLA-LW, PLA-CF (needs a hardened nozzle, not yet fitted), TPU, Flex TPU Air, flex TPU.
- Hardware in hand: 1 XIAO nRF52840 Sense, 2 × E-flite 150 mAh 1S LiPo (PH 1.25 plug, 3C maximum charge), PP458 sticks, polyimide tape, SPDT slide switches, Wilson overgrip. A 3-pack of XIAO Sense boards is due on 13 Dec. Also in hand: 2 × Pico 2, a DFPlayer Mini, 9 bare piezo discs in two sizes (6 large, 3 small; exact diameters still to measure) and 6 eBay piezo shock modules.
- Stage 2 input protection: a 1N4728 (3.3 V) zener per pad, from the input node (after the 1 kΩ, **before** the rectifier diode) to GND. The owner has a 1N4728–1N4737 kit. Don't move the zener onto the hold capacitor: its leakage would drain it.
- To buy (mechanical, see `stage2_mockup/PLAN.md` parts list): 2 hanging straps (stainless mending plate 150 × 25 × 2 mm, embedded in the wall, hook through a 7 mm hole, M4 bolts at the foot into the frame), a 7 mm HSS drill bit, 4 M4 × 20 stainless bolts with nyloc nuts, about 700 6 × 2 mm N35 disc magnets (skins only), about 70 M2 × 6 self-tappers (cavity lids), Araldite, M3 screws and heat-set inserts.
- To buy for stage 2: per pad 1 kΩ, 1 MΩ, 10 nF and a small signal diode (peak-hold); **21 more 27 mm piezo discs** (27 pads take 27 mm, I2 and I4 take 20 mm; you have 6 × 27 mm and 3 × 20 mm).
- Branch `active-sticks` (the reorganisation and all stage 1 and 2 material) was merged into `main` on 3 Dec 2026.
- The owner will solder the LiPo to the XIAO's underside BAT+/BAT− pads, with the switch in the + lead.

## Progress later on 3 Dec 2026

- **M1 run on hardware:** the board is a Sense (IMU found, green LED). Result: 829.4 Hz, 0 lost on USB, 0 bad checksums, **2 samples missed by the MCU** in 60 s (loop stalls), accel saturated on 26 samples from hard desk taps (±16 g limit), gyro bias up to 2.5 dps, |g| = 1.005. Near pass. **Fix next:** read the LSM6DS3TR-C through its FIFO (continuous, 833 Hz, gyro + accel), keep the 21-byte packet, re-run until "Missed by MCU" = 0, and save the summary to `stage1_sticks/results/M1_bench_stream/`. **Done 17 Dec (not yet run):** `m1_imu_stream.ino` now reads the FIFO, with TIMER3 timestamps (the core's `micros()` steps every ~0.98 ms, which may explain the 2 "missed"). It compiles. Flash it and rerun `m1_log.py`.
- **Battery connection decided:** keep the battery's 1.25 mm Ultra Micro plug. Solder a mating 1.25 mm 2-pin pigtail (from a male + female pairs pack ordered on Amazon) to the XIAO's BAT+/BAT− pads, with the slide switch in the + lead. Check mating fit and polarity with a meter first; tape or glue the plugged joint against impact. Fallback: cut the plug and solder direct.
- **Also ordered or being ordered:** heatshrink assortment, Araldite Rapid (epoxy the board over a layer of polyimide tape so it can be cut free later), a no-clean flux pen, hardwood dowel for practice sticks, possibly a second PP458 pair.
- **Stage 2 per-pad circuit (drawn in `12_phase2_wiring.png`, orientation in `17_diode_orientation.png`):** piezo red → 1 kΩ → node A; 1N4728 zener node A → GND (band to node A); 1N4148 node A → node B (band to node B); 10 nF and 1 MΩ node B → GND; node B → mux Cn; piezo black → GND. Piezo mounts brass side to the cardboard. Parts per pad: 1 kΩ, 1 MΩ, 10 nF (code 103), 1N4148, 1N4728; plus 100 nF decoupling per mux.
- **Per-pad module designed:** `stage2_mockup/hardware/` has `piezo_module.scad` (42 × 24 × 6.8 mm printed box; parts in cradles; M2 holes on the 16 mm grid of deepPan's pad mount bosses; dovetails; lid labelled with the pad name), `layout.py` (box placement and wire lengths) and `tessellate.py` (owner's idea: tiles shaped as Voronoi cells of the pad centres so they tessellate the pan underside; 25/29 fit the circuit beside the piezo, I0, I1, I3 and I4 need it under the piezo). **Next:** generate printable tiles from `tiles.json`, and decide between boxes and tiles.

## Progress, late 3 Dec 2026

- **3 muxes, one per ring:** outer O0–O11 → GP26/ADC0, central C0–C11 → GP27/ADC1, inner I0–I4 → GP28/ADC2; S0–S3 shared on GP10–GP13. Figure 12 redrawn. The mux boxes (`stage2_mockup/hardware/mux_box.scad`) stack with the Pico in a hub at the pan centre, under the tile layer, on 4 × M3.
- **Bare-disc mount:** `piezo_mount.scad` (clamp ring 2.6 mm + 1 mm top plate, 3 × M2 through the cardboard). Disc sizes are placeholders (27/20 and 14/10 mm): the owner prints `piezo_gauge.stl` to measure, then edits the top of the file.
- **Printing:** `stage2_mockup/hardware/make_print.sh` builds all STLs into `print/`; P1S 0.4 mm PLA settings in the hardware README and `print/deepPan_P1S_PLA_0.4.json` (Bambu Studio preset, inherits "0.16mm Optimal @BBL X1C"; unverified import).
- **Mux breakouts in hand:** the common 16-channel panel boards (TS-YM-305): C0–C15 on one long edge, GND VCC EN S0–S3 SIG on the other opposite C4–C11, 2 × 3 mm holes on the control side; ~41 × 18.5 mm from a photo (calipers to confirm). `mux_box.scad` is built around this layout.
- Tessellation (groove cells): 22 tiles have the cavity beside the piezo, 7 (C5, C10, I0–I4) under it.

## Stick brief (6 Dec 2026), current stick design

The owner's brief is in `stage1_sticks/hardware/butt_housing/BRIEF.md` (verbatim, plus notes). Key facts:
- **Battery in the stick:** 500839 100 mAh PCM-protected LiPo (4.8 x 7.6 x 38.8 mm, 30 AWG leads) in a 9.5 x 65 mm axial bore in the 12.7 mm dowel, Kapton-wrapped (no room for foam).
- **XIAO Sense sanded to 16.5 x 21.0 mm** (castellated edge pads gone, edges sealed with Kapton); BAT+/BAT- underside pads only.
- **Switch:** SS-12D00G3, battery red -> centre pin, outer pin -> BAT+; must be ON to charge. Leave P0.13 (HICHG) alone: 50 mA charge = 0.5C.
- **Housing:** 3 parts (cradle + tenon, cover, tethered TPU cap) in `stage1_sticks/hardware/butt_housing/` (v6). Built at 18.6 OD, not the brief's 16.5 (a 16.5 board doesn't fit in 16.5).
- **v8 (14 Dec 2026), current:** the axial bore left the wood too thin, so the battery now lies in
  a 5.5 mm **slit** across the stick (parallel to the board: 89 % of the bending stiffness kept),
  leads through a 7 mm end hole into a 6.8 mm tenon. Housing body oval 18.6 x 15.0 (superellipse),
  magnetic cap kept. Source `butt_housing/housing_v8.py` (manifold3d; no OpenSCAD on this Mac);
  `slit_jig.stl` from `drill_guide.py` guides the end hole, both cross holes and the saw.
- **v9 (14 Dec 2026), current:** oval end piece cut to 23.2 mm (stops just in front of the board),
  no tenon; a split 14.7 mm sleeve runs on over the slit (the owner's battery is slightly wider
  than the stick; `BATT` in `housing_v9.py` is assumed 13.0 x 4.8 x 38.8, to be measured), held
  by one 1.75 mm filament pin through both halves and the wood, plus the cap. 5.5 mm end hole,
  cross holes at 8/48 mm, pin at 54 mm; `slit_jig.stl` updated to match.
- **v10 (14 Dec 2026), current (supersedes v8/v9):** stick HALF-LAPPED (as version B) to 0.5 mm
  below its axis for the battery; the oval (18.6 x 15.0) runs from the rear face over board and
  battery as the handle, then a collar onto the stick. Stick pinned to part 1 with 2 filament
  pins; cover held by a 45 deg lip on the collar (goes on forward-and-down), 2 TPU bands in
  grooves, and the cap. Battery size `BATT` still assumed (13.0 x 4.8 x 38.8): owner to measure.
  `housing_v10.py`; tools `lap_tools.py` (lap jig, pin guide).
- **v11 (15 Dec 2026), current:** as v10 but no TPU bands or vertical pins (owner disliked the bands;
  small printed pins print badly). Two 3 mm METAL CROSS PINS run across the handle (parallel to
  the joint, so lifting shears them): rear through part 1 + the half-lapped wood, front through
  lugs on the cover + the round stick; cap skirt at the rear. Lap jig guides both holes.
  `housing_v11.py`. `BATT` still assumed (13.0 x 4.8 x 38.8): owner to measure.
  Owner's stock (15 Dec): magnets 2x1, 3x1, 4x2, 6x2 mm; dowel pins 3x12 mm. Only 2x1 fits the
  rear faces (2.4 mm holes). 3x12 pins are short of the 17.7/18.5 mm through-holes: one per hole from
  one side for now; 3x18 pins or 3 mm rod for the final stick. Halves print on their own raft
  (`print_base.py`); lug clearance 0.2 mm after the second test print jammed.
- **v12 (15 Dec 2026), current:** v11 with NO SWITCH (owner removed it), 3x1 magnets in part 1's
  rear face (2x1 in the cover), board stops at the pocket's front corners (USB push), halves printed
  FRONT END DOWN on `print_base.with_ring_base` (seat + domed posts), overhangs re-pointed for that.
  `housing_v12.py`; Bambu `print/housing_v12/`. `BATT` still assumed.
- **v13 (15 Dec 2026), current:** v12 + one M3 x 10 countersunk screw into an M3x4x5 heat-set insert
  between board and battery (cover was loose at the USB end); handle 84.4 mm. Owner's hardware:
  1490-pc M2-M5 countersunk machine screw kit + nuts, M2x6 pan self-tappers, M3x4x5 inserts, M3x10
  countersunk. Metal 3 mm pins rejected: printed pins `pins_v12.stl` (ends follow the oval, flat down).
- **Firmware brief:** BLE MIDI, `TenorStick-L` note 60 / `-R` note 62, accel +-16 g at 833 Hz, gyro off, 2.8 g trigger, 3.5 ms peak window -> velocity 20-127, 35 ms lockout, Note Off at 25 ms. Not written yet; gyro off conflicts with note-by-orientation (fine for a single-note trigger stick).

## Hall sensors in stage 2 (16 Dec 2026)

Owner's brief: Hall sensors in every pad plus a magnet in each stick tip, which tells which pad was hit (rejects piezo crosstalk) and which hand. The design is in `stage2_mockup/hall/HALL.md`.
- **Decided (owner):** 101 DRV5055A1 sensors. Each pad has one at the centre; outer pads add a ring of 4, central pads a ring of 2.
- **Skins:** screwed down with M2 × 6 self-tappers. There are NO skin magnets any more (they offset the sensors).
- **Location hole:** a blind pocket in the skin underside with a 4.4 × 3.4 mm seat, leaving 1.0 mm of PLA plus the TPU top over the sensor. A 5.2 mm wire hole runs through the tile under it.
- **Piezo:** moved off the centre to make room (`hall_sensors.json`, used by `make_tiles.py`).
- **Hub:** 10 CD74HC4067 muxes.
  - Piezos alone on ADC0 (GP26). The Hall outputs would charge the peak-hold caps through a shared line.
  - Outer Halls on ADC1 (GP27); central and inner Halls on ADC2 (GP28).
  - S0–S3 on GP10–13; EN0–EN3 on GP14–17.
  - Every Hall channel has an RC filter (1 kΩ / 100 nF) on stripboard filter cards in printed mux sleds (`hardware/mux_sled.py`).
  - Two AMS1117 rails, about 0.6 A in all, so a 5 V 2 A supply.
- **Stick tips:** 5 × 10 mm N52 magnets, right stick N out, left stick S out.
- **Model findings:**
  - a sensor sees the tip only within about 15–20 mm;
  - polarity is reliable only right over a sensor, so the IMU stays the main source for which hand;
  - predicted hit detection about 87% (simulated).
- **Next:** bench test H1 with `print/hub_and_hall_test/` before buying sensors.
- **17 Dec:** two Picos. The hub Pico scans; the control box Pico (Pico Audio) plays, and is the USB-MIDI device. They're joined by UART1 over the GX16 lead, which also carries 5 V and GND from the box.
  - Filter cards are 46 × 46 mm (4 per 95 × 127 board).
  - Inner pads I0–I4 have a 24 × 14 mm junction cavity. Their peak-hold circuit is on the hub's P-I card, and every pad now has its screws, pins and lid bosses (I4: 2 skin screws, 1 pin).
  - Lid board (H3) done: a ribbon notch on every Hall tile, sensor-wire channels in the tile undersides, and a 3V3H well on the lid (`hall/hall_lid_wiring.png`).
  - The bench test script is `hall/h1_bench.py`. Control box: OLED and knob menu done.
- **Firmware:** `stage2_mockup/firmware/p2_hall` (hub; `d` = H1 bench mode) and `p2_box` (control box). Both compile; neither has run on hardware. DRV5055 order from Mouser: about 120 (owner, 17 Dec), so 19 spare; check the variant on the bag (A1 assumed: 60 mV/mT at 3.3 V, `SENS_MV_PER_MT` in p2_hall).

## Next steps

0a. **Tiles print flipped (4 Dec, after the first ePLA-LW tile I3 sagged in its cavity bridge):** skin face on the bed, cavity up; spokes full height, 3 × 6 mm dowels instead of printed pins, no underside label tab. `first_batch_ePLA-LW.3mf` was removed because it held the old tile: rebuild it with `python make_bambu.py first_batch` (needs Bambu Studio, Mac only).
0. **Stage 2 revised (4 Dec 2026): no cardboard.** Follow `stage2_mockup/PLAN.md`: each pad is a printed PLA skin (curved playing face, flat underside) on a flat sensor tile, on a frame made only of flat parts, so nothing needs supports. Steps P1–P7. The flat tiles in `stage2_mockup/hardware/make_tiles.py` are the tile design; only their outlines change (true-surface cells). Materials: skins and frame in plain PLA (PLA-CF later, needs a hardened nozzle, not yet fitted), tiles and lids in ePLA-LW, isolating pads in Flex TPU Air. Decided 4 Dec: the stack, 2 mm PLA skins. The scan is gitignored: copy it from `~/Documents/retirement/3D printing /tenor-steel-pan-1/Tenor Pan only.obj` into `stage3_printed_pan/data/`.

1. **M1:** flash `stage1_sticks/firmware/m1_imu_stream/m1_imu_stream.ino` (Arduino IDE, "Seeed nRF52 Boards" core, not mbed; board "Seeed XIAO nRF52840 Sense"), then run `python stage1_sticks/host/m1_log.py`. Pass mark: no dropped samples over 60 s. The sketch hasn't run on hardware yet. If the LED stays solid red, the IMU wasn't found: check the board really is a Sense and that the IMU bus is `Wire1`.
2. Add M3b to the plan: a sketch that records a short microphone window plus IMU data around each hit, and an analysis script.
3. M2: build stick 1 (wiring diagram `stage1_sticks/docs/figs/04_power_wiring.png`).
4. M3: hit detection, M4: velocity, M5: drift, M6: 6-zone location, M6b: strike position. See the milestone table in `stage1_sticks/README.md`.

## References

`REFERENCES.md` at the repo root lists every source and related project, with how each was used (consulted vs background). Cite new sources there, and use the [R#] labels in plans.

## Regenerating docs

```
python stage1_sticks/tools/make_figs.py        # all diagrams -> stage1_sticks/docs/figs/
cd stage1_sticks && pandoc README.md -o docs/plan.pdf --resource-path=. \
  -V geometry:margin=1.8cm -V mainfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" --pdf-engine=xelatex
```
