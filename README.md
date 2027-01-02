# deepPan

An electronic tenor steel pan, built in three prototype stages:

1. **Active sticks** that know when, how hard, and where they hit.
2. **A sensed cardboard mock-up**, with a piezo under every note pad, fused with the stick data.
3. **A 3D-printed pan** with a sensor in every pad.

**Live site:** [proflewis.github.io/deepPan](https://proflewis.github.io/deepPan/): play the pan and design its sounds in the browser.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/profLewis/deepPan/blob/main/deepPan_Colab.ipynb)

![Roadmap](stage1_sticks/docs/figs/01_roadmap.png)

## Status (December 2026)

| Stage | Folder | What | Status |
| --- | --- | --- | --- |
| 1 | [`stage1_sticks/`](stage1_sticks/) | Seeed XIAO nRF52840 Sense (6-axis IMU, microphone, BLE, LiPo charger) on the butt of each stick. Hits, velocity, which note and where on the pad; BLE MIDI out. | M1 (IMU stream) run on hardware: 829 Hz, near pass. FIFO fix next. |
| 2 | [`stage2_mockup/`](stage2_mockup/) | Bare piezo discs under a 1:1 cardboard mock-up, peak-held and read through 3 multiplexers (one per ring) into a Pico 2. | Circuit, wiring and **printable parts ready** ([hardware/print](stage2_mockup/hardware/print/)). Mux boards in hand; other parts on order. **New plan:** [120 Hall sensors](stage2_mockup/hall/PLAN_120.md), design stage. |
| 3 | [`stage3_printed_pan/`](stage3_printed_pan/) | The printable tenor pan from a 3D scan: 29 note pads with sensor mounts, 7 body pieces, bottom plate, Bambu P1S build plates. | Build pipeline complete. |
| — | [`sound/`](sound/) | Synthesis, sampling and analysis tools shared by all stages; feeds the web player. | Working |

Full stage 1 and 2 plan, with 17 diagrams: [`stage1_sticks/README.md`](stage1_sticks/README.md) ([PDF](stage1_sticks/docs/plan.pdf)). Sources and related projects: [REFERENCES.md](REFERENCES.md).

## The pan

The tenor pan has **29 note pads** in three rings:

| Ring | Pads | Interval | Octave |
| --- | --- | --- | --- |
| Outer | O0–O11 | 4ths | 4 |
| Central | C0–C11 | 5ths | 5 |
| Inner | I0–I4 | 6ths | 6 |

![Tenor Pan Note Layout](docs/tenor_pan_layout.png)

All stages share stage 3's pad geometry (`stage1_sticks/host/pan_geometry.py` loads it in a level frame), so the cardboard mock-up, the stick calibration and the printed pan use one coordinate system.

## How it works

**Stage 1: the sticks.** The IMU streams at 833 Hz. A hit detector finds impacts and their velocity. *Which note* is a classification on the stick's orientation at impact (pitch, yaw relative to an anchor, roll, stroke direction), never on double-integrated position. *Where on the pad* is a Gaussian-process regression onto pad coordinates, with uncertainty; it's realistic on the large outer pads. Yaw drifts without a magnetometer, so a scalar Kalman filter tracks the yaw offset, updated from confident hits and a home-note double tap. The onboard microphone adds onset timing and, on real pads, pitch.

![Strike position](stage1_sticks/docs/figs/14_strike_position.png)

**Stage 2: the mock-up.** Each pad has a piezo → 1 kΩ → 1N4728 3.3 V zener clamp → 1N4148 → 10 nF ∥ 1 MΩ peak-hold, so hits of tens of volts can't hurt the mux, and the scan can't miss a hit. Three CD74HC4067 muxes, one per ring, feed the Pico 2's three ADC inputs.

![Phase 2 wiring](stage1_sticks/docs/figs/12_phase2_wiring.png)

**Stage 2, Hall sensors (planned, January 2027).** 120 DRV5055 Hall sensors under the pads track a magnet in the stick tip, alongside the 29 piezos. Eight [printed mux boxes](stage2_mockup/hardware/print/hall_boxes/) of 15 sensors and two piezo muxes feed one Pico 2. Up to four muxes share each analogue pin, switched on one at a time, so it should read everything in about 0.45 ms. It sends each hit by wire to the sound board, which keeps its own Pico H. A 5000 mAh cell should run it for about 7 hours. None of this is built yet. Full plan: wiring, ADC choice, battery and boxes in [PLAN_120.md](stage2_mockup/hall/PLAN_120.md).

![Hall sensor wiring](stage2_mockup/hall/plan_120_wiring.png)

**Every sensor is a clue.** IMU, piezos (with crosstalk), timing and the microphone are combined as likelihoods. When a hit is confident, the struck pad's known 3D surface constrains the stick tip, which recalibrates the yaw offset, pivot, length and mounting. Low-confidence hits update nothing. It's a data-assimilation loop.

![Self-calibration](stage1_sticks/docs/figs/15_self_calibration.png)

## Printable parts for stage 2

In [`stage2_mockup/hardware/`](stage2_mockup/hardware/), all OpenSCAD, rebuilt by `make_print.sh`:

| Part | |
| --- | --- |
| Clamp ring and top plate for bare piezo discs, plus a fit gauge to measure your discs | ![mount](stage2_mockup/hardware/renders/mount_assembly.png) |
| Per-pad circuit box (42 × 24 mm, 29 labelled lids) | ![module](stage2_mockup/hardware/renders/exploded.png) |
| Mux box, one per ring, stacking with the Pico at the pan centre | ![mux](stage2_mockup/hardware/renders/mux_exploded.png) |
| Alternative: tiles that tessellate the underside along the drum's groove areas | ![tiles](stage2_mockup/hardware/renders/tessellation.png) |

Bambu P1S settings (0.4 mm nozzle, PLA) and a Bambu Studio preset are in the [hardware README](stage2_mockup/hardware/README.md#printing).

## Stage 3: the printed pan

```bash
cd stage3_printed_pan           # scripts use paths relative to this folder
./build_from_scratch.sh         # regenerate the definitive model (~90 min)
python3 test_pipeline.py        # checksum check against the committed manifest
```

The pipeline extracts the grooves from the scanned bowl, builds 29 note pads and a 5 mm body, splits it into 7 P1S-sized pieces with hidden joinery, and writes 14 `.3mf` build plates. See [`stage3_printed_pan/README.md`](stage3_printed_pan/README.md) for the parts list, joinery and note-pad mounts.

## Sound

```bash
python sound/generate_sounds.py   # run from the repo root: writes sounds/ for the web player
```

The web synth ([synth.html](synth.html)) and player ([player.html](player.html)) use additive synthesis with 14 parameters (envelope, harmonics, sub bass). See [`sound/README.md`](sound/README.md).

## Repository layout

```
deepPan/
├── index.md, player.html, synth.html, _config.yml   # the website (GitHub Pages)
├── deepPan_Colab.ipynb                               # synthesizer in Colab
├── REFERENCES.md                                     # sources [R1]…, consulted vs background
├── docs/                                             # shared images
├── stage1_sticks/        # plan, firmware (Arduino), host tools (Python), diagrams, results
├── stage2_mockup/        # build sheet; hardware/ = OpenSCAD parts, layout, print files
├── stage3_printed_pan/   # printable pan: pipeline scripts, data, 3MF build plates
└── sound/                # synthesis and sample tools
```

## Hardware in hand

XIAO nRF52840 Sense (3 more due 13 Dec), E-flite 150 mAh 1S LiPos, Percussion Plus PP458 tenor sticks, 2 × Pico 2, 9 bare piezo discs (two sizes), 1N4728–1N4737 zener kit, DFPlayer Mini. CD74HC4067 mux breakouts (10). To buy for stage 2: per-pad R/C/1N4148, about 20 more piezos.

## License

This project is for educational and personal use.
