# Stage 2: sensed cardboard mock-up

Part of [deepPan](../README.md). Stage 2 adds a hit sensor under each pad of the [stage 1](../stage1_sticks/) cardboard mock-up, then learns to combine the drum's signals with the active sticks' IMU. The full reasoning is in the [stage 1 plan](../stage1_sticks/README.md#looking-ahead-risks-and-open-questions). This page is the build sheet.

![Phase 2 multiplexer wiring](../stage1_sticks/docs/figs/12_phase2_wiring.png)

## The mock-up

- **Layout.** Mark the cardboard out at 1:1 from the real deepPan pads. `python ../stage1_sticks/host/pan_geometry.py` prints every pad's centre (mm, level frame), its conservative radius and its MIDI note. Use the same cardboard disc that the stage 1 calibration used, so that the stick data stays valid.
- **Mounting.** Put it on a rigid stand at a fixed height and tilt, and record both: the stick calibration depends on them, and they define the surface model used for self-calibration.
- **Sensors.** Glue one piezo under each pad's centre. You have 9 enclosed piezos (6 large, 3 small) from The Pi Hut, so start with 9 pads and add the rest once the method works.

![Real deepPan layout for the mock-up](../stage1_sticks/docs/figs/08_mockup_layouts.png)

## Electronics

| Part | Qty | Have? | Note |
| --- | --- | --- | --- |
| Raspberry Pi Pico 2 | 1 | yes (2) | ADC0/ADC1 read the muxes; GP10–GP13 drive S0–S3 |
| CD74HC4067 16:1 analog mux breakout | 2 | no | Mux A: pads 1–16, mux B: pads 17–29; run from 3V3, EN to GND |
| Piezo disc | 29 | 9 | One per pad, under the centre |
| Peak-hold per pad: 1 kΩ, small signal diode, 10 nF, 1 MΩ | 29 sets | no | Holds the peak for ~10 ms, so the scan can't miss a hit; tune on real pads |
| eBay piezo shock modules (digital out) | 6 | yes | Fallback for timing-only pads; power from 3V3 |

The Pico scans every channel in a loop: set S0–S3, let the mux settle, read ADC0 and ADC1. It reports a hit when a channel's held peak rises past a threshold, sending the pad, amplitude and a microsecond timestamp over USB serial to the host.

## Fusion and self-calibration

Each signal is a noisy clue. Piezos pick up crosstalk from neighbouring pads, the stick's yaw drifts and the timing jitters. The host matches stick hits to drum hits by time and multiplies the likelihoods. When the result is confident, the strike point is known, and the tip-on-surface constraint recalibrates the stick (yaw offset, pivot, length, mounting).

![Fusion](../stage1_sticks/docs/figs/13_fusion.png)

![Self-calibration loop](../stage1_sticks/docs/figs/15_self_calibration.png)

## Milestones

| # | Milestone | Test | Pass mark |
| --- | --- | --- | --- |
| P1 | One pad | Scope or log one piezo through its peak-hold; soft to hard hits | Peak tracks strength; held for the scan interval |
| P2 | 9 pads, one mux | Hit each pad 20 times; log all channels | Crosstalk matrix measured; the struck pad is the largest ≥ 95% of the time |
| P3 | Time sync | Stick and drum log the same hits | Hits matched one to one; offset and jitter measured |
| P4 | Fusion | Prompted test on the 9 pads with and without the drum | Fused accuracy beats the stick alone and the drum alone |
| P5 | Self-calibration | Play a 10-minute free session with no prompts | Stick accuracy holds or improves without recalibrating |
| P6 | All 29 pads | Second mux and the remaining piezos | P2 and P4 hold across all three rings |

Results go in [results/](results/).
