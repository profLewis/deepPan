# deepPan

An electronic tenor steel pan, built in three prototype stages: active drumsticks that know where they hit, a sensed cardboard mock-up, and a 3D-printed pan with a sensor in every note pad.

**Live site:** [proflewis.github.io/deepPan](https://proflewis.github.io/deepPan/): play the pan and design its sounds in the browser.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/profLewis/deepPan/blob/main/deepPan_Colab.ipynb)

![Roadmap](stage1_sticks/docs/figs/01_roadmap.png)

## Prototype stages

| Stage | Folder | What | Status |
| --- | --- | --- | --- |
| 1 | [`stage1_sticks/`](stage1_sticks/) | Active steel pan sticks: a XIAO nRF52840 Sense IMU on each stick detects hits, velocity, which note was struck and where on its pad, calibrated on a cardboard mock-up; BLE MIDI out. Full plan with diagrams ([PDF](stage1_sticks/docs/plan.pdf)). | M1 firmware ready |
| 2 | [`stage2_mockup/`](stage2_mockup/) | Piezo hit sensors under the cardboard mock-up through two 16:1 multiplexers into a Pico 2, fused with the stick data; confident hits recalibrate the sticks. | Planned |
| 3 | [`stage3_printed_pan/`](stage3_printed_pan/) | The 3D-printable tenor pan: 29 note pads with sensor mounts, 7 body pieces, Bambu P1S build plates, a reproducible build pipeline. | Build pipeline complete |
| — | [`sound/`](sound/) | Synthesis, sampling and analysis tools shared by all stages. | Working |

The tenor pan has **29 note pads** in three rings: 12 outer (O0–O11, octave 4, in 4ths), 12 central (C0–C11, octave 5, in 5ths) and 5 inner (I0–I4, octave 6). Stages 1 and 2 use stage 3's pad geometry directly, so the mock-up, the stick calibration and the printed pan share one coordinate frame.

![Tenor Pan Note Layout](docs/tenor_pan_layout.png)

## Repository layout

```
deepPan/
├── index.md, player.html, synth.html, _config.yml   # the website (GitHub Pages)
├── deepPan_Colab.ipynb                               # synthesizer in Colab
├── docs/                                             # shared images
├── stage1_sticks/        # IMU sticks: plan, firmware, host tools, diagrams, results
├── stage2_mockup/        # sensed cardboard mock-up: build sheet, results
├── stage3_printed_pan/   # printable pan: pipeline scripts, data, 3MF build plates
└── sound/                # synthesis and sample tools
```

## License

This project is for educational and personal use.
