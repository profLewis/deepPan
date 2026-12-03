# References and related work

Where the ideas, numbers and design choices in deepPan's stage 1 (active sticks) and stage 2 (sensed mock-up) came from. Each entry says how it was used, so that it's clear what was looked up and what comes from background knowledge.

- **Consulted:** the page or document was read while designing, and specific facts in the plans come from it.
- **Background:** the work shaped the approach, but wasn't read line by line for this design. Nothing is copied from it.

Numbers in brackets ([R1], ...) are the labels used in the plans.

## This project's own sources

| # | Source | Used for | How |
| --- | --- | --- | --- |
| R1 | deepPan stage 3 data: `stage3_printed_pan/data/notepads/notepad_properties.json`, `data/quarters/section_properties.json` (levelling rotation), `data/pan_centroid_offset.json` | Real positions, normals and sizes of the 29 pads; mock-up layout; tile tessellation; surface model for self-calibration | Consulted |
| R2 | deepPan `stage3_printed_pan/generate_notepad.py` (sensor bores: 16 mm for a 14 mm sensor in central and inner pads; 23.5 mm mount cylinder under outer pads) and `generate_mount_base.py` (M2 PCB bosses on a 16 mm grid) | Stage 3 sensor mounts; the piezo module's 16 mm M2 hole grid | Consulted |
| R3 | Lewis, P., Gómez-Dans, J., Kaminski, T., Settle, J., Quaife, T., Gobron, N., Styles, J. and Berger, M. (2012). An Earth Observation Land Data Assimilation System (EO-LDAS). *Remote Sensing of Environment* 120, 219–235 | Framing the self-calibration loop as data assimilation: a model prior (the surface), observations (confident hits), and a state that tracks calibration | Background (the owner's own work) |

## Hardware: datasheets, product pages and listings

| # | Source | Used for | How |
| --- | --- | --- | --- |
| R4 | Seeed Studio, *Getting Started with Seeed Studio XIAO nRF52840 Series*: https://wiki.seeedstudio.com/XIAO_BLE/ | XIAO Sense contents (LSM6DS3TR-C IMU, PDM microphone), charger, board package | Consulted |
| R5 | Zephyr Project, *XIAO BLE (Sense)* board docs: https://docs.zephyrproject.org/latest/boards/seeed/xiao_ble/doc/index.html | BQ25101 charger, IMU part number | Consulted |
| R6 | *seeed_xiao_nrf52840* CircuitPython API: https://circuitpython-seeed-xiao-nrf52840.readthedocs.io/en/latest/api.html | Charge current options (50 / 100 mA) | Consulted |
| R7 | Seeed forum, *Battery guidance for the nRF52840 Sense*: https://forum.seeedstudio.com/t/battery-guidance-for-the-nrf52840-sense/273224 | The BAT pads are on the underside and the onboard charger manages the cell | Consulted |
| R8 | STMicroelectronics, LSM6DS3TR-C datasheet: https://www.st.com/en/mems-and-sensors/lsm6ds3tr-c.html | Register map (CTRL1_XL, CTRL2_G, CTRL3_C, STATUS, output registers, FIFO), ±16 g / ±2000 dps ranges, sensitivities, 833 Hz ODR | Background: register values written from familiarity with the part and confirmed on hardware (M1) |
| R9 | Percussion Plus PP458 sticks: https://www.chamberlainmusic.com/products/pp458 | 18.8 cm hardwood shaft, rubber ring tip | Consulted |
| R10 | E-flite EFLB1501S45 150 mAh 1S battery: https://www.towerhobbies.com/EFLB1501S45.html, https://wheelspinmodels.co.uk/i/e-flite-3.7v-1s-150mah-45c-lipo-battery-205097/, https://www.rcteam.com/en/products/e-flite-150mah-1s-3-7v-45c-lipo-battery-eflb1501s45 | Connector type (PH 1.25 Ultra Micro), 3C maximum charge rate, size and weight | Consulted |
| R11 | Texas Instruments, CD74HC4067 16-channel analog multiplexer: https://www.ti.com/product/CD74HC4067 | Stage 2 mux (C0–C15, SIG, S0–S3, EN active low, 3.3 V operation) | Background |
| R12 | 1N4728A–1N4764A zener diode datasheets (Vishay, onsemi and others) | 3.3 V zener clamp; reverse leakage of up to ~100 µA near 1 V, which is why the zener sits before the rectifier | Background |
| R13 | 1N4148 small signal diode datasheets | Peak-hold rectifier | Background |
| R14 | Raspberry Pi, RP2350 datasheet: https://datasheets.raspberrypi.com/rp2350/rp2350-datasheet.pdf | Pico 2 ADC inputs (GP26–28), pin numbering | Background |
| R15 | The Pi Hut and eBay order emails (orders #1474830 and 15-14110-14707) and the Amazon order of 30 Nov 2026 | Parts in hand | Consulted |

## Algorithms and methods

| # | Source | Used for | How |
| --- | --- | --- | --- |
| R16 | Madgwick, S. O. H. (2010). *An efficient orientation filter for inertial and inertial/magnetic sensor arrays.* Internal report, University of Bristol: https://courses.cs.washington.edu/courses/cse466/14au/labs/l4/madgwick_internal_report.pdf | 6-axis orientation filter option | Background |
| R17 | Mahony, R., Hamel, T. and Pflimlin, J.-M. (2008). Nonlinear complementary filters on the special orthogonal group. *IEEE Transactions on Automatic Control* 53(5), 1203–1217. doi:10.1109/TAC.2008.923738 | 6-axis orientation filter option, with gyro bias estimation | Background |
| R18 | Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering* 82(1), 35–45 | Scalar Kalman filter for the yaw offset; EKF option for self-calibration | Background |
| R19 | Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning.* MIT Press: http://gaussianprocess.org/gpml/ | Strike-position regression with uncertainty | Background |
| R20 | MIDI Association, *Specification for MIDI over Bluetooth Low Energy (BLE-MIDI)* | Stick output as a standard BLE MIDI device | Background |
| R21 | Voronoi tessellation, computed with Shapely (https://shapely.readthedocs.io/) | Tessellated per-pad tiles under the pan | Method; tool |

## Related projects (prior art)

These are similar systems. They shaped the approach, and the plan should be compared against them, but no code or circuits were taken from them.

| # | Project | What it does | Relation to deepPan |
| --- | --- | --- | --- |
| R22 | **Freedrum**: https://www.nordicsemi.com/Nordic-news/2018/10/Freedrum-employs-nRF52832-to-wirelessly-connect-drumstick-attached-devices | Motion sensors clipped to ordinary drumsticks, gyro-based tracking on a Nordic nRF52, MIDI over BLE to a phone | Closest commercial analogue to stage 1: same chip family and output. A [teardown](https://www.allaboutcircuits.com/news/teardown-tuesday-virtual-drumkit-pcb-for-drumsticks/) shows an MPU6050 IMU and an nRF51822 in an earlier version |
| R23 | **Senstroke** (Redison): sensors for sticks and feet, BLE, MIDI out | Virtual drum kit; the player aligns the sticks with each virtual drum to set up the kit | The same idea as calibrating location from stick pose at known positions (stage 1, M6) |
| R24 | **HelloDrum** Arduino library (Ryo Kosaka): https://github.com/RyoKosaka/HelloDrum-arduino-Library, circuits at https://github.com/RyoKosaka/HelloDrum-arduino-Library/blob/master/docs/circuit.md | DIY e-drum piezo sensing, with multiplexer support (e.g. a 4051) | Prior art for piezo triggers read through a mux (stage 2) |
| R25 | **Edrumulus** (Volker Fischer): https://github.com/corrados/edrumulus | Open-source high-quality e-drum trigger module | Reference for trigger detection, crosstalk handling and positional sensing on drum pads |
| R26 | Cornell ECE 4760 (Fall 2025), IMU drumsticks project (Lahar, Huang, Baker): https://ece4760.github.io/Projects/Fall2025/ch2233_ljl97_amb663/index.html | 3D-printed drumsticks with a 9-DOF IMU (BNO085), RP2040, DFPlayer sound | A close student project; a 9-axis IMU with a magnetometer is the alternative to our 6-axis plus yaw-offset tracking |
| R27 | Traditional steel pan stick making (rubber or surgical tubing wound on a wooden or aluminium shaft) | Practice-stick tips | Background (general practice; no single source) |

## Tools

OpenSCAD (piezo module), Python with NumPy, Matplotlib and Shapely (figures, layout, tessellation), pandoc and XeLaTeX (plan PDF), Arduino with the Seeed nRF52 core (firmware).
