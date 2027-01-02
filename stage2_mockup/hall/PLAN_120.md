# Hall sensor plan for the deepPan drum

2 January 2027. Design stage: nothing here has been built or tested yet.

## Recommendation

Build the eight 15-sensor mux boxes from the 120-sensor spec, and power them from the LiPo Rider Plus with a **5000 mAh** cell. Read them with the Pico 2’s own ADC, not the AD7606.

- **Why not the AD7606:** its built-in input filter needs about 80 µs to settle after each mux step. The spec allows 4 µs, and at that point a reading would still be about 94% the previous sensor’s value.
- **What that does to speed:** run correctly, the AD7606 takes about 1.4 ms to read all 120 sensors. The Pico 2’s ADC takes about 0.45 ms.
- **What the battery gives:** about 7 hours of typical use, or just under 4 hours if every part draws its maximum.
- **What the spec leaves out:** the 29 piezos. They go back in on two muxes of their own.

Two decisions are open:

- [ ] Start with the Pico 2’s ADC (recommended), or go straight to a Teensy 4.1? The mux boxes are the same for both.
- [ ] Battery only, or battery plus a USB-C supply for long sessions?

## ADC choice

Start with the Pico 2 already in hand. If the bench test shows too much noise, or the tip position lags on fast strokes, move to a Teensy 4.1. The mux boxes and ribbons stay the same.

| Option | Scan of all sensors, ms | Extra cost | Verdict |
| --- | --- | --- | --- |
| **Pico 2, built-in ADC** | about 0.45 | none | **Start here** |
| **Teensy 4.1, two built-in ADCs** | about 0.2 | about £27–30 | **Best upgrade.** Replaces the scanning Pico 2 and the AD7606, not the sound board’s Pico H; needs a firmware port |
| 8 × ADS7953, one per box | under 0.1 | about £11 each | Fastest, and replaces the muxes. Only sold as a tiny surface-mount chip, so it needs a custom board |
| 15 × MCP3208 on one bus | about 3 | 15 chips | Too slow |
| AD7606 | about 1.4 | already specified | Slowest sensible option behind muxes |

Scan times are calculated, not measured. At 3 m/s the stick tip moves about 1.4 mm during a Pico 2 scan, 0.6 mm during a Teensy scan and 4 mm during an AD7606 scan.

**On a Teensy 4.1,** each of the 10 muxes gets its own analogue pin, so one pass takes 16 steps instead of 64. EN is tied to ground in every box. It draws roughly 70 mA more than a Pico, which takes typical battery life from about 7.9 to 6.5 hours without the AD7606.

**The sound board’s Pico H stays as it is.** Scanning needs its own board, because the Pico-Audio uses GP26, GP27 and GP28, which are all three of the Pico H’s analogue pins. The spec’s pin table also puts the AD7606 on a Pico H, and its GP20 and GP21 clash with the sound board’s buttons. Three wires join the two boards:

- Scanner serial out (GP4 on the Pico 2, or pin 8 on a Teensy) to GP0 on the sound board’s GP0/GP1 connector
- Ground to ground
- 5 V to VCC, only if both share one battery

## Combined design

The PDF spec sets the structure, the deepPan repo supplies the pad layout and piezos, and the diagram is superseded where it disagrees with the PDF.

| Item | In the spec or diagram | In this plan |
| --- | --- | --- |
| Mux boxes | 8 boxes, 15 sensors each, own 3.3 V regulator | Kept |
| Channel C15 | Tied to ground | Reads half of that box’s 3.3 V rail, through two 10 kΩ resistors |
| ADC | AD7606, 4 µs settling | Pico 2 ADC; or AD7606 with 80 µs settling |
| Piezos | Missing | 29 piezos on 2 more muxes |
| Hit threshold | 45 counts, which is 1.8 mT | 0.5 mT, or most light hits are missed |
| Peak window | 3 ms | 1 ms, decided from the piezo |
| Radio packets | Every change on every sensor | Hits, plus the 12 strongest sensors |
| Box current | About 100 mA | About 35 mA typical, 71 mA maximum |

**Why C15 matters.** A Hall sensor idles at half its supply. If a box’s regulator drifts by 1%, every sensor in it shifts by about 0.3 mT, which looks like a distant magnet. Reading the rail lets the firmware remove that.

**Errors in the diagram.** Follow the PDF pin table, not the picture:

- V3 is missing on the ADC, and boxes 7 and 8 both run to V8.
- The data bus is drawn from GP9 to GP15. It should be GP4 to GP15.
- RST, BUSY and CS are on different pins from the PDF.

**If you use the AD7606,** lengthen the read pulse too. The firmware waits about 24 ns, and the datasheet allows up to 37 ns at low logic voltages, so there is no margin.

## Wiring

Each pad’s sensors stay in one mux box, so all of a pad’s readings share one regulator.

![Wiring: up to four muxes share each analogue pin, one enable row at a time](plan_120_wiring.png)

**How up to four muxes share one pin.** Their SIG outputs are joined, and each mux has an enable pin, EN. With EN low a mux is connected; with EN high it cuts itself off. The Pico holds one EN wire low and the other three high, steps S0–S3 through channels 0–15, then moves to the next EN wire.

| Pin | Muxes | Channels available | Signals used |
| --- | --- | --- | --- |
| GP26 | 2 piezo | 32 | 29 piezos |
| GP27 | 4 Hall | 64 | 60 Halls, 4 supply checks |
| GP28 | 4 Hall | 64 | 60 Halls, 4 supply checks |
| **Total** | **10** | **160** | **157** |

The spec ties every EN to ground. Don’t do that here: all the muxes on a pin would be on at once and their signals would mix.

| Box | ADC pin, enable | Pads | Sensors |
| --- | --- | --- | --- |
| 1 | GP27, EN0 | O1, O2 (6 each), C1 (3) | 15 |
| 2 | GP27, EN1 | O3, O4 (6 each), C3 (3) | 15 |
| 3 | GP27, EN2 | O5, O6 (6 each), C5 (3) | 15 |
| 4 | GP27, EN3 | O7, O8 (6 each), C8 (3) | 15 |
| 5 | GP28, EN0 | O9, O10 (6 each), C10 (3) | 15 |
| 6 | GP28, EN1 | O0, O11 (6 each), I0, I1, I2 (1 each) | 15 |
| 7 | GP28, EN2 | C2 (5), C0, C11 (4 each), I3, I4 (1 each) | 15 |
| 8 | GP28, EN3 | C4, C7, C9 (4 each), C6 (3) | 15 |

This replaces the channel map on the [website page](https://proflewis.github.io/deepPan/hall-sensors.html), which used 11 muxes and two shared regulators.

**Ribbon from each mux box to the hub, 10-way:** 1 5 V, 2 GND, 3–6 S0–S3, 7 EN, 8 GND, 9 SIG, 10 GND. Ground on both sides of SIG keeps the address lines from coupling into it.

**Piezo muxes, both on GP26:** P-O (EN0) reads O0–O11 on channels 0–11 and I0–I3 on 12–15. P-C (EN1) reads C0–C11 on channels 0–11 and I4 on 12. The inner pads’ five peak-hold circuits move onto these two cards, so the repo’s third piezo mux isn’t needed.

**Inside each box:**

- 5 V goes to the AMS1117-3.3, which feeds the mux and all 15 sensors.
- Each sensor output goes through 1 kΩ, with 100 nF to ground, into channels C0–C14.
- C15 reads the 3.3 V rail through two 10 kΩ resistors.

**Protection:**

- Add 10 kΩ from each of the four EN wires to the Pico’s 3.3 V. That keeps every mux off until the Pico has started.
- Power all eight boxes together. An unpowered box can drag down the wire it shares and spoil the other three.
- Put 330 Ω in series with S0–S3 and EN at the hub. The Pico may be on USB while the boxes are off.
- Feed the Pico’s VSYS and the XIAO’s 5 V pin through a 1N5817 each, so a USB cable can’t push back into the LiPo Rider.
- On outer pads, ribbon pin 10 from the pad carries the sixth sensor. Cut it from the ground bus at both ends.

**If you choose the AD7606:** keep the PDF’s GP0–GP21 pin table, tie EN to ground in each box, and put the two piezo muxes on GP26 and GP27.

## Battery size

Use one 5000 mAh, 3.7 V cell with a built-in protection circuit, rated for at least 2 A continuous discharge. It covers a full rehearsal and a gig on one charge.

| Load on the 5 V rail | Typical, mA | Maximum, mA |
| --- | --- | --- |
| 120 Hall sensors | 240 | 480 |
| 8 AMS1117 regulators | 40 | 88 |
| AD7606 board, if fitted | 20 | 27 |
| Pico (estimate) | 30 | 50 |
| XIAO radio (estimate) | 10 | 20 |
| **Total** | **340** | **665** |

That is 1.7 W typical and 3.3 W maximum, well inside the LiPo Rider Plus’s 2.4 A limit. The cell itself supplies about 0.55 A typical and 1.2 A at worst, because the boost converter draws more current at the lower battery voltage.

| Cell | Typical use, hours | Every part at maximum, hours |
| --- | --- | --- |
| 2000 mAh | 3.0 | 1.5 |
| 3000 mAh | 4.4 | 2.3 |
| **5000 mAh** | **7.4** | **3.8** |
| 6000 mAh | 8.9 | 4.5 |
| 10000 mAh | 14.8 | 7.6 |

These assume 85% boost efficiency and 80% usable capacity. Both are estimates, so measure the real current on the finished drum. The control box, its amplifier and the sticks’ own batteries are not included.

**Choosing the cell:**

- **Discharge rating:** some 5000 mAh cells are limited to 1.0 A, which is too close to the worst case here.
- **Charge rating:** the LiPo Rider Plus can charge at up to 2 A. Check the cell allows that; smaller cells may not.
- **Protection:** Seeed says the battery needs its own protection circuit.
- **Plug polarity:** check it with a meter before connecting. JST plugs aren’t wired consistently between sellers.
- **Size:** common 5000 mAh packs are about 67 × 55 × 10 mm, 80 × 50 × 10 mm or 90 × 60 × 6 mm. Measure yours before printing the box.

**Fuse:** put a 3 A fuse in the battery’s positive lead, in an extension lead so the battery’s own wires are never cut. Charging can draw 2 A through it, so a 2 A fuse would be marginal. Charge only while you’re there, and off the drum.

## 3D-printed boxes

There are two designs: one mux box, printed eight times, and one power box. Both are in [`hardware/print/hall_boxes/`](../hardware/print/hall_boxes/).

![Mux boxes and power box](../hardware/renders/hall_boxes.png)

|  | Mux box (×8) | Power box |
| --- | --- | --- |
| Outside, with ears | 67 × 57 × 27 mm | about 167 × 68 × 19 mm |
| Holds | 46 mm filter card, mux board, AMS1117 | Cell up to 85 × 60 × 11 mm, fuse, LiPo Rider Plus |
| Wires in | 16 numbered slots, one per channel | USB-C at the front |
| Wires out | 10-way ribbon at the back | 5 V lead at the side, with a cable-tie block |
| Fixing | Same 59.2 mm holes as the repo’s sleds | Two M3 ears |

- **Printing:** all nine boxes should print without supports on the P1S and need about 265 g of filament.
- **Battery bay:** it has smooth walls, 3 mm spare thickness for foam and swelling, and no lid screw within 4.4 mm.

**They fit in the drum.** The repo’s 3D model has ten places on the bottom plate, each sized for the repo’s “mux sled”, an open printed tray holding one mux board. Eight mux boxes and two piezo trays fill all ten.

| Item | Height needed | Smallest gap to the bowl |
| --- | --- | --- |
| Mux box, with screw heads | 27.8 mm | 44.9 mm |
| Power box on 5 mm standoffs | 25 mm | 50.3 mm |

That leaves about 17 mm over the mux boxes for ribbons. The power box would sit on the fixed part of the bottom plate, opposite the control box.

**Better still, keep the power box outside the drum,** on the stand. The control lead already has two 5 V wires and two grounds. That makes charging easy, keeps the vents clear and takes the battery’s weight off the hooks.

**Measure before printing.** The LiPo Rider’s hole and connector positions were scaled from a product photo, and the fuse holder and regulator sizes are guesses.

**Open safety points on the power box:**

- [ ] **Material:** PLA softens near 55 °C and burns. Use a flame-retardant filament with a V-0 rating for the power box. PETG copes better with heat but still burns.
- [ ] **Vents:** the floor vents are blocked when the box is screwed flat. Add 5 mm standoffs under the ears.
- [ ] **Charging:** take the box off the drum to charge it. Measure the cell and charger temperature on the first full charge.
- [ ] **Have someone qualified check it** before use. Nothing has been built or tested.

## Build order

1. **Settle the ADC question.** Join the SIG pins of two muxes to GP27, with EN on GP14 and GP15 and one sensor on each. Hold a magnet near only one of them. Noise should be near 0.05 mT, and the far sensor shouldn’t move.
2. **Build mux box 1** and test it with pads O1, O2 and C1.
3. **Print and load the power box.** Check polarity and the 5 V output before connecting anything.
4. **Measure the current** with one box running, then recalculate the runtime.
5. **Add the piezo muxes** and the 1 ms hit decision.
6. **Build boxes 2 to 8,** testing each one before wiring the next.
7. **Add the radio link** last, once hits are right over USB.

**Parts for the Hall system:**

| Part | Quantity |
| --- | --- |
| CD74HC4067 breakouts | 8 Hall + 2 piezo (3 already in hand) |
| AMS1117-3.3 modules | 8 |
| 1 kΩ resistors | 120 |
| 100 nF capacitors | 240, plus 1 per mux |
| 10 kΩ resistors | 20 |
| 330 Ω resistors | 8 |
| 1N5817 diodes | 2 |
| 5000 mAh cell, 2 A or more, protected | 1 |
| LiPo Rider Plus | 1 |
| 3 A inline fuse and holder, in a JST-PH extension lead | 1 |

**Still to check:**

- [ ] Nothing here has run on hardware with more than a few sensors.
- [ ] Firmware for this box map isn’t written. The existing 120-sensor patch assumes two shared regulators.
- [ ] The sound board’s program knows only 3 pads and listens at 115,200 baud. It needs all 29 notes, and the same speed as the Pico 2’s 1,000,000 baud.
- [ ] All 120 sensors are used, so there are no spares. Consider ordering 5 more.
- [ ] The heights and positions come from the 3D model. Check them against the printed bowl before drilling.

## Sources

- 120-Sensor Wireless Drum Specification (PDF) and its system diagram (not in this repo)
- [deepPan repo, HALL.md](HALL.md)
- [DRV5055 datasheet](https://www.ti.com/lit/ds/symlink/drv5055.pdf): sensor current and sensitivity
- [AD7606 datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/ad7606_7606-6_7606-4.pdf): input filter, timing and supply current
- [LiPo Rider Plus](https://wiki.seeedstudio.com/Lipo-Rider-Plus/): output, charging and protection
- [AMS1117 datasheet](https://files.elektroda.pl/1099353,ds1117.html): regulator current
- [5000 mAh cell, 1.0 A limit](https://www.solarbotics.com/product/lithium-polymer-lipo-cell-5000mah-3-7v/) and [67 × 55 × 10 mm cell](https://www.electrokit.com/en/battery-lipo-3.7v-5000mah-jst-ph)

* [Teensy 4.1 at The Pi Hut](https://thepihut.com/products/teensy-4-1-no-ethernet): price and analogue pins
* [ADS7953](https://www.ti.com/product/ADS7953) and [its price at RS](https://uk.rs-online.com/web/p/general-purpose-adcs/7093236/)
