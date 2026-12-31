# Stand-alone 3-pad player (no computer)

![wiring](wiring_box.png)

| Part | Job | Program |
| --- | --- | --- |
| Stick XIAO | feels each hit, sends it over Bluetooth | `tenor_stick_midi` (unchanged) |
| Spare XIAO nRF52840 | hears the stick, reads the 3 Hall sensors, picks the pad | `../../firmware/xiao_hub` |
| Pico H + Pico-Audio on the SEENGREAT expansion board | plays C, F or G on the speakers | `../../firmware/p2_audio` |

The sensors can't go on the Pico H: the Pico-Audio uses all three of its analogue pins (GP26-28).

**State, 29 Dec 2026 (on hardware):**

- 22 Dec: stick to XIAO over Bluetooth, XIAO to sound box over the D6 wire, and chords on the speakers all worked with no computer.
- 29 Dec: the XIAO's pins are soldered, and **two soldered-up sensors work** (D0 and D1, about 1.6 V at rest). Played through the Mac with `python hub_play.py` (sensor 1 = C4, 2 = G4): 83 of 87 stick hits sounded. Not yet heard through the sound box with these sensors.
- Both sensors' voltages sometimes dip or drop out together: suspect the shared + wire (must be in 3V3, firmly).
- **Next:** sensor 3 the same way (`solder_sensor.png`: join everything with the same letter), data to D2, 1 k resistor. Sensor 2 seems to have 10 k, which still works.
- The XIAO tests each sensor pin at power-up and ignores empty ones, so restart it after adding a sensor. Send `c` over USB (VCC wire off) to check them.
- Easy mistake: a wire one row too low (D1 for D0, D10 for 3V3). See `xiao_pinout.png`. D10 also gives 3.3 V, but only enough for one sensor.
- The XIAO froze at start-up on 29 Dec when Bluetooth started before USB had settled; it now waits (6 of 6 restarts fine). It also dropped off USB several times, which may be the same fault or a loose contact. A double-tap on RST brings up its loader.
- Only one speaker was heard; cause not found (`b` plays left, right, left, right).
- The Pico-Audio is the original version (20-pin DAC, so PCM5101A). Rev2.1 support has not been heard on a real board.
- The Mac holds the stick if it is paired: forget TenorStick-L in the Mac's Bluetooth settings.

## Step 1: the sound box on its own

1. Stack: expansion board, Pico-Audio, Pico H, all USB ends together. Speakers in the Pico-Audio. Volume screw low.
2. On the expansion board take the caps off **MIC** and **BUZZER**, and leave the SD slot empty.
3. Power it from the Pico H's own micro-USB and flash `p2_audio` (board "Raspberry Pi Pico").
4. It beeps at power-up: **once** on version 1 (original, PCM5101A), **twice** on version 2 (Rev2.1, CS4344). Silent? Send the other number over USB serial; it remembers.
5. K1 (GP20) switches chords / single notes; K2 (GP21) steps the volume. The screw on the Pico-Audio is the real volume control.
6. USB serial commands: `t` three chords, `l` steady tone, `d` signals on the audio pins, `w` is a wire connected to GP0/GP1, `p` pattern mode (every hit plays the next of C F G G), `?` settings.

## Step 2: play it now, through the Mac

With the Pico 2 rig and the Pico H both on USB: `python stick1_ble.py --box`. The Mac passes the hits on, the box makes the sound.

With no sensors at all: `python stick1_box.py` (the XIAO off) plays C F G G, one chord per hit.

`p2_stick1` can also sit between the XIAO and the box, reading the sensors itself (hits in on GP1, out on GP0). It compiles but has not been run that way.

## Step 3: swap the Mac and Pico 2 for a spare XIAO

| XIAO | Goes to |
| --- | --- |
| D0, D1, D2 | sensors 1, 2, 3 (after the 1 k; 104 from each pin to GND) |
| 3V3, GND | the sensors' + and - rails. **Never 5 V on the sensors** |
| (at each sensor) | a second 104 between its left and middle legs, close to the sensor |
| D6 (TX) | GP0 on the GP0/GP1 connector (GP1 works too) |
| GND | GND on that connector |
| 5V | VCC on that connector, with the red jumper on the **5V** side |

- Read the connector's printed labels: the wire colours of ready-made leads vary.
- The XIAO's light: slow red blink = looking for the stick. A hit flashes red, green or blue for sensor 1, 2 or 3, and white if no sensor saw the magnet (silent). The stick's own light flashes blue on every hit.
- When the XIAO is on USB (to flash or watch it), unplug its 5V wire, so two supplies aren't joined.
- The stick talks to one listener at a time. Stop `stick1_ble.py`, and turn the Mac's Bluetooth off if the XIAO's red light stays on.

## Battery

From SEENGREAT's Rev 2.1 schematic (this board's printing differs in places, so check with a meter):

- The 3.7V BAT socket (PH 2.0) charges from the board's **USB-C** and is boosted to about 5 V for the Pico, speakers and connectors. No diode needed.
- **It charges at about 400 mA, so use a cell of 500 mAh or more.** Too much for the stick's 100 mAh cell (4C); the 150 mAh E-flites would be at 2.7C, close to their 3C limit.
- Check the plug's + and - against the board's printing before plugging in; many LiPo leads are the other way round.
