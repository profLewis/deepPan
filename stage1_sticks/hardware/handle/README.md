# Stick handle v5: clamshell paddle-oval handle (owner's handoff plan, 6 Dec 2026)

A 2-piece printed handle on the butt end of a 12.7 mm tenor stick, holding the XIAO nRF52840
Sense (USB-C and LEDs at the rear end) and a 1S LiPo, joined to the stick by a turned tenon.
The earlier round cap (v4, half-lap) is kept in `../v4/`.

| Build | Battery | Handle | Print (PLA, 0.12 mm) |
| --- | --- | --- | --- |
| A | 401230, 30 x 12 x 4 mm, PCM-protected, 1.25 mm plug | 20.8 x 10.4 x 82 mm | 40 min, 10.5 g |
| B | E-flite EFLB1501S45 150 mAh, 42.5 x 12.2 x 5.5 mm, unprotected | 20.8 x 11.4 x 96 mm | 45 min, 12.9 g |

Files: `pan_stick_handle.scad` (both builds: set `build = "A"` or `"B"`), `make_handle.sh` (all
STLs and previews), `handle_{A,B}_{bottom,top}.stl`; Bambu projects
`stage2_mockup/hardware/print/handle_{A,B}/handle_{A,B}_PLA.3mf`. Firmware:
`stage1_sticks/firmware/tenor_pan_stick/`.

## Build

1. **Stick:** turn or sand the butt end to a 9.5 mm x 16 mm tenon (a 3/8" tenon cutter in a
   drill does it), leaving the 1.6 mm shoulder.
2. **Print** both halves split face down (as in the 3MF), no supports.
3. **Wiring, 2 joints:** a 1.25 mm 2-pin female pigtail, trimmed to ~30 mm: red to BAT+, black
   to BAT- on the XIAO's underside. Check polarity against the battery's plug with a meter
   before connecting (swap the crimps in the housing if reversed).
4. **Pins:** 8 offcuts of 1.75 mm filament, ~4.4 mm long, in the holes on the split faces.
5. **Assemble:** XIAO in its cavity (USB-C into the rear opening), plug the battery, battery in its
   cavity; close the halves with E6000 or medium CA (so it can be prised open later). Epoxy the
   tenon into the socket.
6. **Light pipes:** fill the two 1.5 mm holes beside the USB-C with clear 1.75 mm filament or UV resin.

Build B's cell has no protection: the firmware reports its voltage over the BLE Battery Service;
stop at 3.3 V, and unplug it for storage.

## Changes from the plan's OpenSCAD

- The first pair of alignment pins (x = +-8.2, z = 8) was inside the XIAO cavity (half-width 9.05)
  and would have hit the PCB; beside the board the wall at the split is only ~1.3 mm. That pair is
  now in the solid rear wall (x = +-7.7, z = 1.3).
- The plan's body started 1.5 mm in from the rear, so the USB-C boot recess (1.4 mm deep) cut into
  air and the rear wall was 1.1 mm. The rear end is now filled: 2.6 mm wall, real recess.
- Printed pins on one half forced that half to print rounded face down (supports). Both halves
  now have holes and take filament pins, and both print split face down, flat.
- The LED holes (y = 1.4) cut the wall above the USB-C opening into a floating strip (Bambu
  flagged it). They are at y = 2.6, just above the opening; the filled light pipes still glow.
