# Stick butt-end housing v6 (owner's 3-part spec, 6 Dec 2026)

A round housing on the butt end of a 12.7 mm tenor stick. The 500839 LiPo (4.8 x 7.6 x 38.8 mm)
lives inside a 9.5 x 65 mm bore drilled in the wood; the housing holds a XIAO nRF52840 Sense
sanded to 16.5 mm wide, an SS-12D00G3 slide switch, and a TPU cap with a USB-C dust plug.

| Part | Material | Print | Time, mass |
| --- | --- | --- | --- |
| 1 cradle + rear bulkhead + stepped tenon | PLA / PETG | standing on its rear face | 36 min, 4.0 g |
| 2 top cover | PLA / PETG | standing on its rear edge | (same plate as 1) |
| 3 end cap + tether strap + ring | TPU 95A | rim down, strap and ring flat | 14 min, 1.4 g |

No supports. Bambu projects: `stage2_mockup/hardware/print/housing_v6/housing_v6_PLA.3mf` and
`housing_v6_TPU.3mf`. Source: `butt_housing.scad` (`part = "part1"`, ...); `make_housing.sh`
rebuilds the STLs and previews. `housing_sections.png`: section along the axis and two across.

## Changes from the spec (each forced by the numbers)

- **OD 18.6 mm, not 16.5.** A 16.65 mm PCB pocket can't sit inside a 16.5 mm cylinder: no wall,
  no room for the 0.8 mm rails. 18.6 leaves 0.9 mm beside the board's edges; with 0.5 mm tape
  the grip is ~19.6 mm. `OD` is the first parameter if you'd rather trade wall for diameter.
- **"X = -2.3 / +4.7" read as offsets across the board's thickness.** USB-C centre 2.3 mm above
  the axis (board top face at 0.7 mm); switch 4.7 mm below, in the cavity under the board
  where its pins and the BAT wires are. Sideways offsets would push the board out of the round.
- **No side snap grooves.** With 0.9 mm walls a 0.5 mm groove leaves 0.4 mm. The cover's front
  end hooks under a 45 deg lip on the shoulder; the TPU tether ring and the grip tape clamp
  its rear end.
- **Tether groove 0.3 mm deep, not 1.0.** Deeper cut through the wall by the board's corners and
  left single-line walls the slicer rejected. The ring sits 0.5 mm proud, under the tape.
- **No 3.2 mm switch pocket in the cap.** 4.7 mm off-axis it broke through the dome; the cap's
  4.5 mm hollow already clears the toggle (2.2 mm proud) by 0.8 mm.
- **USB-C plug tongue 4.5 mm long (spec 4.0)**, so it starts at the cap's rim and the cap prints
  rim down without support. It enters the socket 1.5 mm.
- Front ends of the board pocket, the under-board cavity and the cover's hollow taper at 45 deg
  into the 5.5 mm wire bore, so nothing has a flat roof when printed upright.

## Build

1. Drill the stick's butt end 9.5 mm x 65 mm, on the axis (drill press or a guide block).
2. Wire: battery leads out of the bore, up the 5.5 mm bore in the tenon, to BAT+ (through the
   switch) and BAT- under the board's USB-C end. Switch pins point into the cavity under the board.
3. Battery into the bore; epoxy the tenon into the bore mouth (the shoulder sits on the stick's end).
4. Switch into its recess on the inside of the bulkhead (toggle through the slot); board onto the
   rails, USB-C into its opening (flush with the rear face).
5. Cover on: front end under the shoulder lip, then drop it on.
6. TPU ring over the rear end into its groove, cap onto the spigot; grip tape over the lot,
   starting over the ring.

Check fits on a test print before epoxying: snap and plug fits depend on the printer.

## Switch (6 Dec, from the owner's photo)
The SS-12D00G3 in hand looks ~8.5 x 3.6 mm, bigger than the brief's 6.7 x 2.7. It now lies
across the stick in the rear bulkhead (long side across, knob sliding sideways through a
4.6 x 2.1 slot), 4.7 mm below the axis: room for a body up to ~10 x 4.5 mm. Measure it and set
`SW_BODY` in `butt_housing.scad`. Both versions use this.

## Version B: E-flite 150 mAh on a half-lap
`housing_part1B.stl` (cradle + sleeve) and `housing_part2B.stl` (cover), both printed split face
down; same TPU cap (`housing_part3.stl`). Bambu: `stage2_mockup/hardware/print/housing_v6B/`
(PLA 38 min, 10.4 g; TPU 14 min). Pod 90 mm from the cap tip (A: 40 mm).

1. Cut the stick's end to a flat 0.5 mm below centre (remove 6.85 mm of the 12.7), 44 mm long.
2. Battery on the flat, its black plug block toward the board; the pigtail plug sits in the
   chamber in front of it, wires down under the board to the switch and BAT pads.
3. Stick into part 1B (the collar fits the round stick beyond the flat), board on its rails,
   switch in its recess, then part 2B with 4 pins of 1.75 mm filament (~4.4 mm long).
4. Tether ring, cap, grip tape over the lot.

Measure the pack (with its block) and the plug: `BAT_B` and `PLUG_L` in the .scad. Checked:
no clashes, battery 0.2 mm clear, slices without supports.
