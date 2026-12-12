# Stick butt-end housing v6 (owner's 3-part spec, 6 Dec 2026)

A round housing on the butt end of a 12.7 mm tenor stick. The 500839 LiPo (4.8 x 7.6 x 38.8 mm)
lives inside a 9.5 x 65 mm bore drilled in the wood; the housing holds a XIAO nRF52840 Sense
sanded to 16.5 mm wide, an SS-12D00G3 slide switch, and a flat PLA end cap held on by magnets, tethered by a TPU strap.

| Part | Material | Print | Time, mass |
| --- | --- | --- | --- |
| 1 cradle + rear bulkhead + stepped tenon | PLA / PETG | standing on its rear face | 36 min, 4.0 g |
| 2 top cover | PLA / PETG | standing on its rear edge | (same plate as 1) |
| 3 end cap, magnetic (v7) | PLA | flat end down (same plate as 1 and 2) | 1.4 g |
| 4 tether: housing ring + strap + cap ring | TPU 95A | flat | 9 min, 0.4 g |

**11 Dec: USB-C dust plug removed from the cap** (`PLUG = false`). The tongue inside part 3 stood
proud of the rim and stopped the cap going on over part 2 with the USB-C in. The cap is now a plain
hollow dome (1916 mm3, was 2053). Parts 1-3 on one plate with ironing on top surfaces:
`stage2_mockup/hardware/print/housing_v6/housing_v6_parts1-3_PLA.3mf`.

**12 Dec: v7, magnetic flat cap; the cover hooks in at the front.** The snap cap was too tight to
take on and off, and too rounded; the push-fit pins didn't hold the cover. `housing_v7_views.png`.
- **Cap (part 3):** like the end of the drumstick: flat end, 2 mm rounded edge (45 deg chamfer
  where it meets the end face, so it prints end down), 5.9 mm long (was 14.5). Its face sits flat on
  the rear face and covers the USB-C; a loose skirt (0.15 mm, no snap: `CAP_FIT`) goes over the
  spigot. A pocket clears the switch knob, so it goes on one way only.
- **Cap magnets:** 8 x 2 x 1 mm discs in 2.15 x 1.1 mm pockets, a drop of superglue each: 2 in part 1's
  rear face beside the switch (x = +-6, y = -2.5), 2 in the cover's above the USB-C (x = +-2.25,
  y = 5.95), 4 in the cap's face to match. **All housing magnets the same pole out, all cap magnets
  the opposite pole out**, or they repel.
- **Joint magnets (12 Dec, owner's idea):** one more pair across the 45 deg joint, on the centre line
  (x = 0, z = 27.8), square to the face, between the two pins: it pulls the cover down onto part 1.
  The cover is only ~2.7 mm thick there, so a small boss inside it (0.6 mm round the pocket, a 45 deg
  chin down to the cover wall so it prints, 0.3 mm clear of the wire bore) backs its magnet. Both
  pockets have >= 0.6 mm of plastic all round. Glue this pair so they attract each other (opposite
  faces out). 10 magnets in all. Section: `housing_v7_joint_magnets.png`.
- **Cover to part 1:** two 1.6 mm round pins on the cover's 45 deg face, square to it (x = +-3.75,
  z = 27.6), go 1.5 mm into part 1 (0.1 mm clearance: `SP_CL`). The cover goes on **diagonally,
  down and forward**, and can't then lift straight off. The cap's face stops it sliding back and
  the skirt holds both halves at the rear: with the cap on, the cover is locked at both ends. The
  11 Dec diamond pins and rear keys are gone.
- **Tether (part 4):** the cap ring is 1.4 mm wide for the cap's 1.6 mm groove (was 1.8).
- Checked: all parts watertight, no floating regions, no overhang past 45 deg (bar the magnet
  pockets' 2.15 mm roofs), no overlaps, the cover's diagonal path clear. STLs built with
  manifold3d; the same design is in the .scad (`pins()`, `pin_holes()`, `mag_pockets()`,
  `cap_world()`), not yet rendered in OpenSCAD.
- **Version B (1B/2B) has no magnet pockets yet**: the v7 cap only sits loose on it.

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
  hollow already clears the toggle (2.2 mm proud) by 0.9 mm.
- **USB-C plug tongue runs from the hollow's top to the rim**, so the cap prints rim down
  without support. It enters the socket 1.5 mm.
- **Cap in PLA, tether in TPU (6 Dec, owner's call).** The cap is rigid; only the tether flexes.
  (The cap details below are the 6 Dec snap cap, replaced by the v7 magnetic cap on 12 Dec.)
  - **Inside:** no flat roof. Straight-sided to 3 mm, then a 45 deg cone to a 6 mm top (cut to
    ~4 mm by the plug); the skirt's ledge is a 45 deg chamfer. Thinnest wall 1.0 mm (at the groove).
  - **Fit:** the skirt clicks over the spigot with a 0.2 mm 45 deg bead into the spigot's groove,
    0.1 mm interference (`CAP_BEAD`, `CAP_FIT`): about 1.2 % stretch of the 0.75 mm skirt, inside
    PLA's elastic range. Print the cap first and adjust `CAP_FIT` if it's too tight or loose.
  - **Plug:** 8.1 x 2.3 mm (`TONGUE`), slimmer than the socket's 8.34 x 2.56, since PLA can't squash.
  - **Tether:** the cap is 4.5 mm longer (14.5 mm) for a 2 mm groove with 45 deg sides,
    3.6 mm behind the rim (nearer the rim the skirt is only 0.75 mm thick). Part 4 is a ring for
    the housing's groove and a ring for the cap's, joined by the 28 mm strap.
  - `housing_part3.stl` and `housing_part4.stl` were built with manifold3d from the same numbers
    (no OpenSCAD on the Intel Mac); re-run `make_housing.sh` where OpenSCAD is installed.
- Front ends of the board pocket, the under-board cavity and the cover's hollow taper at 45 deg
  into the 5.5 mm wire bore, so nothing has a flat roof when printed upright.

## Build

1. Drill the stick's butt end 9.5 mm x 65 mm, on the axis (drill press or a guide block).
2. Wire: battery leads out of the bore, up the 5.5 mm bore in the tenon, to BAT+ (through the
   switch) and BAT- under the board's USB-C end. Switch pins point into the cavity under the board.
3. Battery into the bore; epoxy the tenon into the bore mouth (the shoulder sits on the stick's end).
4. Switch into its recess on the inside of the bulkhead (toggle through the slot); board onto the
   rails, USB-C into its opening (flush with the rear face).
5. Magnets in (glue, poles as above; 10 in all). Cover on diagonally: down and forward, so its two front pins
   go into part 1's shoulder.
6. Tether's small ring into the cap's groove, its big ring over the rear end into the housing's
   groove; cap on (knob pocket over the switch): the magnets pull it home. Grip tape over the lot,
   starting over the big ring.

Check fits on a test print before epoxying: snap and plug fits depend on the printer.

## Switch (6 Dec, from the owner's photo)
The SS-12D00G3 in hand looks ~8.5 x 3.6 mm, bigger than the brief's 6.7 x 2.7. It now lies
across the stick in the rear bulkhead (long side across, knob sliding sideways through a
4.6 x 2.1 slot), 4.7 mm below the axis: room for a body up to ~10 x 4.5 mm. Measure it and set
`SW_BODY` in `butt_housing.scad`. Both versions use this.

## Version B: E-flite 150 mAh on a half-lap
`housing_part1B.stl` (cradle + sleeve) and `housing_part2B.stl` (cover), both printed split face
down; same cap and tether (`housing_part3.stl`, `housing_part4.stl`). Bambu: `stage2_mockup/hardware/print/housing_v6B/`
(PLA with the cap 45 min, 12.5 g; TPU tether 9 min). Pod 90 mm from the cap tip (A: 40 mm).

1. Cut the stick's end to a flat 0.5 mm below centre (remove 6.85 mm of the 12.7), 44 mm long.
2. Battery on the flat, its black plug block toward the board; the pigtail plug sits in the
   chamber in front of it, wires down under the board to the switch and BAT pads.
3. Stick into part 1B (the collar fits the round stick beyond the flat), board on its rails,
   switch in its recess, then part 2B with 4 pins of 1.75 mm filament (~4.4 mm long).
4. Tether ring, cap, grip tape over the lot.

Measure the pack (with its block) and the plug: `BAT_B` and `PLUG_L` in the .scad. Checked:
no clashes, battery 0.2 mm clear, slices without supports.

## Full-width XIAO (6 Dec, after the first 1B/2B print)
The board is no longer sanded: `PCB_W` = 17.8, pocket 18.0 (measure and adjust `PCB_W`). Its
edges come within ~0.4 mm of the 18.6 mm OD, so the walls beside them are cut away
(`board_windows`): the board sits on 0.8 mm+ ledges in part 1/1B, the cover presses on its top
edges, the USB-C in its opening locates it sideways, and the gold edge pads show flush under
the grip tape (a strip of Kapton over them first). Also check `PCB_T` (1.6 assumed): the USB-C
centre sets the board's height.
