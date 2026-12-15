# Stick handle v13 (15 Dec 2026): v12 + one M3 screw at the USB end

The v12 cover was loose at the USB end (only the cap and magnets held it there). v13 adds ONE
**M3 countersunk screw into an M3 x 4 x 5 mm brass heat-set insert**, straight down the middle
between the board and the battery (source `housing_v13.py`):

* Press the insert (soldering iron) into part 1's post from the joint face: 4.1 mm hole, 5 mm deep.
* Screw **M3 x 10 countersunk** (tip ends at the insert's bottom; M3 x 12 also fits, 2 mm into the
  clearance hole below). Head 1 mm below the cover's surface, under the tape.
* The battery leads pass either side of the post (134 mm2 free there), above a web across part 1's
  floor that ties the post to the side walls (without it Bambu flagged the post as a floating
  cantilever when printed front-end down).
* The wire chamber is 7.35 mm (was 3.0), so the handle is **84.4 mm** (+4.4). Everything from the
  stick's end forward keeps its place relative to the stick: `lap_jig.stl` and `pins_v12.stl` fit.
* Otherwise as v12: no switch, 3 x 1 magnets in part 1 / 2 x 1 in the cover, board stops, printed
  front-end down on `print_base.with_ring_base`.

![v13 views](housing_v13_views.png)

![v13 sections](housing_v13_sections.png)

Print: `housing_v13_part1_print.stl`, `housing_v13_part2_print.stl`, `housing_v13_part3.stl` (PLA),
`housing_v13_part4.stl` (TPU). Bambu: `stage2_mockup/hardware/print/housing_v13/` (PLA plate about
2 h, 10.6 g, no supports, Textured PEI, bed 65 C first layer then 55 C). Pins: `pins_v12.stl`
(`stage2_mockup/hardware/print/pins_v12/`), flat side down.

# v12 (superseded by v13): no switch, 3 mm magnets, board stops, printed front-end down

v11 with the owner's changes after its test prints (source `housing_v12.py`; pins, half-lap and
`lap_jig.stl` unchanged, so `lap_tools.py` still matches):

* **No switch** (battery wired straight to the board): no switch recess or slot in the rear face,
  no knob pocket in the cap. Part 1's rear face now takes **3 x 1 mm magnets** (3.3 mm holes at
  x = +-3.7, y = -3.3, 0.7 mm wall); the cover's face beside the USB-C still only takes **2 x 1 mm**
  (2.4 mm holes). The cap has the matching holes.
* **Board stops:** a block at each front corner of the board pocket (part 1), 0.1 mm in front of
  the board, bearing on its front edge for |x| 6.6-8.9, so pushing the USB plug in can't push the
  board forward. The middle stays clear for the battery leads.
* **Printed the other way up:** each half stands on its round front end, rear face on top (top
  surfaces print cleanly; the rear faces came out poorly on the v11 raft). The collar's tip is
  0.85 mm thick (was 0.45) to stand on. Base (`print_base.with_ring_base`): raft 5 mm wider than the
  end, a seat following the end one empty layer below it, and 9 domed snap-off posts whose tips are
  fused into it. Overhangs re-pointed for -z up: lugs' and notches' 45 deg ends mirrored, pin holes
  teardrops, the cavity under the board and the bay's ceiling at the shoulder ramp at 45 deg. The
  one flat ceiling left is inside the cover over the board (a 14 mm bridge above the USB socket).

![v12 print base and board stops](housing_v12_print_and_stops.png)

![v12 sections](housing_v12_sections.png)

| Part | File | Material | Print |
| --- | --- | --- | --- |
| 1 cradle | `housing_v12_part1_print.stl` (`housing_v12_part1.stl` without the base) | PLA | front end down, on its base |
| 2 cover | `housing_v12_part2_print.stl` | PLA | front end down, on its base |
| 3 cap | `housing_v12_part3.stl` | PLA | flat end down |
| 4 tether | `housing_v12_part4.stl` | TPU 95A | flat |

Bambu: `stage2_mockup/hardware/print/housing_v12/housing_v12_PLA.3mf` (about 2 h, 10 g, no supports,
no brim) and `housing_v12_TPU.3mf`; rebuild with `python make_bambu.py housing_v12`. Snap or cut
the posts off the collar's end and sand the nubs. Magnets: 2 x 3x1 in part 1 and the cap's lower
pair, 2 x 2x1 in the cover and the cap's upper pair; check polarity so the cap pulls on.

# v11 (superseded by v12): v10's oval handle, held by two 3 mm metal cross pins

**Owner, 15 Dec:** not keen on the TPU bands; a pin into the wood at the front; the small
printed pins (v7) didn't print well. Source `housing_v11.py`; tools `lap_tools.py`.

**Why cross pins:** a pin square to the joint (straight down through the cover) can't stop the
cover lifting: it lifts along the pin, held only by friction (why the v7 pins never held). Both
pins here run **across** the handle, parallel to the joint, through plastic and wood, so lifting
would have to shear them.

![v11 views](housing_v11_views.png)

![v11 sections](housing_v11_sections.png)

- **Rear pin:** 3 mm, 17.7 mm long, across part 1's side walls and the half-lapped wood under the
  battery (6.5 mm from the stick's end, 3.0 mm below the axis). Fixes part 1 to the stick.
- **Front pin:** 3 mm, 18.5 mm long, across the cover and the full-round stick (43.3 mm from the
  stick's end, 1.5 mm above the axis). The cover has a lug each side reaching down past the joint
  there (8 mm long, to 1.5 mm below the axis), so the pin has plastic all round. Fixes the cover
  to the stick.
- **Rear end:** the cap's skirt clamps both halves, as before.
- Each pin bears in 2.8-3.4 mm of plastic each side; 1.0 mm of wood between the rear pin and the
  flat, 3.35 mm over the front pin. Holes 3.1 mm in the plastic, 3.0 mm in the wood.
- **Pins:** 3 mm steel dowel pins (e.g. 3 x 18) or 3 mm rod cut flush; an M3 bolt + nyloc nut works
  too. Push them out with a punch to open it. No printed pins, no bands, no glue.
- The cover now covers the collar's top and drops straight down (checked clear over 10 mm); the
  collar's oval is 6 mm (was 3). Battery bay, wire chamber, board, cap, tether, magnets: as v10.
  80.0 mm overall + the 4.5 mm cap. `BATT` still assumed 13.0 x 4.8 x 38.8: measure and edit.
- Checked: each part one watertight piece; no overlaps between the parts, stick, battery and board.
  Not yet printed.

| Part | File | Material | Print |
| --- | --- | --- | --- |
| 1 cradle, lower shell | `housing_v11_part1.stl` | PLA | standing on its rear face |
| 2 cover with lugs | `housing_v11_part2.stl` | PLA | standing on its rear face |
| 3 magnetic cap | `housing_v11_part3.stl` | PLA | flat end down |
| 4 tether | `housing_v11_part4.stl` | TPU 95A | flat |
| lap jig | `lap_jig.stl` | PLA | on its base |

After the first print (15 Dec): brim welded on, the flared first layer stopped the cap going over
the spigot, and the 2.15 mm magnet holes closed up. Now: 2 x 1 mm magnets in 2.4 mm holes with a
lead-in (3 mm magnets don't fit beside the USB-C and switch: under 0.35 mm wall), 0.4 mm chamfer on
the spigot's bed edge, cap clearance 0.25 (was 0.15); slicer: outer brim with a 0.3 mm gap,
elephant-foot compensation 0.25, bed 65 C first layer then 55 C.
Printing base (owner, 15 Dec: the brim gripped too hard): parts 1 and 2 print from
`housing_v11_part1_print.stl` / `_part2_print.stl`, lifted 2.02 mm onto their own raft (4 mm wider
than the face), single-line ribs ending one empty 0.12 mm layer below the real face, and snap-off round
1.0 mm posts with domed tops (14 on part 1, 9 on the cover), fused only by the dome's tip (~0.7 mm spot) (`print_base.py`, picture `print_base_v11.png`). No slicer brim.
Snap or cut the posts, sand the nubs. The real face never touches the bed, so no elephant foot.

Second print: the cover's lugs jammed in part 1's notches (zero clearance, flat ends sagging
when printed standing). Now 0.2 mm clearance and 45 deg ends on lug and notch roof.

Bambu projects (P1S 0.4, no supports, sliced as a check): `stage2_mockup/hardware/print/housing_v11/`
`housing_v11_PLA.3mf` (parts 1-3, 0.12 mm, about 1 h 52 min, 9 g), `housing_v11_PLA_lap_jig.3mf` and `housing_v11_TPU.3mf`
(tether, 9 min). Rebuild with `python make_bambu.py housing_v11` from `stage2_mockup/hardware/`.

### Build (v11)
1. Stick in `lap_jig`, end against the stop. Saw the shoulder down along the fence to the jig's
   top, saw the half off, sand flush with the jig's top.
2. Jig on its side on the drill press: 3 mm bit through both cross guides, right through the stick.
3. Magnets (as v8) and switch into part 1; stick into part 1; **rear pin** through part 1 and
   the stick.
4. Wire (as v7); board onto its ledges; battery (foam strip on top) onto the flat.
5. Cover straight down, lugs beside the stick; **front pin** through the lugs and the stick.
   Tether, cap. Grip tape over the lot.

---

# v10 (superseded by v11): same handle, TPU bands

# Stick handle v10 (14 Dec 2026): oval handle over board and battery, half-lapped stick, banded cover

**Owner, 14 Dec:** rather than a slit, cut half the stick away for the battery (as version B);
run the oval shape on to the end of the battery compartment as a handle (taped over); battery
and board firmly held; a few pins into the wood; close the upper shell to the lower firmly with
suitable parts, not pins. Source `housing_v10.py` (oval, cap, tether, magnets, bulkhead, switch
imported from `housing_v8.py`); tools `lap_tools.py`.

![v10 views](housing_v10_views.png)

![v10 sections](housing_v10_sections.png)

- **Handle:** oval 18.6 x 15.0 from the rear face to 3 mm past the battery (69 mm), then a collar
  tapering onto the round stick; 77.0 mm overall + the 4.5 mm cap.
- **Stick:** half-lapped to a flat 0.5 mm below its axis (6.85 mm of the 12.7 cut away), 40.3 mm
  long. Its end face sits 3 mm in front of the board: a wire chamber where the leads drop from the
  battery's end to the switch and BAT pads under the board. It goes into part 1 through the
  collar from the front; the flat stops it turning.
- **Stick to part 1:** 2 pins of 1.75 mm filament (6.8 mm long), up through part 1's floor and the
  wood to the flat, 6.0 and 34.3 mm from the stick's end. The battery sits over them.
- **Battery firmly held:** bay = battery + 0.2 mm a side, 1 mm at the front, 0.4 mm over it for a
  strip of foam tape so the cover presses it down. `BATT` **assumed 13.0 x 4.8 x 38.8: measure
  and edit** (everything follows from it). **Board:** on part 1's ledges, the cover's split face
  on its top edges, USB-C in its opening.
- **Cover to part 1:** (1) its front goes under a 45 deg lip on the collar: it goes on
  diagonally, forward and down, and can't lift there; (2) two TPU bands (part 5) in 0.25 mm
  grooves round the battery section, 0.4 mm undersize so they clamp; (3) the cap's skirt at the
  rear. No pins. Screws were looked at: with a 13 mm battery there's only 2.4 mm of plastic
  beside the bay, too little for an M2. (A narrower battery would leave room.)
- Checked: each part one watertight piece; no overlaps between the parts, stick, battery and
  board; the cover's diagonal path is clear; lifted 0.3 mm it hits the lip. Thinnest plastic
  0.85 mm under the stick (0.6 under a band groove), 2.35 mm beside the bay. Not yet printed.

| Part | File | Material | Print |
| --- | --- | --- | --- |
| 1 cradle, lower shell, collar | `housing_v10_part1.stl` | PLA | standing on its rear face |
| 2 cover | `housing_v10_part2.stl` | PLA | standing on its rear face |
| 3 magnetic cap | `housing_v10_part3.stl` | PLA | flat end down |
| 4 tether | `housing_v10_part4.stl` | TPU 95A | flat |
| 5 two bands | `housing_v10_part5_bands.stl` | TPU 95A | flat |
| lap jig | `lap_jig.stl` (now with v11 guides) | PLA | on its base |
| pin guide | (removed in v11) | | |

### Build (v10)
1. Stick in `lap_jig`, end against the stop. Saw the shoulder down along the fence to the jig's
   top, saw the half off, sand flush with the jig's top.
2. `pin_guide` on the flat, front end against the shoulder: drill the two 2 mm holes right
   through the wood.
3. Magnets (as v8) and switch into part 1; stick in through the collar from the front, holes
   over part 1's; filament pins up from below to the flat, trimmed flush outside.
4. Wire (as v7); board onto its ledges; battery (foam strip on top) onto the flat.
5. Cover on diagonally, forward and down under the collar's lip; bands into their grooves;
   tether, cap. Grip tape over the lot.

---

# Stick butt-end housing v9 (14 Dec 2026): short oval end piece + sleeve, pinned

**Owner, 14 Dec:** make the end piece as short as the XIAO allows (it pokes out sideways anyway);
the battery is slightly wider than the 12.7 mm stick, so a plastic sleeve integrated with the end
piece covers it, fixed to the stick by a small pin. Source: `housing_v9.py` (imports the oval,
cap, tether, magnets, bulkhead and switch from `housing_v8.py`; `python housing_v9.py` rebuilds).

![v9 views](housing_v9_views.png)

![v9 sections](housing_v9_sections.png)

- **Oval end piece 23.2 mm long** (rear face to the stick's end; v8 31.4 + a 12 mm tenon): it stops
  0.5 mm in front of the board. Then a 45 deg step down to the sleeve.
- **Sleeve** 14.7 mm OD, 0.9 mm wall, 12.9 mm bore, 61 mm along the stick, tapered to a thin lip.
  Inside it a pocket clears the battery where it stands proud of the stick: `BATT` (width,
  thickness, length) at the top of `housing_v9.py`, **assumed 13.0 x 4.8 x 38.8: measure and edit**.
  The sleeve keeps 0.65 mm of wall over a 13.0 mm battery.
- **Split like the housing**, on the board's plane: part 1 = cradle + lower sleeve, part 2 = cover
  + upper sleeve. The cover drops straight down (no 45 deg joint, cover pins or joint magnets).
- **Fixing:** one 1.75 mm filament pin, square to the board, through both halves and the wood
  6 mm past the slit (1.95 mm holes in the plastic, 2.0 mm in the wood), plus the cap's skirt at
  the rear. No tenon, no glue: it comes apart.
- **Stick** (from the end): 5.5 mm end hole 9 mm deep for the leads (they drop straight into the
  space under the board); slit 5.5 mm, cross-hole centres 8 and 48 mm; pin hole 2 mm at 54 mm.
  `slit_jig.stl` guides all of it with two bits, 5.5 and 2 mm (see `drill_guide.py`).
- Overall 84.2 mm + the 4.5 mm cap. Checked: each part one watertight piece; no overlaps between
  the halves, the cap, the stick or the battery. Not yet printed.

| Part | File | Material | Print |
| --- | --- | --- | --- |
| 1 cradle + lower sleeve | `housing_v9_part1.stl` | PLA | standing on its rear face |
| 2 cover + upper sleeve | `housing_v9_part2.stl` | PLA | standing on its rear face |
| 3 magnetic cap | `housing_v9_part3.stl` | PLA | flat end down (as v8) |
| 4 tether | `housing_v9_part4.stl` | TPU 95A | flat (as v8) |
| stick jig | `slit_jig.stl` | PLA | standing on the guide tube |

### Build (v9)
1. Jig onto a fresh stick's end. End hole: 5.5 mm bit, tape at 39 mm from the tip.
2. Clamp the jig by the cross bosses' flats: 2 mm pin hole through the pin boss.
3. Clamp it by the pin boss's flats: 5.5 mm through both cross bosses.
4. Coping saw blade through a cross hole, saw along both window edges; jig off, pare to the lines.
5. Battery (Kapton) into the slit, leads out of the end hole; wire as v7.
6. Magnets, switch, board into part 1; stick into part 1's sleeve, its end against the board's
   front; cover on; 1.75 mm filament pin through (trim flush); tether, cap; grip tape.

---

# Stick butt-end housing v8 (14 Dec 2026): oval body, battery in a slit

**Superseded by v9 above** (same day). Note `slit_jig.stl` now has the v9 positions.

**Owner, 14 Dec:** the 9.5 mm axial bore (v6/v7) left the wood too thin. Instead, cut a slit
across the stick's centre, lay the battery in it, and run its leads through a small end hole to
the housing. The housing stays as v7 (cradle, cover, magnetic flat cap, TPU tether), but with a
7 mm tenon and a flatter, oval body. Source: `housing_v8.py` (manifold3d; `python housing_v8.py`
rebuilds the four STLs and `housing_v8_sections.png`). The .scad below is still v7.

![v8 views](housing_v8_views.png)

![v8 sections](housing_v8_sections.png)

- **Body:** 18.6 (across the board) x 15.0 mm, centre 0.2 mm above the axis (v7: 18.6 round). It is
  a superellipse (exponent 2.5), squarer than an ellipse: a true ellipse that flat left only
  0.3-0.4 mm of plastic round the cover's magnets. `A`, `B`, `YC`, `N` at the top of the script.
- **Tenon** 6.8 x 12 mm for a **7.0 mm** hole (0.1 mm a side for epoxy), wire bore 3.5 mm.
- **Switch** raised to just under the board (`SW_Y` -3.05, was -4.7) for the flatter bottom.
- **Magnets** (2 x 1 mm, 10 in all, poles as v7): part 1 at (+-6.1, -2.6), cover at (+-6.4, 2.5)
  beside the USB-C, 4 in the cap to match; >= 0.6 mm of plastic round each. Cover pins and the
  joint magnet moved 1.1 mm back (z 26.5 / 26.7), where the oval cover is thicker.
- Tether and cap grooves have 45 deg sides; tether rings are oval (TPU stretches over).
- Checked: each part one watertight piece, no overlaps between parts, sections through the pins
  and joint magnet. Not yet printed.

| Part | File | Material | Print |
| --- | --- | --- | --- |
| 1 cradle + tenon | `housing_v8_part1.stl` | PLA | standing on its rear face |
| 2 cover | `housing_v8_part2.stl` | PLA | standing on its rear face |
| 3 magnetic cap | `housing_v8_part3.stl` | PLA | flat end down |
| 4 tether | `housing_v8_part4.stl` | TPU 95A | flat |
| stick jig | `slit_jig.stl` | PLA | standing on the guide tube, no supports |

### The slit

Through the stick across its width, **parallel to the board**, so its open edges face sideways
when you play (the stroke bends the stick in the board's normal direction). That keeps 89 % of
the wood's bending stiffness; turned 90 deg it would keep 36 %. 5.5 mm wide (battery 4.8 mm +
Kapton + slack), cross-hole centres 15 and 55 mm from the stick's end (45.5 mm overall), so
3.6 mm of wood above and below the battery, 2.85 mm round the 7 mm end hole. The end hole goes
16 mm deep and opens into the first cross hole: the leads run straight from the battery's end
into the tenon.

![slit jig](slit_jig.png)

### Build (v8)

1. Print `slit_jig.stl`; push it onto a fresh stick's butt end (4 crush ribs) until it stops.
2. **End hole:** 7 mm bit through the guide tube, 16 mm into the wood: tape at 46 mm from the tip.
3. **Cross holes:** lay the jig on its two flat boss faces on the drill press; 5.5 mm bit through
   each boss, right through the stick.
4. **Slit:** thread a coping saw blade through a cross hole and saw along each window edge;
   jig off, pare and file to the lines.
5. Battery (one wrap of Kapton) into the slit, leads toward the butt and out of the end hole,
   through the tenon's bore; wire as v7 (red -> switch centre, outer pin -> BAT+, black -> BAT-).
6. Epoxy the tenon into the 7 mm hole, **board parallel to the slit**. Magnets in, board, cover
   (diagonally, down and forward), tether, cap, as v7. Grip tape over the slit's open edges.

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
