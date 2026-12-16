# Stage 2, revised plan (4 Dec 2026): no cardboard, printed pads on sensor tiles

**Decision:** skip the cardboard mock-up. Stage 2 is built on a **printed playing surface taken from the drum scan**, and every part designed for it carries over unchanged into the full model.

**Hall sensors (16 Dec 2026): read [`hall/HALL.md`](hall/HALL.md) first.**
- **Sensors:** every pad gets analog Hall sensors in pockets in its skin (101 in all), and each stick a tip magnet (right N out, left S out), so the hub knows which pad the stick was over when a piezo fired.
- **What changes here:**
  - the skins are **screwed** down, not held by magnets;
  - the piezo moves off the pad centre;
  - the hub has 10 muxes on mux sleds.

  Where this plan and HALL.md disagree, HALL.md wins.

**Design rule: every part prints flat without supports.** All curvature goes into upward-facing top surfaces. Anything that faces down is flat on the bed or a short bridge.

## The idea

Each of the 29 pads is a stack of three parts, and a frame holds the stacks in the bowl shape:

```
   pad skin   PLA, playing face curved to the scan, underside FLAT
   ─────────  (piezo pinched between skin and hub; hot glue on the rim)
   tile       ePLA-LW, flat: rim, hub + piezo seat, circuit cavity, wire paths
   ─────────  (Flex TPU Air isolating pads)
   frame      flat printed ribs and ring arcs, slotted together into the bowl
```

- **The pad skin carries all the curvature.** Its top follows the scan's playing surface; its underside is the flat plane that best fits that pad's cell.
- **The tile is flat.** It's the current tile design (piezo seat, circuit cavity and layout, wire channel, exits, lid) with a new outline: the groove cell on the real surface, projected onto the pad's plane. On the outer ring that is about 24% longer radially than the current top-view tiles.
- **Pads never touch.** Skin plus tile is one pad, 2 mm from its neighbours. The gaps read as the grooves between notes, and nothing rigid carries a hit from one pad to the next. The frame meets each tile only through isolating pads.
- **Biggest piezo that fits.** Each tile takes a 27 mm disc wherever the seat fits (up to 4 mm off the pad centre), otherwise a 20 mm disc. On the current outlines that is 27 pads at 27 mm and I2 and I4 at 20 mm. P3 re-checks this on the true-surface outlines.
- **Stage 1 calibration moves onto the printed surface too.** The known 3D surface is exact, which is better for the self-calibration loop.

## How curved each pad is (P1, done)

`hardware/scan_surface.py` extracts the playing surface from the scan into `hardware/surface.npz` (a 1 mm height grid in the level frame, small enough to commit, so later steps don't need the scan). The scan is a whole scene: it keeps the "Pan" and "Groves" objects and drops the stand, knobs, floor, the drum wall and rim lip, and **two pairs of sticks lying on the surface**. The sticks were the cause of the odd I0 and I4 readings.

**Drum frame.** The scan's drum isn't quite upright in stage 3's levelled frame. The wall is an exact cylinder (radius 249.7 mm); its axis leans 0.54° and sits 3.8 mm off the frame's centre. `scan_surface.py` fits it and writes `stage3_printed_pan/data/drum_axis.json`, and `pan_geometry.py` applies it. So every stage now works in the **drum frame**: the wall is exactly vertical and its axis is the y axis. Everything since (`tiles.json`, the tiles, `surface.npz`) is in this frame.

![surface](hardware/renders/surface.png)

| Pads | Tilt of the pad's plane | Curve above that plane (P2–P98) |
| --- | --- | --- |
| Outer O0–O11 | 34–36° | 9–11 mm, mostly the bowl curving radially |
| Central C0–C11 | 9–13° | 1.3–2.3 mm |
| Inner I0–I4 | 2.5–4.6° | 1.2–1.6 mm |

The tilt is taken up by the frame. The curve is in the skin's top only, so the tiles never see it.

**For P2:** the playing surface ends at r ≈ 238–240 mm, where the drum wall and rim lip start. `tessellate.py` drew the outer cells to r = 258 mm, so about 20% of each outer cell lies beyond the surface. P2 clips the outer ring at the surface edge; the rim and wall become part of the frame.

## Print orientation and supports, part by part

| Part | On the bed | Prints upward | Downward-facing surfaces | Supports |
| --- | --- | --- | --- | --- |
| **Pad skin** | Flat underside | Curved playing face, the last layers | None | **None** |
| **Tile** | **Skin face** (flat: rim, hub, spokes, piezo seat, magnet pockets, dowel holes) | Cavity opens upward; its ceiling is now a floor | Pocket tops only: magnets and joint notch (≤ 8 mm); under-tiles also one round bridge over the ceramic pocket (≈ 23 mm) | **None** (bridges only) |
| **Lid** | Name face (lettering on the bed) | Lip | None | **None** |
| **Frame ribs** | Lying on one face (a flat profile) | Thickness | None | **None** |
| **Frame ring arcs** | Flat | Thickness | Slots are vertical | **None** |
| **Isolating pads, TPU** | Flat | Thickness | None | **None** |
| **Wall segments** | Bottom edge, standing upright | Height (about 175 mm) | Rim lip, chamfered at 45° | **None** |
| **Bottom plate sectors** | Flat | Thickness | None | **None** |
| **Mux boxes** | Base, already designed flat | | | **None** |

Notes on the pad skins, where the print quality shows:

- **Layer steps.** The playing face is a shallow dome, so layer steps show as contour lines, most where it is flattest. Print the skins at 0.12 mm layers, or use Bambu's adaptive (variable) layer height, then lightly sand. Ironing doesn't work on curved tops.
- **Thickness.** The skin is solid at its thinnest (2 mm minimum at the edges) and thicker over the dome. Use 4 top layers and about 15% gyroid infill inside: light, but stiff enough to pass a hit to the piezo.
- **Size.** The outer skins are about 130 × 160 mm and fit the P1S bed one at a time. Turn each one so the long side lies diagonally if needed; the script checks the fit.
- **Rejected alternatives.** A constant-thickness curved skin needs supports either way up: face up, the dome's hollow underside overhangs at 15–20°; face down, the convex face rocks and gets support marks. The flat-bottomed skin avoids both.

Notes on the tiles: **they print flipped, skin face on the bed, cavity opening upward** (changed 4 Dec, after the first ePLA-LW tile, I3, printed open side down and its 13 mm cavity-ceiling bridge sagged into loose strands: foaming PLA can't bridge). To allow it, the spokes and cavity box now run full height to the skin face (the stiff PLA skin doesn't need the 1 mm relief), the locating pins became dowel holes, and the underside label tab is gone (the lid carries the name). Beside-tiles are 6.0 mm tall (was 7.0). Left over: the piezo seat is a 0.2 mm recess in the bed face (check it comes out), and the 7 under-tiles (C5, C10, I0–I4) bridge about 23 mm over the ceramic pocket, so print those in plain PLA if foaming PLA sags there.

Notes on the frame:

- **Ribs.** Each radial rib is a flat plate in a vertical plane through the pan axis, running along a groove line between two outer pads. Its top edge is stepped to the tile planes it carries. Printed lying flat, it is just a 2D profile extruded.
- **Rings.** Three horizontal ring arcs (at the outer, central and inner ring heights) slot across the ribs, egg-crate fashion. Each arc is a flat part, split into bed-sized segments.
- **Tile mounts.** Small flat brackets bolt or slot to the rib tops, with a TPU pad between bracket and tile. Every bracket is flat-printed and set at the pad's tilt by the rib profile it sits on, not by its own shape.

## How it fits together

```
   skins      (2 locating pins + magnets round the rim and beside the piezo; piezo pinched between hub and skin)
   tiles      (one Flex TPU Air pad under each tile's brackets)
   frame      radial ribs + ring arcs, slotted together
   wall       8 upright segments; the ribs drop into slots inside the wall
   bottom     flat sectors screwed to tabs inside the wall's bottom edge: Pico, muxes, USB / battery
```

**Skin to tile.**
- **Location:** 2 loose **3 × 6 mm dowels** (spaced unevenly so a skin fits its own tile one way round): press fit in 3.2 × 4 mm holes in the tile's top face, slip fit in 3.4 × 2.4 mm holes in the skin's flat underside. Both sets of holes are in bed faces, so nothing needs support. Steel dowel pins, or printed 3 × 6 mm pins.
- **Holding: screws (16 Dec, with the Hall sensors; supersedes the magnets below).** M2 × 6 self-tappers, A2 stainless if possible, from below through counterbored tile columns into pilots in the skin. There are 5 per outer pad and 4 per central pad. The small inner pads take up to 3 (I0 none, I4 one: hot-glue dots at the rim). Each screw stays at least 7 mm from a sensor. Print the locating pins (or use brass), not steel. Details in `hall/HALL.md`.
- ~~Holding: magnets~~ (decided 4 Dec, dropped 16 Dec: they would offset the Hall sensors and tug at the stick's tip magnet). 6 × 2 mm N35 disc magnets in matching pockets in the tile and in the skin:
  - **Spacing:** one pair about every 30 mm around the rim, at least 6 per pad: 6 on the inner pads, 7–10 on the central pads, about 13–16 on the outer pads (after P2 trims them).
  - **Clamping the piezo:** plus **2 pairs beside the piezo seat**, in the hub, so the skin is pulled down onto the disc's brass rim and the piezo stays clamped.
  - **Where they sit:** the rim is only 2.4 mm wide, so each tile magnet sits in an 8 mm round boss on the inside of the rim, running the full tile height. That's a column, so it prints without support.
  - **Pockets:** 6.2 mm across, 2.1 mm deep, in the tile's top face and in the skin's flat underside. Both faces print without support (the skin's underside is its bed face). Each magnet is pressed in with a drop of superglue.
  - **Polarity:** every tile magnet has the same pole up and every skin magnet the opposite pole, so all the skins are interchangeable as far as the magnets go. The 2 pins still make each skin fit only its own tile, one way round. Use a polarity jig: a spare magnet, marked.
  - **Rattle:** a strip of 0.5 mm TPU gasket under the skin's edge is an option if a skin buzzes. P4 test-prints one pad to check.
- The circuit is reached from below through the cavity lid, so skins only come off for piezo work.

**What holds what.** Magnets only where gravity already presses the part on, that is the skins on top of their tiles. Anything that hangs or sits underneath is screwed, or glued if it never comes apart.

| Joint | Gravity | Held by |
| --- | --- | --- |
| Skin onto tile | Helps | Magnets plus 2 locating pins |
| Tile onto frame (via TPU pads) | Helps | Pads glued to the frame and to the tile (CA or contact adhesive) |
| Cavity lid, under each tile | Against | 2 × M2 × 6 self-tapping screws into bosses at the cavity ends, so the lid can be opened |
| Ribs into wall slots | Helps | Dropped in from above, plus 1 M3 screw into a heat-set insert |
| Wall segments to each other | Side by side | Dovetail plus M3 screw |
| Bottom plate, under the wall | Against | M3 screws up into heat-set inserts in the wall tabs |
| Pico, mux boxes | On top of the plate | M2.5 or M3 screws, or clips |
| Hanging straps | Carry the whole drum | Embedded in the wall during the print (pause and drop in); 2 M4 bolts at the foot into the frame |

**The wall (sides).**
- **Height:** from the rim down to y = −122 mm (stage 3's cut), about 175 mm tall at the rim. The top edge is the scan's rim lip (r ≈ 238–258 mm), simplified to 45° chamfers so nothing overhangs.
- **Printing:** 8 segments of 45° (about 200 mm across, 175 mm tall), printed **upright on their bottom edge**: vertical walls, no supports.
- **Joining:** neighbouring segments join with vertical dovetail keys plus one screw through overlapping tabs.
- **Material:** PLA.
- **Isolation:** the outer skins stop 2 mm short of the rim lip, so no pad touches the wall.
- **Hanging points, measured from the scan** (drum frame):
  - **Holes:** round, **6.5 mm**, so the hook rod is about 6 mm.
  - **Height:** centres 17–21 mm below the rim top (y ≈ 31–35 mm; rim top y = 51.7 mm).
  - **Position:** at 94.9° and 265.1° from O0 towards O3, on the O3 and O9 sides. They're **170° apart, not 180°**: the line between them passes 21 mm behind the centre, towards O6, so the drum hangs with its playing face tipped slightly forward. The hooks are 497.8 mm apart, the same height to within 0.8 mm.
  - **Stand:** what sits against the outside of the wall is a bracket about 12 mm wide, not bare wire.
  - **The hooks (scan objects 86, 89)** are J-shaped: through the hole, then up inside the drum to y = 61 mm, within 9 mm either side, from r = 236 mm out.
  - **Hanging strap (decided 4 Dec, replaces the sleeves):** the printed wall is weakest pulled across its layers, which is exactly how a hook would load it. So at each hook a **stainless steel mending plate, 150 × 25 × 2 mm**, stands upright inside the wall (mid-thickness, r = 249.7, from y = −104.8 to 45.2). Its top hole is drilled out to **7 mm** and lines up with the wall's hook hole (centre y = 32.7 mm, 19 mm below the rim top, the middle of the scan's 17–21 mm). Near its foot 2 **M4 bolts** (y = −92.3 and −54.8, below the bowl ledge) pass through the wall and the plate. Load path: bowl → ledge → wall, down in compression → bolts → steel, up in tension → hook; the PLA is never pulled across its layers. `wall.py` assumes the plate's top hole is 12.5 mm from its end and uses the foot holes 12.5 and 50 mm from the other end: **measure your plates** and set `STRAP*` at the top of `wall.py`.
  - **Fitting it:** the wall segment prints upright with a 2.4 mm slot for the plate. Bambu Studio pauses at the slot's top layer; drop the plate in; the print continues and closes over it. The wall's hook hole in the PLA is 8 mm, so only the steel touches the hook. `python wall.py` prints the pause height (z = 161.7 mm in `wall_0` and `wall_4`, the two segments with hooks).
  - The wall is thickened round each strap, 40 mm wide, out to the rim lip (10.3 mm thick, flush with it) from the bottom edge up: vertical faces only, so the segment still prints upright. About 4 mm of PLA each side of the slot, 6 mm above the plate, 10.7 mm below.
- **Segment joins kept clear of the hooks:** the 8 segments start at 22.5° (joins at 22.5°, 67.5°, 112.5°, …), so both hanging points (94.9°, 265.1°) fall well inside a segment.
- **Hook clearance:** the hook tip reaches r ≈ 235 mm inside the wall, near the edge of the O3 and O9 skins. P5 checks this against the scan's hook geometry and trims those skins if needed.

**Frame to wall.** Each radial rib's outer end drops into a vertical slot moulded inside a wall segment and is screwed through. The ring arcs tie the ribs together nearer the centre, and the innermost ring carries the mux hub.

**Bottom.** Flat sectors (as in stage 3's bottom plate), screwed up into tabs inside the wall's bottom edge. The Pico, the 3 mux boxes, and a USB socket and battery mount on the plate, so the electronics can be serviced from below.

## Materials (from what's in hand)

| Part | Filament | Why |
| --- | --- | --- |
| Pad skins | **PLA** (matte if you have it) | Stiff enough to pass a hit to the piezo; rubber-tipped pan sticks are gentle on it. Later upgrade: PLA-CF, stiffer and hides layer steps better, once a hardened nozzle is fitted. |
| Tiles, lids | **ePLA-LW** (foaming) | Light, damps vibration |
| Frame: ribs, ring arcs, brackets | **PLA** | Stiff, holds its shape (PLA-CF later) |
| Isolating pads (frame to tile) | **Flex TPU Air** | Softest available, so it decouples best. Plain TPU instead if the tiles wobble. |
| Optional playing overlay | TPU, 1 mm, glued on the skin | Later, if a quieter or softer feel is wanted |

Print notes:

- **Skins in plain PLA:** the layer steps on the curved face show more than with CF. Use matte PLA, 0.12 mm or adaptive layers, and a light sanding.
- **PLA-CF** (later) needs a hardened-steel nozzle (carbon fibre wears a stainless one).
- **TPU** feeds from the external spool holder, not through the AMS, and prints slowly.
- **ePLA-LW** uses its maker's foaming temperature and reduced flow.

## Parts to buy (mechanical)

| Part | Qty | Spec | Where | Notes |
| --- | --- | --- | --- | --- |
| Hanging strap | 2 (+1 spare) | Stainless steel straight mending plate, **150 × 25 × 2 mm**, with holes | Amazon UK: "stainless steel mending plate 150mm 25mm"; any hardware shop | Embedded upright in the wall at each hook. Measure yours before P5: the wall's slot and holes are drawn to it. Thicker (2.5–3 mm) is fine. |
| Drill bit | 1 | 7 mm HSS (for steel) | Any hardware shop | Opens the plate's top hole for the hook (about 6 mm rod; the scan's holes are 6.5 mm) |
| Strap bolts | 4 (+ spares) | M4 × 20 stainless, with nyloc nuts and washers | Accu, or Amazon UK: "M4 x 20 stainless bolts nyloc" | 2 per strap, through its foot into the frame |
| ~~Disc magnets~~ | ~~about 700~~ | ~~6 × 2 mm N35~~ | | **Not needed (16 Dec):** skins are screwed down with the Hall sensors. The Hall parts list is in `hall/HALL.md`. |
| Locating dowels | 58 (+ spares) | 3 × 6 mm dowel pins, steel (or printed) | Accu, or Amazon UK: "3mm x 6mm dowel pins" | 2 per pad, skin to tile |
| Lid and skin screws | about 200 | M2 × 6 self-tapping (pan head, for plastic), A2 stainless if possible | Accu, or Amazon UK: "M2 x 6 self tapping screws" | 2 per cavity lid, 3–5 per skin (16 Dec), 4 per mux sled card, plus spares |
| Glue | 1 each | Araldite (2-part epoxy); CA (superglue) or contact adhesive for TPU | Any hardware shop | Epoxy where needed in the wall; CA or contact adhesive for the TPU pads and magnets |
| Wall and bottom screws | about 40 | M3 × 10 countersunk, plus heat-set inserts M3 × 5 | Accu, or Amazon UK | Wall-segment joints, ribs into the wall, bottom plate. Final counts in P5. |

Electronics parts are in [README.md](README.md) and CLAUDE.md.

## Steps

| Step | What | Output |
| --- | --- | --- |
| P1 ✅ | Clean the scan: isolate the playing surface, remove stray objects (sticks found and removed), and build the surface in the level frame | `surface.npz`, `renders/surface.png` |
| P2 | Re-tessellate on the real surface: map the groove cells onto it; per pad, the best-fit plane, outline and piezo point (the pad centroid on the surface, projected) | `tiles3d.json` |
| P3 | Tiles: `make_tiles.py` with the new outlines (magnets, pins, lid screws and the circuit-on-lid are in already; first batch = I3, `print/first_batch/`), M2 screw bosses for the lids. Checks: no supports, fits the bed, sections | `print/tiles3d/` |
| P4 | Pad skins: flat underside on the pad's plane, top from the scan, 2 mm minimum. Checks: fits the bed, no overhangs | `print/skins/` |
| P3h/P4h | **Hall regeneration (16 Dec).** `hall/hall_layout.py` places the sensors and the piezo per pad (`hardware/hall_sensors.json`), then `make_tiles.py` builds:<br>• **in the skins:** sensor pockets and screw pilots;<br>• **in the tiles:** wire holes, screw columns and no magnets.<br>Placement rules:<br>• a sensor at the pad centre (inner pads: as near as the piezo allows);<br>• ring sensors at about 27 mm (outer, 4) and 18 mm (central, 2);<br>• sensors at least 10 mm apart, at least 1.2 mm of skin from the piezo pocket, and clear of the rim, the cavity box and its lid bosses (a hole may drop into the cavity);<br>• the piezo as near the centre as fits;<br>• screws only where the skin is at least 3.3 mm thick, at least 7 mm from sensors.<br>Bench test first: `hall/HALL.md` step H1 | `print/tiles3d/`, `print/skins/` |
| P5 | Frame and body: ribs, ring arcs, brackets and TPU pads; wall segments (upright, dovetails, rib slots, rim lip, 2 hanging-strap pads at O3 and O9); bottom plate sectors with the Pico and mux mounts | `print/frame/`, `print/wall/`, `print/bottom/` |
| P6 | Test print: O3, C3 and I1 (skin, tile, lid) and one frame segment. Tap test: signal, and crosstalk O3 to C3 | Results in `results/` |
| P7 | Full print and assembly, then the stage 2 electronics and milestones as before | |

Stage 3's shell (`stage3_printed_pan/`) isn't used. Its scan handling and levelling are reused in P1 and P2.

## Decisions needed

1. Agree the stack: printed skin on a flat tile on a flat-part frame (above).
2. ~~Skin~~ decided: PLA, 3 mm minimum (magnet pockets are 2.1 deep; PLA-CF later).
3. ~~Isolating pads~~ decided: Flex TPU Air.
4. ~~Skin holding~~ decided: magnets, about every 30 mm plus 2 at the piezo.
5. ~~Wall height~~ decided: full height, down to y = −122 mm (about 175 mm at the rim), as in stage 3.
