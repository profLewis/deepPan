# Stage 2, revised plan (4 Dec 2026): no cardboard, printed pads on sensor tiles

**Decision:** skip the cardboard mock-up. Stage 2 is built on a **printed playing surface taken from the drum scan**, and every part designed for it carries over unchanged into the full model.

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

## How curved each pad is

From the scan, after removing outliers and the rim lip:

| Pads | Tilt of the pad's plane | Curve above that plane |
| --- | --- | --- |
| Outer O0–O11 | about 36° | 8–10 mm over about 130 mm (mostly the note's dome) |
| Central C0–C11 | 9–13° | 1.2–2.2 mm |
| Inner I1–I3 | 3–4° | about 1.5 mm |
| I0, I4 | 4°, 20° | 14–17 mm: **suspect.** Probably a stray object in the scan, to check in P1 |

The tilt is taken up by the frame. The curve is in the skin's top only, so the tiles never see it.

## Print orientation and supports, part by part

| Part | On the bed | Prints upward | Downward-facing surfaces | Supports |
| --- | --- | --- | --- | --- |
| **Pad skin** | Flat underside | Curved playing face, the last layers | None | **None** |
| **Tile** | Open underside (rim, spokes, cavity mouth, label tab) | Flat top: rim and hub at the skin plane | Cavity ceiling (13 mm bridge), wire-groove and joint-notch tops (≤ 6 mm) | **None** (bridges only) |
| **Lid** | Name face (lettering on the bed) | Lip | None | **None** |
| **Frame ribs** | Lying on one face (a flat profile) | Thickness | None | **None** |
| **Frame ring arcs** | Flat | Thickness | Slots are vertical | **None** |
| **Isolating pads, TPU** | Flat | Thickness | None | **None** |
| **Mux boxes** | Base, already designed flat | | | **None** |

Notes on the pad skins, where the print quality shows:

- **Layer steps.** The playing face is a shallow dome, so layer steps show as contour lines, most where it is flattest. Print the skins at 0.12 mm layers, or use Bambu's adaptive (variable) layer height, then lightly sand. Ironing doesn't work on curved tops.
- **Thickness.** The skin is solid at its thinnest (2 mm minimum at the edges) and thicker over the dome. Use 4 top layers and about 15% gyroid infill inside: light, but stiff enough to pass a hit to the piezo.
- **Size.** The outer skins are about 130 × 160 mm and fit the P1S bed one at a time. Turn each one so the long side lies diagonally if needed; the script checks the fit.
- **Rejected alternatives.** A constant-thickness curved skin needs supports either way up: face up, the dome's hollow underside overhangs at 15–20°; face down, the convex face rocks and gets support marks. The flat-bottomed skin avoids both.

Notes on the tiles: unchanged from the flat design, so they print exactly as now. They're open side down, with no part of the curve in them. The cavity ceiling bridge (13 mm) is the longest span. If foaming PLA sags there, add a 0.4 mm sacrificial layer or set bridge flow to 0.8.

Notes on the frame:

- **Ribs.** Each radial rib is a flat plate in a vertical plane through the pan axis, running along a groove line between two outer pads. Its top edge is stepped to the tile planes it carries. Printed lying flat, it is just a 2D profile extruded.
- **Rings.** Three horizontal ring arcs (at the outer, central and inner ring heights) slot across the ribs, egg-crate fashion. Each arc is a flat part, split into bed-sized segments.
- **Tile mounts.** Small flat brackets bolt or slot to the rib tops, with a TPU pad between bracket and tile. Every bracket is flat-printed and set at the pad's tilt by the rib profile it sits on, not by its own shape.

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

## Steps

| Step | What | Output |
| --- | --- | --- |
| P1 | Clean the scan: isolate the playing surface, remove stray objects (check I0, I4), and build the surface in the level frame | `surface.npz`, a check plot |
| P2 | Re-tessellate on the real surface: map the groove cells onto it; per pad, the best-fit plane, outline and piezo point (the pad centroid on the surface, projected) | `tiles3d.json` |
| P3 | Tiles: `make_tiles.py` with the new outlines. Checks: no supports, fits the bed, sections | `print/tiles3d/` |
| P4 | Pad skins: flat underside on the pad's plane, top from the scan, 2 mm minimum. Checks: fits the bed, no overhangs | `print/skins/` |
| P5 | Frame: ribs, ring arcs, brackets and TPU pads, plus the mux hub at the centre | `print/frame/` |
| P6 | Test print: O3, C3 and I1 (skin, tile, lid) and one frame segment. Tap test: signal, and crosstalk O3 to C3 | Results in `results/` |
| P7 | Full print and assembly, then the stage 2 electronics and milestones as before | |

Stage 3's shell (`stage3_printed_pan/`) isn't used. Its scan handling and levelling are reused in P1 and P2.

## Decisions needed

1. Agree the stack: printed skin on a flat tile on a flat-part frame (above).
2. ~~Skin~~ decided: PLA, 2 mm minimum at the edges (PLA-CF later).
3. ~~Isolating pads~~ decided: Flex TPU Air.
