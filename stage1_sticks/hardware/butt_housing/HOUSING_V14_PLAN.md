# Housing v14 plan — underside fixing into wooden handle

This is an additional design change to the current v13 housing. It does **not** replace the existing M3 cover screw or either of the existing transverse wood pins.

## Required change

Add a separate screw fixing from the **underside of the lower cradle (part 1)** into the flat face of the half-lapped wooden handle. The screw should clamp the printed board-end housing securely to the wood.

### Preserve existing fixings

- Keep the existing **M3 countersunk screw and brass heat-set insert** in v13. It joins the plastic cover (part 2) to the lower cradle (part 1).
- Keep the existing 3 mm rear and front transverse pins and their holes. They are existing mechanical connections into the wooden handle.
- The new underside screw is an additional wood fixing; it must not replace or interfere with any of these.

## New underside wood screw

- **Preferred starting point: M2 wood/self-tapping screw**, subject to checking the available wood thickness, plastic boss and clearances in the actual CAD.
- Screw enters from the underside of part 1, approximately normal to the flat face of the half-lapped wood, and engages the wood directly.
- Provide a reinforced integral boss around the plastic clearance hole. Recess the screw head so it does not protrude below the housing or create a pressure point under the grip.
- Use a clearance hole through the printed plastic and a suitable pilot hole in the wood. Select the pilot diameter from the chosen screw manufacturer's specification and the actual wood.
- Choose screw length to provide useful wood engagement without approaching the battery, wiring, board, existing pins or the opposite side of the handle.
- Consider M3 only if the CAD demonstrates sufficient wood edge distance, wall thickness and clearance. Do not simply enlarge the M2 proposal to M3.

## Positioning and CAD checks

The current v13 model has a half-lap, a rear transverse pin under the battery, and a central M3 cover-screw post. The new screw position must be derived from the complete v13 geometry, not guessed from an external view.

Before fixing the screw coordinates or releasing STLs:

1. Inspect the underside of part 1 and the half-lapped wood together in the assembled model.
2. Find a location on the flat wood face that gives adequate edge distance and avoids the rear cross-pin, M3 post, battery, battery leads and other wiring.
3. Check that the screw can be installed with a driver and that its head is recessed.
4. Add a substantial boss with generous root radii; avoid a thin unsupported screw-hole wall.
5. Check the screw's full length and pilot hole in the wood, including its tip, against all internal components.
6. Re-run watertightness, part-intersection and assembly-clearance checks. Inspect a section through the screw axis.
7. Update the assembly instructions and generated STL/print files only after those checks pass.

## Status

**Planned, not yet modelled or tested.** No screw coordinates, boss dimensions, pilot diameter or final screw length are approved until the v13 CAD has been checked for clearances. The existing M3 cover fixing remains unchanged.
