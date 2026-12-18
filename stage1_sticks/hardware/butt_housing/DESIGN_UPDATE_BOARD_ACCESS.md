# Housing design update — board access and structural strength

This update records the next changes to the small housing piece that fits over/connects to the XIAO board at the USB end. It supplements the existing butt-housing brief; it does not replace the existing dimensions or CAD files.

## Required board-access features

1. **Reset access:** provide a small access hole in the cover directly above the XIAO reset button, on one side of the USB-C connector.
2. **Reset-pin guide tube:** form a short, integral tube/boss on the inside of the cover, coaxial with the reset access hole. It must guide a narrow reset pin down towards the physical reset button so the pin reaches it reliably rather than wandering inside the housing. The lower end must not continuously press the button or foul nearby components.
3. **LED visibility:** provide a separate small hole directly above the on-board status LED, on the other side of the USB-C connector. The LED must remain visible through the assembled part.
4. **USB-C access:** retain the existing USB-C opening. The two small access holes sit to its left and right when viewed looking into the USB connector.
5. **Alignment:** locate both holes and the reset guide from the actual XIAO board geometry with the board seated in its final position, not by estimating from the outside of the housing.

## Structural-strength requirement

The connection between this small board-end piece and the main housing is currently too thin and has been breaking. Redesign this joint to be substantially stronger:

- Increase the material thickness at the connection and avoid a narrow, thin neck or fragile tab as the primary load path.
- Use broader, longer engagement with the main piece where the available envelope permits; spread loads over a larger area.
- Add generous internal fillets/radii at the roots of connecting features to reduce stress concentrations. Avoid sharp internal corners.
- Preserve the required board clearance, USB-C access, reset-pin guide, LED aperture and antenna keep-out.
- Prefer a robust positive mechanical interlock (for example, a wider/deeper tongue, shoulder or overlapping joint) over relying on a thin snap feature alone. If a snap is retained, make it a secondary retainer rather than the main structural connection.
- Check print orientation and layer direction so normal handling/bending loads do not act mainly to split the joint between layers. Use the intended tough material and adequate perimeters.

## Verification before releasing a revised STL

- Check the assembled fit against the actual board and mating main piece.
- Confirm the reset pin passes through the guide and operates the button without fouling.
- Confirm the LED is visible and USB-C remains accessible.
- Inspect the joint in section: verify the increased thickness, engagement length and root radii are actually present.
- Do not invent exact hole diameters, tube dimensions, wall thicknesses or joint dimensions. Set these from the existing CAD geometry and physical measurements, then document the chosen values.
