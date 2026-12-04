// deepPan stage 2: mount for a BARE piezo disc under the cardboard pan.
//
// The disc goes brass side up against the cardboard. A printed clamp ring underneath
// presses only the brass rim flat (the ceramic sits free in the centre hole, so it is
// not stressed), and 3 x M2 screws (or pins) go up through the cardboard into a thin
// printed top plate, which the pad sticker then covers.
//
//      top plate (1.0 mm, under the sticker)
//      =========  cardboard  =========
//        [ brass disc, ceramic down ]
//      clamp ring (recess clamps the brass rim; notch for the black-wire joint)
//
// Set disc_d / ceramic_d to your discs: print part="gauge" first (2 min) and see which
// pocket your disc drops into.  Two presets: size="large", size="small".
//
// Render:  openscad -o mount_ring_large.stl -D 'part="ring"' -D 'size="large"' piezo_mount.scad
//          openscad -o mount_plate_large.stl -D 'part="plate"' -D 'size="large"' piezo_mount.scad
//          openscad -o piezo_gauge.stl -D 'part="gauge"' piezo_mount.scad

part = "assembly";   // "ring", "plate", "gauge", "assembly"
size = "large";      // "large", "small"

$fn = 96;

// ---- measure your discs and edit these two lines ----
large = [27.0, 20.0];   // [disc, ceramic] mm: 27 mm discs (confirmed 4 Dec 2026)
small = [20.0, 14.0];   // 20 mm discs; ceramic assumed 14 mm (standard), check
// -----------------------------------------------------

disc_d    = (size == "large" ? large : small)[0];
ceramic_d = (size == "large" ? large : small)[1];
clear     = 0.6;                    // diametral clearance on the disc
clamp_z   = 0.2;                    // recess depth: less than the brass (~0.25-0.3) so the rim is clamped
ring_t    = 2.6;                    // solid PLA at 4 walls: stiff, still slim
ring_od   = disc_d + 13;
bolt_r    = disc_d / 2 + 3.6;
plate_t   = 1.0;

module bolt_holes(h, d = 2.3) {
    for (a = [90, 210, 330]) rotate(a) translate([bolt_r, 0, -1]) cylinder(d = d, h = h + 2, $fn = 24);
}

// Ring as printed: cardboard face on the bed, so the clamp recess is a crisp first layer.
module ring() {
    difference() {
        cylinder(d = ring_od, h = ring_t);
        translate([0, 0, -1]) cylinder(d = disc_d + clear, h = clamp_z + 1);       // brass seat
        translate([0, 0, -1]) cylinder(d = ceramic_d + 2, h = ring_t + 2);          // ceramic + wires
        // notch for the black wire's solder joint on the brass rim, and a wire exit
        translate([0, -3, -1]) cube([disc_d / 2 + 0.5, 6, 1.6 + 1]);
        translate([0, -2, ring_t - 1.6]) cube([ring_od, 4, 2]);                     // wires out sideways
        bolt_holes(ring_t);
        // M2 nut traps on the back face
        for (a = [90, 210, 330]) rotate(a) translate([bolt_r, 0, ring_t - 1.6]) cylinder(d = 4.6, h = 2, $fn = 6);
        // size marker
        translate([-ring_od / 2 + 3, 0, ring_t - 0.4]) rotate(90) linear_extrude(1)
            text(str(disc_d), size = 2.2, halign = "center", valign = "center");
    }
}

module plate() {
    difference() {
        cylinder(d = ring_od, h = plate_t);
        bolt_holes(plate_t);
        for (a = [90, 210, 330]) rotate(a) translate([bolt_r, 0, plate_t - 0.6]) cylinder(d1 = 2.3, d2 = 4.0, h = 0.61, $fn = 24);
    }
}

// Fit gauge: pockets for common bare-disc sizes. The pocket your disc drops into
// (without rattling) gives disc_d.
sizes = [12, 14, 15, 20, 25, 27, 30, 35];
module gauge() {
    difference() {
        translate([-2, -2, 0]) cube([4 * 41 + 2, 2 * 43 + 2, 1.6]);
        for (i = [0 : len(sizes) - 1]) {
            x = (i % 4) * 41 + 20;  y = floor(i / 4) * 43 + 19;
            translate([x, y, 0.8]) cylinder(d = sizes[i] + clear, h = 1);
            translate([x, y - sizes[i] / 2 - 4.2, 1.2]) linear_extrude(1)
                text(str(sizes[i]), size = 3, halign = "center", valign = "center");
        }
    }
}

if (part == "ring") ring();
else if (part == "plate") plate();
else if (part == "gauge") gauge();
else if (part == "assembly") {
    // service orientation: cardboard at z=0, ring below, plate above
    color("tan", 0.5) translate([-ring_od / 2 - 5, -ring_od / 2 - 5, 0]) cube([ring_od + 10, ring_od + 10, 2]);
    color("lightsteelblue") translate([0, 0, 2]) plate();
    color("goldenrod") translate([0, 0, -0.25]) cylinder(d = disc_d, h = 0.25);
    color("white") translate([0, 0, -0.5]) cylinder(d = ceramic_d, h = 0.25);
    color("whitesmoke") translate([0, 0, -clamp_z]) mirror([0, 0, 1]) ring();
}
