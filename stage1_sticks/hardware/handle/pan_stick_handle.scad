// ============================================================================
// TENOR STEEL PAN STICK HANDLE (stick cap v5): 2-piece clamshell, paddle-oval
// Seeed XIAO nRF52840 Sense + 1S LiPo + 1.25 mm JST plug, on a 12.7 mm stick
// with its butt end turned to a 9.5 x 16 mm tenon.
//
// From the owner's handoff plan (6 Dec 2026), both builds in one file:
//   build = "A"  401230 LiPo (30 x 12 x 4 mm), PCM-protected   -> 20.8 x 10.4 x 82 mm
//   build = "B"  E-flite EFLB1501S45 150 mAh (42.5 x 12.2 x 5.5), unprotected
//                                                             -> 20.8 x 11.4 x 96 mm
// Change from the plan: the first pair of alignment pins (x = +-8.2, z = 8) sat
// inside the XIAO cavity (half-width 9.05), so they floated in it and hit the PCB's
// edges; beside the board the wall at the split is only ~1.3 mm. That pair now sits in
// the solid rear wall, outside the USB-C recess. The other pins are beside the battery.
// Second change: both halves get HOLES and the pins are 1.75 mm filament offcuts, so both
// halves print split face DOWN, flat, with no supports (printed pins on one half's split
// face forced its rounded outside onto the bed). Third: the plan's body started 1.5 mm in
// from the rear, so the USB-C recess cut into air; the rear end is now filled to z = 0.
//
// Render from the command line (make_handle.sh does all of them):
//   openscad -D 'build="A"' -D 'part_to_render="bottom"' -o handle_A_bottom.stl pan_stick_handle.scad
// ============================================================================

build          = "A";     // "A" (401230) or "B" (E-flite 150 mAh)
part_to_render = "both";  // "both", "bottom", "top", "assembled"
$fn = 64;

// --- per-build values (from the plan) ---
grip_h   = build == "A" ? 10.4 : 11.4;   // thickness
grip_len = build == "A" ? 60.0 : 74.0;   // paddle section
bat_w    = build == "A" ? 12.6 : 12.8;   // cell width + 0.6
bat_h    = build == "A" ? 4.5  : 6.0;    // cell thickness + 0.5
bat_l    = build == "A" ? 36.5 : 49.5;   // cell + plug and wire bend

// --- shared ---
grip_w          = 20.8;  // across the flat palm faces (17.8 mm XIAO inside)
taper_len       = 14.0;  // into the 12.7 mm wood shaft
collar_len      = 8.0;   // round collar, flush with the wood shoulder
wood_od         = 12.7;

tenon_d         = 9.65;  // 9.5 mm wood tenon + 0.15 glue clearance
tenon_len       = 16.0;

xiao_w          = 18.1;
xiao_l          = 21.5;
xiao_h          = 5.2;   // XIAO + underside solder joints

rear_wall       = 2.6;
usbc_plug_w     = 9.3;
usbc_plug_h     = 3.6;
usbc_overmold_w = 12.8;
usbc_overmold_h = 7.2;
usbc_recess_d   = 1.4;
led_hole_d      = 1.5;
led_spacing     = 6.4;
led_y           = 2.6;   // plan: 1.4, which cut the wall above the USB-C opening into a floating strip

pin_d           = 1.75;  // pins: 1.75 mm filament offcuts, ~4.4 mm long
pin_hole_d      = 1.95;  // hole in each half
pin_depth       = 2.3;   // into each half (rear-wall pair: the wall is 2.6)

total_len = grip_len + taper_len + collar_len;
bat_z0    = rear_wall + xiao_l - 0.5;

// pins: [x, z]. First pair in the rear wall (z = rear_wall / 2, clear of the USB-C
// recess, half-width 6.4); the rest beside the battery (cavity half-width ~6.4).
pin_positions = build == "A"
    ? [[-7.7, 1.3], [7.7, 1.3], [-8.2, 28.0], [8.2, 28.0], [-7.8, 44.0], [7.8, 44.0], [-7.2, 56.0], [7.2, 56.0]]
    : [[-7.7, 1.3], [7.7, 1.3], [-8.2, 28.0], [8.2, 28.0], [-8.0, 48.0], [8.0, 48.0], [-7.5, 68.0], [7.5, 68.0]];

module stadium_2d(w, h) {
    r = h / 2;
    offset_x = (w - h) / 2;
    hull() {
        translate([-offset_x, 0]) circle(r = r);
        translate([ offset_x, 0]) circle(r = r);
    }
}

module outer_body() {
    union() {
        hull() {
            translate([0, 0, 1.5]) linear_extrude(0.1) stadium_2d(grip_w - 2.0, grip_h - 2.0);
            translate([0, 0, 3.0]) linear_extrude(grip_len - 3.0) stadium_2d(grip_w, grip_h);
        }
        // the first hull starts at z = 1.5: fill the rear wall below it (the plan's body
        // began at 1.5, leaving the USB-C end 1.5 mm short of the rear wall it cuts into)
        hull() {
            linear_extrude(0.1) stadium_2d(grip_w - 3.0, grip_h - 3.0);
            translate([0, 0, 1.6]) linear_extrude(0.1) stadium_2d(grip_w - 2.0, grip_h - 2.0);
        }
        hull() {
            translate([0, 0, grip_len - 0.1]) linear_extrude(0.1) stadium_2d(grip_w, grip_h);
            translate([0, 0, grip_len + taper_len]) cylinder(d = wood_od + 0.6, h = 0.1);
        }
        translate([0, 0, grip_len + taper_len]) cylinder(d1 = wood_od + 0.6, d2 = wood_od, h = collar_len);
    }
}

module internal_cutouts() {
    union() {
        translate([0, 0, -0.1]) linear_extrude(usbc_recess_d + 0.1) stadium_2d(usbc_overmold_w, usbc_overmold_h);
        translate([0, 0, -0.1]) linear_extrude(rear_wall + 1.0) stadium_2d(usbc_plug_w, usbc_plug_h);
        for (side = [-1, 1])
            translate([side * (led_spacing / 2), led_y, -0.1]) cylinder(d = led_hole_d, h = rear_wall + 1.5);
        translate([-xiao_w / 2, -xiao_h / 2, rear_wall]) cube([xiao_w, xiao_h, xiao_l]);
        translate([-bat_w / 2, -bat_h / 2, bat_z0]) cube([bat_w, bat_h, bat_l + 0.5]);
        translate([0, 0, total_len - tenon_len]) cylinder(d = tenon_d, h = tenon_len + 0.5);
    }
}

module pin_holes() {
    for (p = pin_positions)
        translate([p[0], -pin_depth, p[1]]) rotate([-90, 0, 0]) cylinder(d = pin_hole_d, h = 2 * pin_depth, $fn = 24);
}

module handle_bottom() {          // y <= 0
    difference() {
        outer_body();
        internal_cutouts();
        translate([-25, 0, -5]) cube([50, 25, 120]);
        pin_holes();
    }
}

module handle_top() {             // y >= 0
    difference() {
        outer_body();
        internal_cutouts();
        translate([-25, -25, -5]) cube([50, 25, 120]);
        pin_holes();
    }
}

// print orientation: split face on the bed (z = 0), outside up
if (part_to_render == "bottom") {
    rotate([-90, 0, 0]) handle_bottom();
} else if (part_to_render == "top") {
    rotate([90, 0, 0]) handle_top();
} else if (part_to_render == "assembled") {
    color("DimGray") handle_bottom();
    color("SlateGray", 0.85) translate([0, 0.2, 0]) handle_top();
} else {
    translate([-14, 0, 0]) rotate([-90, 0, 0]) handle_bottom();
    translate([ 14, 0, 0]) rotate([90, 0, 0]) handle_top();
}
