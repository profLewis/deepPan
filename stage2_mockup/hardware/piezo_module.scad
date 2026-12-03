// deepPan stage 2/3: piezo conditioning module, one per pad.
//
// Holds the per-pad circuit (piezo -> 1k -> 1N4728 clamp -> 1N4148 -> 10nF || 1M -> mux)
// in a slim printed box. The parts sit in moulded cradles, the joints are made in
// small solder wells, and a bare GND bus wire runs along a groove on one side.
//
//   * 4 x M2 holes on a 16 mm square: the same grid as the PCB bosses on deepPan's
//     printed pad mount base (stage3_printed_pan/generate_mount_base.py), so the module
//     bolts straight onto a printed pad. The same screws hold the lid on and let
//     modules stack vertically on longer screws.
//   * Dovetail rail on one long side, slot on the other: modules also slide together
//     side by side into a strip (handy on the bench or for the crowded inner pads).
//   * Input end: 2 holes for the piezo's red and black wires, with a strain-relief post.
//   * Output end: 3 holes: SIG (to the mux), GND, and GND-OUT to daisy-chain ground.
//   * The lid carries the pad name (e.g. "C6") so each module stays with its pad.
//
// Render:  openscad -o base.stl -D part=\"base\" piezo_module.scad
//          openscad -o lid_C6.stl -D part=\"lid\" -D label=\"C6\" piezo_module.scad
// Preview with the electronics in place: part="assembly", show_parts=true.

part = "assembly";     // "base", "lid", "assembly", "exploded"
label = "C6";          // pad name embossed on the lid
show_parts = true;     // draw the components (preview only)

$fn = 32;

// ---------------- dimensions (mm) ----------------
L      = 42;     // outer length
W      = 24;     // outer width (without the dovetail)
floor_t = 1.2;   // floor thickness
cav_h  = 4.4;    // cavity height: lying parts are <= 3 mm tall
lid_t  = 1.2;
H      = floor_t + cav_h;          // base height
cav_w  = 13;     // cavity width: rows at +/-4.5 mm
cav_l  = 36;     // cavity length
cx0    = (L - cav_l) / 2;          // cavity start x

hole_d = 2.3;    // M2 clearance
grid   = 16;     // PCB-boss grid on the deepPan mount base
hole_x = [8, 8 + grid];            // x of the hole pairs (clear of the cavity sides)
hole_y = [-grid / 2, grid / 2];

sig_y = 4.5;     // signal row
gnd_y = -4.5;    // GND bus row

// node x positions along the signal row
x_in   = cx0 + 2;      // input pad (piezo red)
x_A    = cx0 + 14;     // node A: R1 out, zener, D1 in
x_B    = cx0 + 25;     // node B: D1 out, C, R2
x_out  = cx0 + cav_l - 2;

dt_w = 3.0; dt_h = 1.6; dt_clear = 0.25;   // dovetail

module rounded_box(l, w, h, r = 2) {
    hull() for (x = [r, l - r], y = [-w / 2 + r, w / 2 - r]) translate([x, y, 0]) cylinder(r = r, h = h);
}

module dovetail(l, grow = 0) {
    // trapezoid profile along x, narrow at the root
    rotate([90, 0, 90]) linear_extrude(l)
        polygon([[-dt_w / 2 + 0.5 - grow, 0], [dt_w / 2 - 0.5 + grow, 0],
                 [dt_w / 2 + grow, dt_h + grow], [-dt_w / 2 - grow, dt_h + grow]]);
}

// cradle for an axial part lying along x (body length bl, diameter d) centred at (x, y)
module axial_cradle_x(x, y, bl, d) {
    translate([x - bl / 2, y, floor_t + d / 2 - 0.2]) rotate([0, 90, 0]) cylinder(d = d + 0.4, h = bl);
    translate([x - bl / 2 - 3, y, floor_t + d / 2 - 0.2]) rotate([0, 90, 0]) cylinder(d = 0.9, h = bl + 6);
}
// ... lying along y
module axial_cradle_y(x, y, bl, d) {
    translate([x, y - bl / 2, floor_t + d / 2 - 0.2]) rotate([-90, 0, 0]) cylinder(d = d + 0.4, h = bl);
}
module solder_well(x, y) { translate([x - 1.5, y - 1.5, floor_t - 0.8]) cube([3, 3, 2]); }

module base() {
    difference() {
        union() {
            rounded_box(L, W, H);
            translate([2, W / 2, 0]) dovetail(L - 4);                       // rail on +y side
        }
        // cavity
        translate([cx0, -cav_w / 2, floor_t]) cube([cav_l, cav_w, cav_h + 1]);
        // dovetail slot on -y side
        translate([1, -W / 2 - 0.01, 0]) mirror([0, 1, 0]) dovetail(L - 2, dt_clear);
        // M2 through holes
        for (x = hole_x, y = hole_y) translate([x, y, -1]) cylinder(d = hole_d, h = H + 2);
        // part cradles (sunk into the floor so parts self-locate)
        axial_cradle_x((x_in + x_A) / 2, sig_y, 6.5, 2.5);       // R1 1k
        axial_cradle_x((x_A + x_B) / 2, sig_y, 4.2, 2.0);        // D1 1N4148
        axial_cradle_y(x_A, 0, 5.4, 2.8);                        // Z1 1N4728 (sig row to GND row)
        axial_cradle_y(x_B - 1.5, 0, 6.5, 2.5);                  // R2 1M
        translate([x_B + 4, 0, floor_t - 0.6]) cylinder(d = 5.8, h = 2);  // C1 10nF disc, lying flat
        // solder wells at the joints
        for (p = [[x_in, sig_y], [x_A, sig_y], [x_B, sig_y], [x_out, sig_y],
                  [x_A, gnd_y], [x_B - 1.5, gnd_y], [x_B + 4, gnd_y]]) solder_well(p[0], p[1]);
        // GND bus groove (bare tinned wire, end to end)
        translate([cx0 - 4, gnd_y, floor_t + 0.4]) rotate([0, 90, 0]) cylinder(d = 1.0, h = cav_l + 8);
        // wire holes: input end (red = signal, black = GND)
        for (y = [sig_y, gnd_y]) translate([-1, y, floor_t + 1.6]) rotate([0, 90, 0]) cylinder(d = 1.8, h = cx0 + 2);
        // output end: SIG, GND, GND-OUT (daisy chain)
        for (y = [sig_y, gnd_y, gnd_y + 3]) translate([L - cx0 - 1, y, floor_t + 1.6]) rotate([0, 90, 0]) cylinder(d = 1.8, h = cx0 + 2);
        // labels moulded in the floor
        translate([x_in + 1, sig_y + 1.6, floor_t - 0.4]) linear_extrude(1) text("R", size = 1.6, halign = "left");
        translate([x_in + 1, gnd_y - 3.2, floor_t - 0.4]) linear_extrude(1) text("B", size = 1.6, halign = "left");
    }
    // strain-relief post between the input wires
    translate([cx0 + 5, 0, floor_t]) cylinder(d = 2.2, h = cav_h - 0.4);
}

module lid() {
    difference() {
        union() {
            rounded_box(L, W, lid_t);
            // locating lip that drops into the cavity
            translate([cx0 + 0.3, -cav_w / 2 + 0.3, -1]) difference() {
                cube([cav_l - 0.6, cav_w - 0.6, 1]);
                translate([0.8, 0.8, -0.1]) cube([cav_l - 2.2, cav_w - 2.2, 1.2]);
            }
        }
        for (x = hole_x, y = hole_y) translate([x, y, -2]) cylinder(d = hole_d, h = lid_t + 3);
        translate([L / 2 + 4, 0, lid_t - 0.5]) linear_extrude(1)
            text(label, size = 5, halign = "center", valign = "center", font = "Liberation Sans:style=Bold");
        translate([4.2, 0, lid_t - 0.4]) linear_extrude(1) text("IN", size = 2.2, halign = "center", valign = "center");
        translate([L - 4.6, 0, lid_t - 0.4]) linear_extrude(1) text("OUT", size = 2.2, halign = "center", valign = "center");
    }
}

// ---------------- component dummies (preview only) ----------------
module axial_x(x, y, bl, d, c, lead = 0.6) {
    color(c) translate([x - bl / 2, y, floor_t + d / 2]) rotate([0, 90, 0]) cylinder(d = d, h = bl);
    color("silver") translate([x - bl / 2 - 3, y, floor_t + d / 2]) rotate([0, 90, 0]) cylinder(d = lead, h = bl + 6);
}
module axial_y(x, y, bl, d, c, band_top = true, band = true) {
    color(c) translate([x, y - bl / 2, floor_t + d / 2]) rotate([-90, 0, 0]) cylinder(d = d, h = bl);
    if (band) color("black") translate([x, band_top ? y + bl / 2 - 1 : y - bl / 2, floor_t + d / 2]) rotate([-90, 0, 0]) cylinder(d = d + 0.05, h = 0.8);
    color("silver") translate([x, y - bl / 2 - 2.5, floor_t + d / 2]) rotate([-90, 0, 0]) cylinder(d = 0.6, h = bl + 5);
}
module parts() {
    axial_x((x_in + x_A) / 2, sig_y, 6.3, 2.3, "tan");                    // 1k
    axial_x((x_A + x_B) / 2, sig_y, 4.0, 1.8, "orangered");               // 1N4148
    color("black") translate([(x_A + x_B) / 2 + 1.2, sig_y, floor_t + 0.9]) rotate([0, 90, 0]) cylinder(d = 1.85, h = 0.7);
    axial_y(x_A, 0, 5.2, 2.6, "dimgray");                                  // 1N4728, band up to node A
    axial_y(x_B - 1.5, 0, 6.3, 2.3, "tan", false, false);                  // 1M (no polarity)
    color("goldenrod") translate([x_B + 4, 0, floor_t]) cylinder(d = 5, h = 2.4);   // 10nF
    color("silver") translate([cx0 - 4, gnd_y, floor_t + 0.4]) rotate([0, 90, 0]) cylinder(d = 0.8, h = cav_l + 8);  // GND bus
    color("red") translate([-12, sig_y, floor_t + 1.6]) rotate([0, 90, 0]) cylinder(d = 1.2, h = x_in + 12);
    color("black") translate([-12, gnd_y, floor_t + 1.6]) rotate([0, 90, 0]) cylinder(d = 1.2, h = 14);
    color("green") translate([x_out, sig_y, floor_t + 1.6]) rotate([0, 90, 0]) cylinder(d = 1.2, h = L - x_out + 12);
}

if (part == "base") base();
else if (part == "lid_print") translate([0, 0, lid_t]) rotate([180, 0, 0]) lid();   // flat top on the bed
else if (part == "lid") lid();
else if (part == "assembly") { color("whitesmoke") base(); if (show_parts) parts(); }
else if (part == "exploded") {
    color("whitesmoke") base(); if (show_parts) parts();
    color("lightsteelblue", 0.9) translate([0, 0, H + 12]) lid();
}
