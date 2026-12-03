// deepPan stage 2: box for one CD74HC4067 16-channel mux breakout, one box per ring.
//
//   ring "OUTER"   pads O0-O11  -> C0-C11 -> Pico GP26 / ADC0 (pin 31)
//   ring "CENTRAL" pads C0-C11  -> C0-C11 -> Pico GP27 / ADC1 (pin 32)
//   ring "INNER"   pads I0-I4   -> C0-C4  -> Pico GP28 / ADC2 (pin 34)
//
// Fits the common blue/black "16-Channel Analog Multiplexer" breakout (sold in panels,
// e.g. TS-YM-305): C0-C15 in one row along one long edge; GND VCC EN S0 S1 S2 S3 SIG along
// the other edge, opposite C4-C11; two ~3 mm mounting holes at the ends of the control side.
// Dimensions below are read from a photo: CHECK WITH CALIPERS and edit the board block.
//
//  * Input wall (C side): 16 numbered holes, each opposite its C pin, for the SIG wire from
//    each pad's module, plus 2 larger holes at the ends for the bundled pad grounds.
//  * Output wall (control side): one slot opposite the 8 control pins for the 7-wire lead
//    to the Pico: SIG, S0, S1, S2, S3, 3V3(VCC), GND. Jumper EN to GND on the board.
//  * The board sits on 2 posts at its mounting holes (M2.5 or M2 self-tapper, or a 2.5 mm pin)
//    and 2 plain rests under the C edge. Wires solder straight into the holes (no headers):
//    insert from the top, solder underneath before fitting; the 3 mm posts clear the tails.
//  * 4 x M3 holes on a common grid through every box: the 3 boxes stack with the Pico
//    in a hub at the centre of the pan, under the sensor layer.
//
// Render:  openscad -o mux_box_base.stl -D 'part="base"' mux_box.scad
//          openscad -o mux_box_lid_OUTER.stl -D 'part="lid_print"' -D 'ring="OUTER"' mux_box.scad

part = "assembly";      // "base", "lid", "lid_print", "assembly", "exploded"
ring = "OUTER";         // "OUTER", "CENTRAL", "INNER"
show_board = true;

$fn = 32;

// ---------------- the breakout (measure yours) ----------------
board_l = 41.0;         // along the C0-C15 row
board_w = 18.5;
board_t = 1.6;
pitch   = 2.54;
c0_x    = 1.4;          // C0 pin centre from the C0 end of the board
c_row_y = 1.6;          // C row from the C edge
ctl_row_y = c_row_y + 15.24;    // control row (0.6 in from the C row)
ctl_first = 4;          // GND sits opposite C4; SIG opposite C11
mh_d    = 3.0;          // mounting hole diameter
mh      = [[2.4, 15.5], [37.8, 15.5]];   // mounting holes [x from C0 end, y from C edge]
// ---------------------------------------------------------------

wall = 2.0;   floor_t = 1.4;   lid_t = 1.4;
post_h = 3.0;
cav_h = 8.0;
gap_in = 7;              // C edge to input wall: room for the wires to bend into the holes
gap_out = 6;             // control edge to output wall
gap_end = 2;
cav_l = board_l + 2 * gap_end;
cav_w = board_w + gap_in + gap_out;
ear = 6;                 // stack-hole ears at each end
L = cav_l + 2 * wall + 2 * ear;
W = cav_w + 2 * wall;
H = floor_t + cav_h;
hole_d = 3.3;
cx0 = ear + wall;                   // cavity start x
cy0 = -W / 2 + wall;                // cavity start y (input side)
bx0 = cx0 + gap_end;                // board origin: C0 end, C edge
by0 = cy0 + gap_in;
pin_y = H - 3.5;                    // height of the wire holes in the walls

function cx(i) = bx0 + c0_x + i * pitch;          // x of pin Ci

labels = ring == "OUTER" ? ["O0","O1","O2","O3","O4","O5","O6","O7","O8","O9","O10","O11"] :
         ring == "CENTRAL" ? ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9","C10","C11"] :
         ["I0","I1","I2","I3","I4"];
adc = ring == "OUTER" ? "ADC0 GP26" : ring == "CENTRAL" ? "ADC1 GP27" : "ADC2 GP28";

module rbox(l, w, h, r = 3) {
    hull() for (x = [r, l - r], y = [-w / 2 + r, w / 2 - r]) translate([x, y, 0]) cylinder(r = r, h = h);
}
module stack_holes(h) {
    for (x = [ear / 2 + 0.5, L - ear / 2 - 0.5], y = [-W / 2 + 4, W / 2 - 4]) translate([x, y, -1]) cylinder(d = hole_d, h = h + 2);
}

module base() {
    difference() {
        rbox(L, W, H);
        translate([cx0, cy0, floor_t]) cube([cav_l, cav_w, cav_h + 1]);
        stack_holes(H);
        // input wall: one hole per channel, opposite its pin
        for (i = [0 : 15]) translate([cx(i), -W / 2 - 1, pin_y]) rotate([-90, 0, 0]) cylinder(d = 1.6, h = wall + 2, $fn = 16);
        // ground bundle holes at the ends of the input wall
        for (x = [cx0 + 0.3, cx0 + cav_l - 0.3]) translate([x, -W / 2 - 1, pin_y - 0.5]) rotate([-90, 0, 0]) cylinder(d = 3.2, h = wall + 2);
        // channel numbers on the outside of the input wall
        for (i = [0 : 15]) translate([cx(i), -W / 2 + 0.4, pin_y + 1.3]) rotate([90, 0, 0])
            linear_extrude(0.6) text(str(i), size = 1.4, halign = "center");
        // output slot opposite the 8 control pins (GND .. SIG)
        translate([cx(ctl_first) - 1.5, W / 2 - wall - 1, pin_y - 1.5]) cube([7 * pitch + 3, wall + 2, 3]);
        translate([(cx(ctl_first) + cx(ctl_first + 7)) / 2, W / 2 - 0.4, pin_y + 1.8]) rotate([90, 0, 180])
            linear_extrude(0.6) text("GND 3V3 EN S0 S1 S2 S3 SIG", size = 1.2, halign = "center");
    }
    // posts at the mounting holes, rests under the C edge
    for (p = mh) translate([bx0 + p[0], by0 + p[1], floor_t]) difference() {
        cylinder(d = mh_d + 2.2, h = post_h);
        cylinder(d = 2.1, h = post_h + 1);
    }
    for (x = [bx0 + 1, bx0 + board_l - 4]) translate([x, by0, floor_t]) cube([3, 1.2, post_h]);
}

module lid() {
    difference() {
        union() {
            rbox(L, W, lid_t);
            translate([cx0 + 0.3, cy0 + 0.3, -1.2]) difference() {
                cube([cav_l - 0.6, cav_w - 0.6, 1.2]);
                translate([1, 1, -0.1]) cube([cav_l - 2.6, cav_w - 2.6, 1.4]);
            }
        }
        stack_holes(lid_t);
        translate([L / 2, 4, lid_t - 0.5]) linear_extrude(1)
            text(str(ring, " MUX"), size = 4, halign = "center", font = "Liberation Sans:style=Bold");
        translate([L / 2, -1, lid_t - 0.5]) linear_extrude(1) text(str("-> ", adc), size = 2.6, halign = "center");
        translate([L / 2, -6.5, lid_t - 0.5]) linear_extrude(1)
            text(str(labels[0], "-", labels[len(labels) - 1], " = CH 0-", len(labels) - 1), size = 2.6, halign = "center");
    }
}

module board_dummy() {
    z = floor_t + post_h;
    color("midnightblue") translate([bx0, by0, z]) difference() {
        cube([board_l, board_w, board_t]);
        for (p = mh) translate([p[0], p[1], -1]) cylinder(d = mh_d, h = 4);
    }
    color("black") translate([bx0 + board_l / 2 - 5, by0 + 6, z + board_t]) cube([10, 5, 1.2]);
    for (i = [0 : 15]) color("silver") translate([cx(i), by0 + c_row_y, z + board_t]) cylinder(d = 1.6, h = 0.2);
    for (j = [0 : 7]) color("silver") translate([cx(ctl_first + j), by0 + ctl_row_y, z + board_t]) cylinder(d = 1.6, h = 0.2);
    // pad SIG wires, in through the input wall and down into C0..Cn
    for (i = [0 : len(labels) - 1]) color("green") {
        translate([cx(i), -W / 2 - 8, pin_y]) rotate([-90, 0, 0]) cylinder(d = 1.2, h = 8 + wall + gap_in + c_row_y - 1);
    }
    // the 7-wire lead out of the control side
    for (j = [0 : 7]) if (j != 2) color(j == 0 ? "black" : j == 1 ? "red" : j == 7 ? "green" : "royalblue")
        translate([cx(ctl_first + j), by0 + ctl_row_y, pin_y]) rotate([-90, 0, 0]) cylinder(d = 1.0, h = 14);
    color("black") translate([cx(ctl_first), by0 + ctl_row_y + 1, z + board_t + 0.6]) rotate([0, 90, 0]) cylinder(d = 0.6, h = 2 * pitch);  // EN-GND jumper
}

if (part == "base") base();
else if (part == "lid_print") translate([0, 0, lid_t]) rotate([180, 0, 0]) lid();   // flat top on the bed
else if (part == "lid") lid();
else if (part == "assembly") { color("whitesmoke") base(); if (show_board) board_dummy(); }
else if (part == "exploded") { color("whitesmoke") base(); if (show_board) board_dummy();
                               color("lightsteelblue") translate([0, 0, H + 14]) lid(); }
