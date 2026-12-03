// deepPan stage 2: box for one CD74HC4067 16-channel mux breakout, one box per ring.
//
//   ring "OUTER"   pads O0-O11  -> mux channels C0-C11 -> Pico GP26 / ADC0
//   ring "CENTRAL" pads C0-C11  -> mux channels C0-C11 -> Pico GP27 / ADC1
//   ring "INNER"   pads I0-I4   -> mux channels C0-C4  -> Pico GP28 / ADC2
//
// The three boxes stack into a hub under the centre of the pan (below the tile layer),
// with the Pico on top: 4 x M3 holes on a common 46 x 34 mm grid run through every box.
//
//  * Input side (long side): 16 numbered wire holes, one per channel, for the SIG wire
//    from each pad's tile, plus 2 larger holes for the bundled GND wires.
//  * Inside: the breakout sits on 4 posts; a groove along the input side holds a bare
//    GND bus wire that all pad grounds solder to.
//  * Output end: a slot for a 7-wire lead to the Pico/next box:
//    SIG, S0, S1, S2, S3, 3V3, GND  (EN is tied to GND inside the box).
//  * Lid: ring name and the pad-to-channel map embossed.
//
// The breakout size varies by maker: measure yours and set board_l / board_w.
// Render:  openscad -o mux_box_base.stl -D 'part="base"' mux_box.scad
//          openscad -o mux_box_lid_OUTER.stl -D 'part="lid"' -D 'ring="OUTER"' mux_box.scad

part = "assembly";      // "base", "lid", "assembly", "exploded"
ring = "OUTER";         // "OUTER", "CENTRAL", "INNER"
show_board = true;

$fn = 32;

board_l = 41;   board_w = 18.5;  board_t = 1.6;   // CD74HC4067 breakout (measure yours)
wall = 2.0;     floor_t = 1.4;   lid_t = 1.4;
post_h = 3.0;                                     // board sits on posts: room for solder tails
cav_h = 9.0;                                      // posts + board + wire bends
in_margin = 9;                                    // space between input wall and board for wires
out_margin = 7;                                   // space at the output end for the 7-wire lead
cav_l = board_l + out_margin + 4;
cav_w = board_w + in_margin + 4;
L = cav_l + 2 * wall + 10;                        // +10: stack-hole ears
W = cav_w + 2 * wall;
H = floor_t + cav_h;
hole_d = 3.3;                                     // M3 stack bolts
grid_x = L - 6;  grid_y = W - 6;                  // hole grid (shared by all hub boxes)
cx0 = wall + 5;                                   // cavity start (after the ear)
cy0 = -cav_w / 2;
bx0 = cx0 + 2;                                    // board position
by0 = cy0 + in_margin + 2;
labels = ring == "OUTER" ? ["O0","O1","O2","O3","O4","O5","O6","O7","O8","O9","O10","O11"] :
         ring == "CENTRAL" ? ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9","C10","C11"] :
         ["I0","I1","I2","I3","I4"];

module rbox(l, w, h, r = 3) {
    hull() for (x = [r, l - r], y = [-w / 2 + r, w / 2 - r]) translate([x, y, 0]) cylinder(r = r, h = h);
}
module stack_holes(h) {
    for (x = [3, 3 + grid_x], y = [-grid_y / 2, grid_y / 2]) translate([x, y, -1]) cylinder(d = hole_d, h = h + 2);
}

module base() {
    difference() {
        rbox(L, W, H);
        translate([cx0, cy0, floor_t]) cube([cav_l, cav_w, cav_h + 1]);
        stack_holes(H);
        // 16 channel holes along the input wall (y = -W/2), spaced along the board
        for (i = [0 : 15]) translate([bx0 + 1.5 + i * (board_l - 3) / 15, -W / 2 - 1, floor_t + 4])
            rotate([-90, 0, 0]) cylinder(d = 1.7, h = wall + 2);
        // 2 GND bundle holes at the ends of the input wall
        for (x = [cx0 + 1.5, cx0 + cav_l - 1.5]) translate([x, -W / 2 - 1, floor_t + 4])
            rotate([-90, 0, 0]) cylinder(d = 3.2, h = wall + 2);
        // output slot for the 7-wire lead (end wall at the far x end)
        translate([cx0 + cav_l - 1, -5, floor_t + 2.5]) cube([wall + 2, 10, 3]);
        // channel numbers moulded on the outside of the input wall
        for (i = [0 : 15]) translate([bx0 + 1.5 + i * (board_l - 3) / 15, -W / 2 + 0.4, floor_t + 6.6])
            rotate([90, 0, 0]) linear_extrude(0.6) text(str(i), size = 1.5, halign = "center");
    }
    // board posts
    for (x = [bx0 + 2, bx0 + board_l - 2], y = [by0 + 2, by0 + board_w - 2])
        translate([x, y, floor_t]) difference() {
            cylinder(d = 4, h = post_h);
            cylinder(d = 1.8, h = post_h + 1);       // M2 self-tap or a dab of glue
        }
    // GND bus groove: a raised rail with a channel, between the input wall and the board
    translate([cx0 + 1, cy0 + 3, floor_t]) difference() {
        cube([cav_l - 2, 2.4, 2]);
        translate([-1, 1.2, 1.4]) rotate([0, 90, 0]) cylinder(d = 1.0, h = cav_l + 2);
    }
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
        translate([L / 2, 5, lid_t - 0.5]) linear_extrude(1)
            text(str(ring, " MUX"), size = 4, halign = "center", font = "Liberation Sans:style=Bold");
        translate([L / 2, -1.5, lid_t - 0.5]) linear_extrude(1)
            text(ring == "OUTER" ? "-> ADC0  GP26" : ring == "CENTRAL" ? "-> ADC1  GP27" : "-> ADC2  GP28", size = 2.4, halign = "center");
        translate([L / 2, -7.5, lid_t - 0.5]) linear_extrude(1)
            text(str(labels[0], "-", labels[len(labels) - 1], " = CH 0-", len(labels) - 1), size = 2.6, halign = "center");
    }
}

module board_dummy() {
    color("royalblue") translate([bx0, by0, floor_t + post_h]) cube([board_l, board_w, board_t]);
    color("black") translate([bx0 + board_l / 2 - 4, by0 + board_w / 2 - 4, floor_t + post_h + board_t]) cube([8, 8, 1.4]);
    for (i = [0 : 15]) color("gold") translate([bx0 + 1.5 + i * (board_l - 3) / 15, by0 + 1.5, floor_t + post_h + board_t]) cylinder(d = 1.2, h = 0.3);
    for (i = [0 : 7]) color("gold") translate([bx0 + 4 + i * 4.5, by0 + board_w - 1.5, floor_t + post_h + board_t]) cylinder(d = 1.2, h = 0.3);
    color("silver") translate([cx0 + 1, cy0 + 4.2, floor_t + 1.4]) rotate([0, 90, 0]) cylinder(d = 0.8, h = cav_l - 2);
    for (i = [0 : len(labels) - 1]) color("green")
        translate([bx0 + 1.5 + i * (board_l - 3) / 15, -W / 2 - 8, floor_t + 4]) rotate([-90, 0, 0]) cylinder(d = 1.2, h = 8 + wall + in_margin);
    for (j = [0 : 6]) color(j == 0 ? "green" : j < 5 ? "blue" : j == 5 ? "orange" : "black")
        translate([cx0 + cav_l - 6, -3.6 + j * 1.2, floor_t + 4]) rotate([0, 90, 0]) cylinder(d = 1.0, h = 18);
}

if (part == "base") base();
else if (part == "lid_print") translate([0, 0, lid_t]) rotate([180, 0, 0]) lid();   // flat top on the bed
else if (part == "lid") lid();
else if (part == "assembly") { color("whitesmoke") base(); if (show_board) board_dummy(); }
else if (part == "exploded") { color("whitesmoke") base(); if (show_board) board_dummy();
                               color("lightsteelblue") translate([0, 0, H + 14]) lid(); }
