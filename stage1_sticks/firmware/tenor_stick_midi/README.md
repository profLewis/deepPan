# tenor_stick_midi: BLE MIDI stick firmware, gyro on (6 Dec 2026)

To the owner's brief (`stage1_sticks/hardware/butt_housing/BRIEF.md`), with the gyro on.
Compiles for "Seeed XIAO nRF52840 Sense" (Seeed nRF52 Boards 1.1.13): 124.6 kB, 15 % of flash.
Not yet run on hardware.

- Set `STICK_SIDE` to `'L'` (TenorStick-L, note 60) or `'R'` (TenorStick-R, note 62) and flash:
  `arduino-cli compile --upload -p <port> --fqbn Seeeduino:nrf52:xiaonRF52840Sense .`
- **Connect on a Mac:** Audio MIDI Setup > Window > Show MIDI Studio > Bluetooth (the icon) >
  Connect TenorStick-L. It then appears as a MIDI input in any DAW or GarageBand.
- Hold the stick still for half a second at power-on (gyro bias); a green flash means it's ready,
  a blue flash is a hit, a red flash means it's going to sleep (3 min idle). Shake to wake.

## What it does
- IMU registers driven directly over Wire1 at 400 kHz (as in M1): accel +-16 g, gyro +-2000 dps,
  both 833 Hz; one 12-byte burst read per sample.
- Mahony orientation filter; gyro bias from boot, then tracked whenever the stick is still.
- Hit: net acceleration (gravity removed using the orientation) > 2.8 g, peak over 3.5 ms ->
  velocity 20-127 (linear to 16 g), 35 ms lockout, Note Off after 25 ms. All `#define`s at the top.
- After each Note On, a 25-byte **HitDetail** notify on service `19B10010-E8F2-537E-4F6C-D104768A1214`,
  characteristic `...0011...`: `t_us u32, note u8, velocity u8, peak_net_mg u16, peak_gyro_dps u16,
  q[4] i16 (w x y z, x 10000), gyro_raw[3] i16 (70 mdps/LSB), missed u8`. This is what the
  host needs to choose the note by orientation (M6) and track drift (M5); `pickNote()` is the hook.

## Latency
Trigger to radio is about 3.5 ms (the brief's peak window, ~3 samples) + <1 ms, then up to one
BLE connection interval. The firmware asks for 7.5 ms; macOS and iOS usually grant 11.25-15 ms
to MIDI peripherals, so expect ~10-20 ms trigger-to-sound. To go lower, shorten `PEAK_WINDOW_US`
(1.2 ms = 1 sample, velocity from a less certain peak).
