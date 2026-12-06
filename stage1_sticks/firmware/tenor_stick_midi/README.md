# tenor_stick_midi: BLE MIDI stick firmware, gyro on (6 Dec 2026)

To the owner's brief (`stage1_sticks/hardware/butt_housing/BRIEF.md`), with the gyro on and
the latency cut. "Seeed XIAO nRF52840 Sense" (Seeed nRF52 Boards 1.1.13): 125.1 kB, 15 % of
flash. Running on the board: advertises as TenorStick-L with the BLE MIDI service; sample rate
measured. Hits not yet tested.

- Set `STICK_SIDE` to `'L'` (TenorStick-L, note 60) or `'R'` (TenorStick-R, note 62) and flash:
  `arduino-cli compile --upload -p <port> --fqbn Seeeduino:nrf52:xiaonRF52840Sense .`
- **Connect on a Mac:** Audio MIDI Setup > Window > Show MIDI Studio > Bluetooth (the icon) >
  Connect TenorStick-L. It then appears as a MIDI input in any DAW or GarageBand.
- Hold the stick still for half a second at power-on (gyro bias); a green flash means it's ready,
  a blue flash is a hit, a red flash means it's going to sleep (3 min idle). Shake to wake.

## What it does
- IMU registers driven directly over Wire1 at 400 kHz (as in M1): accel +-16 g, gyro +-2000 dps,
  both **1.66 kHz**; one 12-byte burst read per sample. Measured on the board: 1655 Hz, 0-6
  samples a second lost (~0.3 %).
- Timing from TIMER3 at 1 MHz: the core's `micros()` only steps every ~0.98 ms (RTOS tick).
- Mahony orientation filter; gyro bias from boot, then tracked whenever the stick is still.
- Hit: net acceleration (gravity removed using the orientation) > 2.8 g **and** a rise of at
  least 1.5 g over the previous 3 samples (`SPIKE_G`): impacts rise that fast, shakes don't.
  Note On one sample later (`VEL_SAMPLES` = 2, +0.6 ms), velocity the harder of the swing speed
  (peak |gyro| over the ~10 ms before impact, 150 dps -> 20, 1800 dps -> 127) and the impact g
  so far (2.8 g -> 20, 25 g -> 127), so wrist taps with little swing still read hard. 35 ms
  lockout. Rebounds: within 80 ms of a hit, one under 30 % of its peak g plays nothing
  (`BOUNCE_MS`, `BOUNCE_FRAC`; its HitDetail has velocity 0). Note Off after 25 ms. All `#define`s at the top.
- Live check: `python3 stage1_sticks/host/stick_monitor.py 60` prints every note and HitDetail
  (disconnect the stick in Audio MIDI Setup first). First test on the board, 6 Dec: velocity
  20-127 following the swing; shakes triggered too (now rejected by the spike test). Second
  test: 34 hits instead of 278, wrist taps 104-127; hard taps saturated at 16 g and rebounds
  45-77 ms after hard hits played soft notes (now: 25 g scale, rebound test).
- 3.5 ms after the trigger, a 27-byte **HitDetail** notify on service
  `19B10010-E8F2-537E-4F6C-D104768A1214`, characteristic `...0011...`: `t_us u32, note u8,
  velocity u8, peak_net_mg u16, peak_gyro_dps u16, swing_dps u16, q[4] i16 (w x y z, x 10000),
  gyro_raw[3] i16 (70 mdps/LSB), missed u8`. For note-by-orientation (M6), drift (M5) and
  tuning the velocity curve; `pickNote()` is the hook.
- Debug build (prints rate and hits on USB serial):
  `arduino-cli compile --build-property "compiler.cpp.extra_flags=-DDEBUG_SERIAL=1" ...`

## Latency
Trigger to radio is about 1.5 ms: one 0.6 ms sample to the trigger, one more for the
impact g, plus the ~0.4 ms read, and the Note
On is the first thing sent. Then up to one BLE connection interval: the firmware asks for
7.5 ms, but macOS and iOS usually grant 11.25-15 ms to MIDI peripherals, so expect ~6-16 ms
trigger-to-host. The rest is the host's audio buffer (use 64-128 samples). Going lower needs
our own receiver dongle (planned when the new XIAOs arrive).
