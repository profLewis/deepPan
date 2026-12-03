# Sound tools

Part of [deepPan](../README.md). Synthesis, sampling and analysis tools shared by every stage: they make the sounds that the sticks and the printed pan trigger. The browser versions (the [Pan Player](https://proflewis.github.io/deepPan/player.html) and the [Sound Designer](https://proflewis.github.io/deepPan/synth.html)) live at the repo root, because they make up the website.

## Sound design

The synthesizer generates realistic steel pan tones using additive synthesis with 14 adjustable parameters:

| Group | Parameters |
|-------|-----------|
| **Envelope** | Attack, Decay, Sustain, Release |
| **Harmonics** | Fundamental, 2nd/3rd/4th Harmonic, Sub Bass |
| **Character** | Detune, Filter Cutoff, Brightness |
| **Output** | Duration, Volume |

Five built-in presets: Default, Bright, Mellow, Bell, and Pluck.

### Interactive Tools

- **[Pan Player](https://proflewis.github.io/deepPan/player.html)** — Click notes to hear them, sequence playback, 4 visualization modes
- **[Sound Designer](https://proflewis.github.io/deepPan/synth.html)** — Real-time synthesis with 14 parameter sliders and 5 presets
- **[Google Colab](https://colab.research.google.com/github/profLewis/deepPan/blob/main/deepPan_Colab.ipynb)** — Run the synthesizer in the cloud with no installation

### Command-Line Tools

```bash
# Generate all sound samples
python sound/generate_sounds.py       # run from the repo root: writes sounds/ for the web player

# Use a preset
python sound/generate_sounds.py --preset bright

# Play a melody
./sound/deepPanPlay "C4 E4 G4 C5"

# Analyze a WAV file to extract parameters
python sound/analyze_audio.py sample.wav --output params.json
```

## Files

| File | What |
| --- | --- |
| `generate_sounds.py` | Additive synthesis of all 29 notes (uses `calibration.json`) |
| `calibration.json` | Per-note synthesis parameters |
| `analyze_audio.py` | Extracts synthesis parameters from a WAV |
| `synth_pygame.py` | Native sound designer |
| `midi_sampler.py` | Plays MIDI with downloaded steel pan samples |
| `deepPanPlay` | Command-line melody player (looks in `sound/sounds/`, then `sounds/` at the root) |
| `samples/` | Seed sample (Steel-Drum-C4.wav + params) |
| `steel_pan_demo.mid` | Demo MIDI file |
