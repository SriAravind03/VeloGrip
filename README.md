# VeloGrip — Hand-Gesture Racing Controller

**Turn your webcam and two hands into a virtual steering wheel.** VeloGrip lets you control compatible PC racing games using hand tracking—no physical steering wheel required.

## Preview and calibration

Run `python hand_steering.py --preview` first. The HUD shows the controls without initializing a keyboard controller. Use `--camera 1` for a second webcam and `--keys wasd` for alternate bindings. Press C with both hands visible to center the wheel. Quit preview and restart without `--preview` to enable game input. If the camera stream stops, the app releases held controls and exits.

Run `python -m unittest -v` for tests with simulated inputs and camera failures. These checks require OpenCV and never open a real camera.

## Features

- **Gesture steering:** Tilt both hands as if holding a steering wheel. The angle between your hands controls left and right steering.
- **Accelerate:** Pinch your right thumb and index finger.
- **Brake / reverse:** Pinch your left thumb and index finger.
- **Live calibration:** Press `C` to set your current hand angle as the steering center.
- **Pause and resume:** Press `Space` to stop or resume keyboard input.
- **Hand-label correction:** Press `X` if the displayed left/right labels are reversed.
- **Live tracking thresholds:** Press `]` to raise and `[` to lower detection/tracking confidence.
- **On-screen HUD:** View hand tracking, steering state, pedal state, confidence values, and FPS.
- **Safe key release:** Held keys are released when quitting or when the application exits.

## How it works

VeloGrip uses MediaPipe Hand Landmarker to track 21 landmarks on each hand.

1. The angle of the line between the two hand centers controls steering.
2. The normalized distance between the thumb tip and index-finger tip detects pinching.
3. Right-hand pinching maps to acceleration; left-hand pinching maps to braking.
4. OpenCV displays the webcam feed and the live status HUD.
5. `pynput` sends the configured keyboard inputs to the active game.

The controller deliberately uses 2D gestures rather than estimating hand depth from a single webcam.

## Requirements

- Python 3.9 or newer (use a version supported by your installed MediaPipe release).
- A webcam.
- Windows, macOS, or Linux desktop with camera access.
- A racing game that accepts the configured keyboard controls.

## Installation

Clone the repository:

```bash
git clone https://github.com/SriAravind03/velogrip-hand-gesture-racing.git
cd velogrip-hand-gesture-racing
```

Create and activate a virtual environment (recommended):

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run VeloGrip:

```bash
python hand_steering.py
```

On first launch, the app downloads the MediaPipe hand-landmark model (`hand_landmarker.task`) into the project directory. An internet connection is required for this one-time download.

If automatic download fails, download the model from the official MediaPipe model URL and save it beside `hand_steering.py`:

<https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task>

## Controls

| Gesture / Key | Action |
|---|---|
| Tilt both hands | Steer left or right |
| Pinch right thumb + index finger | Accelerate |
| Pinch left thumb + index finger | Brake / reverse |
| `C` | Recalibrate steering center |
| `Space` | Pause / resume keyboard input |
| `X` | Toggle left/right hand-label correction |
| `[` | Lower detection and tracking thresholds |
| `]` | Raise detection and tracking thresholds |
| `Q` or `Esc` | Quit and release held keys |

## Configuration

Open `hand_steering.py` and edit the `CONFIG` dictionary:

| Setting | Purpose |
|---|---|
| `camera_index` | Webcam index (`0`, `1`, `2`, etc.) |
| `frame_width`, `frame_height` | Camera capture resolution |
| `key_scheme` | `"arrows"` or `"wasd"` |
| `swap_hands` | Initial left/right hand-label correction |
| `steer_enter_deg`, `steer_exit_deg` | Steering activation and release thresholds |
| `smoothing_alpha` | Steering smoothing |
| `pinch_enter`, `pinch_exit` | Pinch activation and release thresholds |
| `min_detection_confidence` | Initial hand-detection threshold |
| `min_tracking_confidence` | Initial hand-tracking threshold |
| `show_hud` | Enable or disable the status overlay |
| `mirror_display` | Mirror the webcam preview |

The default key mapping is arrow keys. Change `key_scheme` to `"wasd"` if your game uses W/A/S/D.

## Troubleshooting

- **Camera does not open:** Check camera permissions and try another `camera_index`.
- **Hands are not detected reliably:** Improve lighting, keep both hands in frame, and adjust confidence with `[` / `]`.
- **Left and right labels look reversed:** Press `X` and check the labels shown over your hands.
- **Steering is too sensitive:** Increase `steer_enter_deg`; adjust `steer_exit_deg` to keep it lower than the enter threshold.
- **Gas or brake triggers too easily:** Lower the `pinch_enter` threshold and keep `pinch_exit` above it.
- **Game ignores the controls:** Some games, especially anti-cheat-protected titles, may reject synthetic keyboard events. Use only with games that permit keyboard automation.

## Project structure

```text
velogrip-hand-gesture-racing/
├── hand_steering.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Safety and responsible use

Use VeloGrip while seated and keep your hands clear of moving objects. Test the controls in a safe, non-competitive environment before playing. Keyboard automation may be restricted by some games; respect each game's terms and anti-cheat rules.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
