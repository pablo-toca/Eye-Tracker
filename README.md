# Face Controller (eye tracker)

Hands-free computer control with just a webcam: gaze cursor, blink / dwell clicks,
head-tilt volume control and a magnet that snaps the cursor to buttons.
Built for people who can't comfortably use a mouse or keyboard.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe FaceLandmarker]
    B --> C[Gaze mapping<br/>quadratic + eye-appearance model]
    B --> D[Head fine adjust<br/>+ fixation filter]
    C --> E[Cursor<br/>~100 px mean error]
    D --> E
    E --> F[Magnet<br/>snaps to buttons and links<br/>Windows UI Automation]
    F --> G[Scan mode<br/>cycles close buttons]
    G --> H[Blink / dwell clicks]
    H -.->|learns from clicks| C
    B --> I[Posture-change detector]
    I -->|warns| J[Quick re-anchor<br/>5 points, key V]
    J --> C
```

## Control panel
`tracker_panel.py` is a window to run everything without keys or editing code:
start / stop, Calibrate, Recenter, Re-anchor, Accuracy test, Pause, switches for every feature,
and sliders for the blink thresholds, scan timings, magnet radius and cursor smoothing.
Changes apply live and are saved to `panel_settings.json`. It shows an animated iris that blinks with you
and a gaze map with the trail of your real gaze. Try it without a camera: `py tracker_panel.py --demo running`.

![Control panel](docs/panel.png)

## Features
- Gaze cursor: MediaPipe FaceLandmarker + regularised quadratic mapping, blended with an eye-appearance model.
- Magnet to buttons and links (Windows UI Automation) with an on-screen highlight of the chosen target.
- Scan mode: in a group of 2-3 close buttons the cursor cycles through them (nearest first); it pauses while you blink or click.
- Learns from your clicks (only small, unambiguous buttons) to improve the posture compensation.
- Posture-change detector, quick 5-point re-anchor (V) and pose compensation learned from R / V.
- Double blink = left click, long blink = right click, eyes closed 2 s = pause.
- Head tilt = volume up / down.

## Accuracy (honest numbers)
A normal webcam gives roughly 100 px of mean error in good light (hardware eye trackers: ~30 px).
Diffuse light from the front and the camera slightly below eye level help the most.

## Install
Python 3.9+ and a webcam.

    pip install -r requirements.txt
    py tracker_panel.py        # control panel (recommended)
    py Tracker_ojos.py         # or run the tracker directly, keys only

On Windows you can also double-click `Open panel.bat`.

`face_landmarker.task` (MediaPipe Face Landmarker, Apache 2.0) must be in the same folder.
The magnet needs `uiautomation` and only works on Windows.

## Keys
| Key | Action |
|-----|--------|
| C | Full calibration (~55 s) |
| R | Recenter (quick drift fix) |
| V | Quick re-anchor (5 points, scale + offset) |
| T | Accuracy test (9 points) |
| G | Apply the gain suggested by the last test |
| N | Magnet on / off |
| B | Scan through groups of close buttons on / off |
| F / H | Fixation filter / head fine adjust |
| P / A / D | Pause / actions / dwell click |
| Q | Quit |

Tip: calibrate (C), run T, press G once, and use R or V when the posture warning appears.

## Tests
    pip install pytest
    py -m pytest

## Privacy
Everything is processed in memory. No images are saved or sent anywhere.
Calibration files stay on your machine (see `.gitignore`).

## License
MIT (add a LICENSE file). The eye-appearance model is an independent implementation; no code is copied from RealEye (AGPL).