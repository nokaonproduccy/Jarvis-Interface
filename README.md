# JARVIS Gesture Interface

A webcam-controlled prototype for manipulating holographic 3D objects in real time. Hand landmarks are estimated with MediaPipe, interpreted as gestures, and used to update a Pygame renderer. Rotation uses a 3D rotation matrix and velocity damping; the cube uses perspective projection and depth-sorted translucent faces.

This edition is an AI-assisted reconstruction of the February 2026 prototype, not the recovered original source.

## Setup

Use Python 3.10–3.12 on a platform supported by MediaPipe 0.10.21.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On Windows, activate with `.venv\Scripts\activate` instead. Allow webcam access when prompted. The application processes webcam frames locally and does not save them.

## Controls

| Gesture | Action |
| --- | --- |
| Left thumb and index finger | Change object size |
| Move right hand | Rotate with inertia |
| Both index fingers extended, other fingers curled | Select cube |
| Both hands open | Select sphere |
| Both hands closed | Toggle object lock |

Hold selection or lock gestures for about half a second. Keyboard alternatives: `1` cube, `2` sphere, `Space` lock, `Esc` exit. A gesture selection overrides resizing and rotation while held.

## Files

- `main.py`: webcam input, gesture state, rendering and event loop.
- `geometry.py`: rotation and perspective projection.
- `requirements.txt`: dependencies.

The geometry has been checked independently; camera tracking and window rendering need testing on a machine with the dependencies installed and a webcam.
