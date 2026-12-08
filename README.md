# Lineout Sim

Tracks a hooker's lineout throw in flight with two high-speed cameras, rebuilds the flight in 3D and
carries it on to the jumper: release speed, launch angle, release timing and where the ball arrives.
It is a separate product from the Lineout Menu Builder and shares no code with it. The builder can
later send each week's calls here through an export file (see `docs/import-format.md`).

## What is here (virtual test bench)

| Folder | What it does |
| --- | --- |
| `sim/physics.py` | Rugby ball flight: gravity, drag, spiral and wobble; random realistic throws including the hooker's arm action and his own aim and power errors |
| `sim/camera.py` | Two virtual 300 fps, 720 x 540 mono cameras with lens distortion, noise, motion blur, lighting flicker, a cluttered gym and IR lighting beside each camera |
| `sim/calib.py` | Calibration done as in a gym: an A0 checkerboard (120 mm squares, orientation dot) at 25 positions, plus one board held at a measured spot in the lane |
| `tracker/pipeline.py` | The tracker. It sees only images, frame times and the estimated calibration: finds the ball, triangulates, finds where free flight starts, fits the flight, reports |
| `bench/run.py` | Accuracy run: N random throws, tracker output compared with the true flight |
| `bench/video.py` | Investor video frames for one throw |
| `docs/import-format.md` | The weekly-menu file Lineout Sim reads (for a future "Export to Lineout Sim" button) |

## Results (simulation, 150 throws per setup, jumpers 6–15 m)

| Measure (median / 95% of throws) | Board only | With line-up step |
| --- | --- | --- |
| Catch point at the jumper | 18 cm / 27 cm | 2.8 cm / 5.7 cm |
| Height at the catch | 1.3 cm / 4.9 cm | 1.1 cm / 5.1 cm |
| Release timing | 4.5 ms / 11 ms | 3.4 ms / 11 ms |
| Ball speed | 0.04 m/s | 0.05 m/s |
| Launch angle | 0.14° | 0.10° |
| Throws tracked | 150/150 | 150/150 |

The board-only error is almost all a 1.2° sideways lean from placing the anchor board by tape measure.
The line-up step (two floor markers on the line of touch, 5 m apart) squares the cameras to the
lineout to about 0.1°, and the sideways error drops from 18 cm to about 2 cm.

## Not proven yet

- Real footage: hands, other players and gym lighting in the frame.
- Real ball flight: spiral lift and wobble beyond the drag model (drag itself varied ±20% in the test).
- Camera timing: the test assumes a hardware trigger fires both cameras together.
- Spin rate from the ball's panels (stretch goal).

## Run it

```
pip install -r requirements.txt
python3 -m bench.run --throws 150 --anchor-deg 0.1 --anchor-cm 0.5 --out out/bench.json
python3 -m bench.video --seed 200074 --out out/frames
```

## Next with real hardware

1. Two global-shutter cameras (300 fps class, with a Python SDK) on a hardware trigger, IR floodlights.
2. Calibration with a ChArUco board, plus the two-marker line-up.
3. Film 50+ real throws; tune detection; compare against the wall sensor.
4. Live mode: send each throw's result to the throwing trainer.

## Camera options (simulation, 100 throws each, line-up step done, 8 December 2026)

| Camera setup | Ball at the jumper (median / 95%) | Release timing (median) | Ball speed error |
| --- | --- | --- | --- |
| Daheng 0.4 MP, 300 fps, hardware trigger, separate lens | 4.1 cm / 7.0 cm | 3.6 ms | 0.05 m/s |
| Arducam OV9281 1 MP, 100 fps, hardware trigger, lens fitted | 1.1 cm / 4.4 cm | 3.6 ms | 0.05 m/s |
| ELP AR0234 1280×720, 200 fps, no trigger, software sync | 14.5 cm / 38.2 cm | 4.3 ms | 0.22 m/s |
| ELP AR0234 1280×720, 200 fps, no trigger, no sync | 12.0 cm / 26.0 cm | 4.1 ms | 0.27 m/s |

Firing both cameras at the same instant matters far more than frame rate: without a trigger, each frame's
time is only known to about 1 ms, and that error grows over the 5–15 m to the jumper. More pixels on the
ball (1 MP) beat more frames (300 fps) because the flight model fits all frames together. Not modelled:
MJPEG compression on USB webcams, and the higher noise of the Arducam's small sensor.

Run with: `LS_W=1280 LS_H=800 LS_F=914 python3 -m bench.run --fps 100 --sync-jitter-ms 0.05 ...`
(free-running cameras: `--free-run --ts-jitter-ms 1 [--interp]`).
