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
| `sim/passing.py` | Passing mode: realistic spiral passes (released from the hip, 5–15 m, good and wobbly), and the same cameras on lower stands |
| `trainer/passing.html` | The passing screen for the wall: a receiver runs a line, calls for the ball, and every pass is scored at his hands |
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

## Passing (simulation, 150 passes, receivers 5–15 m, tight spirals to wobblers)

| Measure (median / 95% of passes) | Result |
| --- | --- |
| Ball at the receiver's hands | 4.2 cm / 10.4 cm |
| …passes of 5–8 m | 2.2 cm / 3.4 cm |
| …passes of 11–15 m | 7.0 cm / 13.1 cm |
| Release timing | 3.4 ms / 8 ms |
| Ball speed | 0.04 m/s |
| Passes tracked | 150/150 |

Most of the remaining error is height on long passes: a wobbling pass drags more than the tracker
assumes, and that shows up as a few centimetres of drop over 12 m or more. Spin from the panels
would remove most of it.

### The passing screen

Open `trainer/passing.html` full screen on the projector. Space starts and stops a set, S opens settings and results.

- **Drills:** standing receiver, running line, pressure (release inside a window after his call), game mix.
- **Both hands:** passing left, passing right or both; the results split left against right.
- **Scoring is at his hands, not on the wall.** The wall hit is carried on to the receiver's distance,
  so the passer learns to lead a running man. Results: on the money (within 22 cm), catchable, behind him,
  too far in front, high, low, too slow.
- **Inputs:** the wall sensor calls `SIM_HIT(x, y)` (metres from the wall's left edge and the floor) or posts
  `{type: 'sim-hit', x, y}`; the cameras call `SIM_PASS({z, y, t, speed, spin})` with the flight at the
  receiver. A click or tap on the screen stands in for the sensor when testing.
- Session results save as CSV.

## Not proven yet

- Real footage: hands, other players and gym lighting in the frame.
- Real ball flight: spiral lift and wobble beyond the drag model (drag itself varied ±20% in the test).
- Camera timing: the test assumes a hardware trigger fires both cameras together.
- Spin rate from the ball's panels (stretch goal).

## Run it

```
pip install -r requirements.txt
python3 -m bench.run --throws 150 --anchor-deg 0.1 --anchor-cm 0.5 --out out/bench.json
python3 -m bench.run --mode pass --throws 150 --anchor-deg 0.1 --anchor-cm 0.5 --out out/bench_pass.json
python3 -m bench.video --seed 200074 --out out/frames
```

## Next with real hardware

1. Two global-shutter cameras (300 fps class, with a Python SDK) on a hardware trigger, IR floodlights.
2. Calibration with a ChArUco board, plus the two-marker line-up.
3. Film 50+ real throws; tune detection; compare against the wall sensor.
4. Live mode: send each throw's result to the throwing trainer.
