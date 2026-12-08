"""Virtual test bench: simulate throws, film them with the virtual cameras, track them, and
compare the tracker's answers with the true flight.

  python3 -m bench.run --throws 200            accuracy run, writes out/bench.json
"""
import argparse, json, time, sys
from multiprocessing import Pool
import numpy as np

from sim.physics import random_throw
from sim.camera import default_rig
from sim.calib import simulate_calibration
from tracker import pipeline as T

FPS = 300.0
PERSON = (-0.25, 0.0, 0.0)          # the hooker, standing just behind the release point


def film(throw, cams, rng, fps=FPS, t_after=0.40, sync_jitter=0.0, free_run=False, ts_jitter=0.0):
    """Frames from each camera, from before the throw until the ball has left the cameras' view.

    Hardware trigger: both cameras expose together (give or take sync_jitter) and share frame times.
    Free-running (no trigger, e.g. USB webcams): each camera starts at its own random point in the frame
    period, and the computer only knows each frame's time from its own clock (ts_jitter of noise).
    Returns the frame times the software believes, per camera, and the frames."""
    n = int((throw.t_release + t_after) * fps)
    base = np.arange(n) / fps
    times_out, out = [], []
    for cam in cams:
        if free_run:
            actual = base + rng.uniform(0, 1 / fps)
            believed = actual + rng.normal(0, ts_jitter, n) if ts_jitter else actual
        else:
            actual = base + (rng.normal(0, sync_jitter) if sync_jitter else 0.0)   # trigger timing error, per camera
            believed = base
        out.append([cam.render(throw, t, rng, person=PERSON) for t in actual])
        times_out.append(believed)
    return times_out, out


def truth(throw):
    sp = float(np.linalg.norm(throw.v0)); v = throw.v0
    pc, tc = throw.crossing(throw.jumper_x)
    return dict(t_release=throw.t_release, speed=sp, launch_deg=float(np.degrees(np.arcsin(v[1] / sp))),
                direction_deg=float(np.degrees(np.arctan2(v[2], v[0]))), catch_point=pc,
                t_catch=throw.t_release + tc, jumper_x=throw.jumper_x)


def run_one(args):
    seed, cal, opts = args
    rng = np.random.default_rng(seed)
    throw = random_throw(rng)
    cams = default_rig()
    fps = opts.get('fps', FPS)
    (tA, tB), (fa, fb) = film(throw, cams, rng, fps=fps, sync_jitter=opts.get('sync_jitter', 0.0),
                              free_run=opts.get('free_run', False), ts_jitter=opts.get('ts_jitter', 0.0))
    times = tA
    detA, detB = T.detect(fa, tA), T.detect(fb, tB)
    ts, X = (T.triangulate_async if opts.get('interp') else T.triangulate)(cal, detA, detB)
    tr = truth(throw)
    try:
        fit = T.fit_flight(ts, X)
        r = T.report(fit, throw.jumper_x)
    except Exception as e:
        return dict(seed=seed, ok=False, error=str(e), truth=_j(tr))
    err = dict(
        catch_up_cm=100 * (r['catch_point'][1] - tr['catch_point'][1]),
        catch_side_cm=100 * (r['catch_point'][2] - tr['catch_point'][2]),
        catch_time_ms=1000 * (r['t_catch'] - tr['t_catch']),
        release_time_ms=1000 * (r['t_release'] - tr['t_release']),
        speed_ms=r['speed'] - tr['speed'],
        launch_deg=r['launch_deg'] - tr['launch_deg'],
        direction_deg=r['direction_deg'] - tr['direction_deg'])
    err['catch_cm'] = float(np.hypot(err['catch_up_cm'], err['catch_side_cm']))
    return dict(seed=seed, ok=True, truth=_j(tr), est=_j(r), err=_j(err),
                frames=len(times), seenA=sum(d is not None for d in detA), seenB=sum(d is not None for d in detB))


def _j(d):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--throws', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--anchor-deg', type=float, default=1.0)
    ap.add_argument('--anchor-cm', type=float, default=1.0)
    ap.add_argument('--sync-jitter-ms', type=float, default=0.0)
    ap.add_argument('--fps', type=float, default=FPS)
    ap.add_argument('--free-run', action='store_true', help='no hardware trigger: cameras not in step')
    ap.add_argument('--ts-jitter-ms', type=float, default=0.0, help='noise on frame timestamps when free-running')
    ap.add_argument('--interp', action='store_true', help='software sync: interpolate camera B to camera A frame times')
    ap.add_argument('--label', default='')
    ap.add_argument('--out', default='out/bench.json')
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    A, B = default_rig()
    cal = simulate_calibration(A, B, rng, anchor_pos_err=a.anchor_cm / 100, anchor_rot_err_deg=a.anchor_deg)
    calj = {k: v for k, v in cal.items() if k != 'shots'}
    opts = dict(sync_jitter=a.sync_jitter_ms / 1000, fps=a.fps, free_run=a.free_run, ts_jitter=a.ts_jitter_ms / 1000, interp=a.interp)
    t0 = time.time()
    jobs = [(a.seed * 100000 + i, calj, opts) for i in range(a.throws)]
    with Pool(a.procs) as p:
        res = []
        for i, r in enumerate(p.imap(run_one, jobs)):
            res.append(r)
            if (i + 1) % 10 == 0:
                print(f'{i + 1}/{a.throws} throws, {time.time() - t0:.0f} s', file=sys.stderr, flush=True)
    summary = summarise(res)
    summary['setup'] = dict(label=a.label, free_run=a.free_run, ts_jitter_ms=a.ts_jitter_ms, interp=a.interp, image=[__import__('sim.camera', fromlist=['W']).W, __import__('sim.camera', fromlist=['H']).H], throws=a.throws, anchor_deg=a.anchor_deg, anchor_cm=a.anchor_cm, sync_jitter_ms=a.sync_jitter_ms,
                            calibration_rms_px=cal['rms'], calibration_views=cal['views'], fps=a.fps)
    json.dump(dict(summary=summary, throws=res), open(a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


def summarise(res):
    ok = [r for r in res if r['ok']]
    out = dict(tracked=f"{len(ok)}/{len(res)}")
    if not ok:
        return out
    for k in ['catch_cm', 'catch_up_cm', 'catch_side_cm', 'release_time_ms', 'catch_time_ms', 'speed_ms', 'launch_deg', 'direction_deg']:
        v = np.array([r['err'][k] for r in ok])
        out[k] = dict(mean=round(float(v.mean()), 2), median_abs=round(float(np.median(np.abs(v))), 2),
                      p95_abs=round(float(np.percentile(np.abs(v), 95)), 2), max_abs=round(float(np.abs(v).max()), 2))
    return out


if __name__ == '__main__':
    main()
