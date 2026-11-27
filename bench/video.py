"""Investor video of one simulated throw: both camera views (10x slow motion) with the tracker's
detections, and a side view that builds the 3D flight and carries it on to the jumper.

  python3 -m bench.video --seed 100007 --out out/frames
Frames are written as JPEGs; ffmpeg turns them into the video.
"""
import argparse, os, json
import numpy as np
import cv2

from sim.physics import random_throw
from sim.camera import default_rig
from sim.calib import simulate_calibration
from tracker import pipeline as T
from bench.run import film, truth

W, H = 1920, 1080
GOLD, WHITE, GREY, GREEN, RED = (5, 183, 242), (255, 255, 255), (150, 150, 150), (113, 204, 46), (60, 76, 231)
FONT = cv2.FONT_HERSHEY_DUPLEX


def put(img, text, org, scale=0.8, col=WHITE, th=1):
    cv2.putText(img, text, org, FONT, scale, col, th, cv2.LINE_AA)


class Side:
    """Side view: x 0..16 m down the line, height 0..5 m."""
    def __init__(self, x0=40, y0=650, w=1840, h=400):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.sx = w / 17.0; self.sy = h / 5.2
    def P(self, x, y):
        return int(self.x0 + (x + 0.8) * self.sx), int(self.y0 + self.h - y * self.sy)
    def base(self, img, jumper_x, catch):
        cv2.rectangle(img, (self.x0, self.y0), (self.x0 + self.w, self.y0 + self.h), (28, 26, 22), -1)
        g0, g1 = self.P(-0.8, 0), self.P(16.2, 0)
        cv2.line(img, g0, g1, (90, 140, 70), 3)
        for m, lab in ((5, '5 m'), (15, '15 m')):
            p = self.P(m, 0); cv2.line(img, p, (p[0], p[1] - 10), WHITE, 2); put(img, lab, (p[0] - 18, p[1] + 26), 0.6, GREY)
        # hooker
        hx = self.P(-0.25, 0); cv2.line(img, hx, (hx[0], hx[1] - int(1.85 * self.sy)), (180, 180, 180), 6)
        put(img, 'hooker', (hx[0] - 30, hx[1] + 26), 0.6, GREY)
        # lifted jumper
        jx = self.P(jumper_x, 0); top = int(1.35 * self.sy)
        cv2.line(img, (jx[0], jx[1] - top), (jx[0], jx[1] - top - int(1.9 * self.sy)), (200, 170, 120), 7)
        cv2.line(img, (jx[0] - 14, jx[1]), (jx[0] - 14, jx[1] - top), (150, 130, 90), 5)
        cv2.line(img, (jx[0] + 14, jx[1]), (jx[0] + 14, jx[1] - top), (150, 130, 90), 5)
        c = self.P(catch[0], catch[1]); cv2.circle(img, c, 16, WHITE, 2)
        put(img, 'jumper', (jx[0] - 32, jx[1] + 26), 0.6, GREY)
        put(img, 'Side view, to scale', (self.x0 + 14, self.y0 + 30), 0.7, GREY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--cal-seed', type=int, default=2)
    ap.add_argument('--anchor-deg', type=float, default=0.1)
    ap.add_argument('--out', default='out/frames')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        os.remove(os.path.join(a.out, f))
    rng = np.random.default_rng(a.cal_seed)
    A, B = default_rig()
    cal = simulate_calibration(A, B, rng, anchor_pos_err=0.005, anchor_rot_err_deg=a.anchor_deg)
    rng = np.random.default_rng(a.seed)
    throw = random_throw(rng)
    times, (fa, fb) = film(throw, (A, B), rng)
    detA, detB = T.detect(fa, times), T.detect(fb, times)
    ts, X = T.triangulate(cal, detA, detB)
    tr = truth(throw)
    full = T.report(T.fit_flight(ts, X), throw.jumper_x)
    side = Side()
    true_ts, true_ps, _ = throw.path()
    # progressive fits (what the system knows so far)
    fits = {}
    for i in range(len(ts)):
        if i >= 14 and (i % 5 == 0 or i == len(ts) - 1):
            try:
                fits[i] = T.fit_flight(ts[:i + 1], X[:i + 1])
            except Exception:
                pass
    n = len(times); k = 0
    trailA, trailB = [], []
    for fi in range(n):
        t = times[fi]
        img = np.full((H, W, 3), 14, np.uint8)
        for (frames, det, trail, x0) in ((fa, detA, trailA, 160), (fb, detB, trailB, 980)):
            cam = cv2.cvtColor(frames[fi], cv2.COLOR_GRAY2BGR)
            d = det[fi]
            if d is not None and t >= throw.t_release - 0.08:
                trail.append(d.uv)
            for p in trail[-40:]:
                cv2.circle(cam, (int(p[0]), int(p[1])), 2, GOLD, -1)
            if d is not None:
                cv2.circle(cam, (int(d.uv[0]), int(d.uv[1])), 22, GOLD, 2)
            cam = cv2.resize(cam, (780, 585))
            img[40:40 + 585, x0:x0 + 780] = cam
        put(img, 'Camera A - 300 fps', (176, 76), 0.8)
        put(img, 'Camera B - 300 fps', (996, 76), 0.8)
        side.base(img, throw.jumper_x, tr['catch_point'])
        # true flight, faint
        pts = [side.P(p[0], p[1]) for p in true_ps[::40] if p[0] <= throw.jumper_x + 0.05]
        for p in pts:
            cv2.circle(img, p, 1, (90, 90, 90), -1)
        # tracked 3D points so far
        seen = np.where(ts <= t + 1e-9)[0]
        for j in seen:
            cv2.circle(img, side.P(X[j, 0], X[j, 1]), 4, GOLD, -1)
        latest = max([i for i in fits if i <= (seen[-1] if len(seen) else -1)], default=None)
        lines = []
        if latest is not None:
            f = fits[latest]; r = T.report(f, throw.jumper_x)
            dt_end = r['t_catch'] - f.t_ref
            path = T.fly(f.p, f.v, np.linspace(r['t_release'] - f.t_ref, dt_end, 80))
            for p, q in zip(path[:-1], path[1:]):
                cv2.line(img, side.P(p[0], p[1]), side.P(q[0], q[1]), GREEN, 2, cv2.LINE_AA)
            cp = r['catch_point']; cv2.circle(img, side.P(cp[0], cp[1]), 7, GREEN, -1)
            up = 100 * (cp[1] - tr['catch_point'][1]); sd = 100 * (cp[2] - tr['catch_point'][2])
            lines = [f"Release speed {r['speed']:.1f} m/s", f"Launch angle {r['launch_deg']:.1f} deg",
                     f"Predicted catch: {abs(up):.0f} cm {'high' if up >= 0 else 'low'}, {abs(sd):.0f} cm {'right' if sd >= 0 else 'left'} of true",
                     f"Using {len(seen)} tracked points"]
        y = side.y0 + 70
        for L in lines:
            put(img, L, (side.x0 + 14, y), 0.75, WHITE); y += 34
        put(img, f"t = {1000 * (t - throw.t_release):+.0f} ms from release", (side.x0 + side.w - 380, side.y0 + 30), 0.7, GREY)
        cv2.imwrite(os.path.join(a.out, f'f{k:05d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92]); k += 1
    json.dump(dict(truth={kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in tr.items()},
                   est={kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in full.items()}),
              open(os.path.join(a.out, '..', 'video_throw.json'), 'w'), indent=1)
    print('frames', k)


if __name__ == '__main__':
    main()
