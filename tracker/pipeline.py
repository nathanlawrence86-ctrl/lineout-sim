"""The ball tracker. It only uses what a real system has: the camera images, their frame
times, the estimated calibration, and standard ball physics (gravity + nominal drag).
It never sees the true flight.

Steps
  1. detect   find the ball in each camera image (background subtraction, blob, ellipse centre)
  2. pair     triangulate the two views into 3D points, drop points that don't reproject well
  3. fit      find where free flight starts (the ball leaving the hooker's hands) and fit a
              gravity + drag flight to the free-flight points only
  4. report   release time, speed, launch angle, direction, and the flight carried on to the
              jumper's distance: the "virtual catch point"
"""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.optimize import least_squares

G = 9.81
K_DRAG = 0.5 * 1.2 * 0.20 * np.pi * 0.095 ** 2 / 0.43     # nominal spiral drag, per (m/s)^2


def _acc(v, k):
    return np.array([0.0, -G, 0.0]) - k * np.linalg.norm(v) * v


def fly(p, v, dts, k=K_DRAG, h=1e-3):
    """Positions at times dts (seconds after the state; may be negative), RK4."""
    dts = np.asarray(dts, float)
    out = np.empty((len(dts), 3))
    for sgn in (1, -1):
        idx = np.where(dts >= 0)[0] if sgn > 0 else np.where(dts < 0)[0]
        if len(idx) == 0:
            continue
        order = idx[np.argsort(sgn * dts[idx])]
        pp, vv, t = np.array(p, float), np.array(v, float), 0.0
        step = sgn * h
        for i in order:
            target = dts[i]
            while sgn * (target - t) > 1e-12:
                hh = step if sgn * (target - t) > h else target - t
                k1v, k1p = _acc(vv, k), vv
                k2v, k2p = _acc(vv + .5 * hh * k1v, k), vv + .5 * hh * k1v
                k3v, k3p = _acc(vv + .5 * hh * k2v, k), vv + .5 * hh * k2v
                k4v, k4p = _acc(vv + hh * k3v, k), vv + hh * k3v
                vv = vv + hh / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
                pp = pp + hh / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
                t += hh
            out[i] = pp
    return out


def fly_state(p, v, dt, k=K_DRAG, h=1e-3):
    """(position, velocity) after dt."""
    pp, vv, t, sgn = np.array(p, float), np.array(v, float), 0.0, np.sign(dt) or 1
    while sgn * (dt - t) > 1e-12:
        hh = sgn * h if sgn * (dt - t) > h else dt - t
        k1v, k1p = _acc(vv, k), vv
        k2v, k2p = _acc(vv + .5 * hh * k1v, k), vv + .5 * hh * k1v
        k3v, k3p = _acc(vv + .5 * hh * k2v, k), vv + .5 * hh * k2v
        k4v, k4p = _acc(vv + hh * k3v, k), vv + hh * k3v
        vv = vv + hh / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        pp = pp + hh / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        t += hh
    return pp, vv


def cross_x(p, v, x, k=K_DRAG, h=5e-4, t_max=3.0):
    """Time (from this state, either direction) and point where the flight crosses the plane x = const."""
    sgn = 1.0 if x >= p[0] else -1.0
    pp, vv, t = np.array(p, float), np.array(v, float), 0.0
    while abs(t) < t_max:
        p_prev, t_prev = pp.copy(), t
        pp, vv = fly_state(pp, vv, sgn * h, k, h)
        t += sgn * h
        if (pp[0] - x) * (p_prev[0] - x) <= 0:
            f = (x - p_prev[0]) / (pp[0] - p_prev[0] + 1e-12)
            return t_prev + f * (t - t_prev), p_prev + f * (pp - p_prev)
    return None, None


# ---------------------------------------------------------------------------------------------
@dataclass
class Detection:
    t: float
    uv: np.ndarray      # distorted pixel coords of the ball centre
    area: float


def detect(frames, times, n_bg=15, thresh=18, min_area=20, max_area=8000):
    """Ball centre in each frame (None where not found)."""
    bg = np.median(np.stack(frames[:n_bg]), axis=0).astype(np.uint8)
    H, W = bg.shape
    cands = []
    for img in frames:
        d = cv2.absdiff(img, bg)
        d = cv2.GaussianBlur(d, (3, 3), 0)
        _, m = cv2.threshold(d, thresh, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))    # fill the ball's darker panels
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fc = []
        for c in cs:
            a = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if a < min_area or a > max_area or x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
                continue                                    # too small/big, or cut off by the frame edge
            hull = cv2.convexHull(c)                        # the ball's outline is convex
            if len(hull) >= 5:
                (cx, cy), _, _ = cv2.fitEllipse(hull)
            else:
                M = cv2.moments(c); cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
            fc.append((np.array([cx, cy]), a))
        cands.append(fc)
    # a blob that sits still for many frames is not the flying ball (e.g. the "ghost" where the ball rested)
    allpts = [c[0] for fc in cands for c in fc]
    def still(p):
        return sum(1 for q in allpts if np.linalg.norm(p - q) < 3) >= 8
    out = []
    for t, fc in zip(times, cands):
        fc = [c for c in fc if not still(c[0])]
        out.append(Detection(t, fc[np.argmax([c[1] for c in fc])][0], max(c[1] for c in fc)) if fc else None)
    return out


def triangulate(cal, detA, detB, max_reproj=3.0):
    """3D ball centres where both cameras see it. Returns times (N,), points (N,3)."""
    ts, uA, uB = [], [], []
    for a, b in zip(detA, detB):
        if a is not None and b is not None:
            ts.append(a.t); uA.append(a.uv); uB.append(b.uv)
    if len(ts) < 6:
        return np.array([]), np.zeros((0, 3))
    uA, uB = np.array(uA, np.float64), np.array(uB, np.float64)
    nA = cv2.undistortPoints(uA.reshape(-1, 1, 2), cal['K1'], cal['d1']).reshape(-1, 2)
    nB = cv2.undistortPoints(uB.reshape(-1, 1, 2), cal['K2'], cal['d2']).reshape(-1, 2)
    P1 = np.column_stack([cal['R1'], cal['t1']]); P2 = np.column_stack([cal['R2'], cal['t2']])
    X = cv2.triangulatePoints(P1, P2, nA.T, nB.T); X = (X[:3] / X[3]).T
    # reprojection check
    keep = []
    for i, x in enumerate(X):
        ok = True
        for (K, d, R, t, uv) in ((cal['K1'], cal['d1'], cal['R1'], cal['t1'], uA[i]), (cal['K2'], cal['d2'], cal['R2'], cal['t2'], uB[i])):
            pr = cv2.projectPoints(x.reshape(1, 1, 3), cv2.Rodrigues(R)[0], t, K, d)[0].ravel()
            ok &= np.linalg.norm(pr - uv) < max_reproj
        keep.append(ok)
    keep = np.array(keep)
    return np.array(ts)[keep], X[keep]


def triangulate_async(cal, detA, detB, max_reproj=3.0):
    """Software sync for cameras that are not triggered together: camera B's ball position is
    interpolated to each of camera A's frame times (straight line between B's two nearest frames),
    then the pair is triangulated as usual."""
    B = [b for b in detB if b is not None]
    if len(B) < 2:
        return np.array([]), np.zeros((0, 3))
    tb = np.array([b.t for b in B]); ub = np.array([b.uv for b in B])
    pairs = []
    for a in detA:
        if a is None or a.t < tb[0] or a.t > tb[-1]:
            continue
        j = int(np.searchsorted(tb, a.t)); j = min(max(j, 1), len(tb) - 1)
        t0, t1 = tb[j - 1], tb[j]
        if t1 - t0 > 2.5 * np.median(np.diff(tb)):      # a gap in B's track: don't bridge it
            continue
        w = (a.t - t0) / (t1 - t0) if t1 > t0 else 0.0
        pairs.append((a, Detection(a.t, ub[j - 1] * (1 - w) + ub[j] * w, 0)))
    return triangulate(cal, [p[0] for p in pairs], [p[1] for p in pairs], max_reproj)


@dataclass
class Fit:
    t_ref: float
    p: np.ndarray
    v: np.ndarray
    used: np.ndarray        # mask over the input points used (the free-flight part)
    rms: float


def fit_flight(ts, X, tol=0.015, seed_n=10):
    """Fit gravity + drag flight to the free-flight points. Free flight is found by starting from the
    latest points (certainly in the air) and walking back while each earlier point still fits."""
    n = len(ts)
    if n < seed_n:
        raise ValueError('not enough points')

    def solve(idx):
        t0 = ts[idx].min()
        A = np.column_stack([np.ones(len(idx)), ts[idx] - t0, (ts[idx] - t0) ** 2])
        c, *_ = np.linalg.lstsq(A, X[idx], rcond=None)                 # quadratic first guess
        x0 = np.concatenate([c[0], c[1]])
        def res(q):
            return (fly(q[:3], q[3:], ts[idx] - t0) - X[idx]).ravel()
        r = least_squares(res, x0, loss='soft_l1', f_scale=0.01, max_nfev=200)
        return t0, r.x
    idx = np.arange(n - seed_n, n)
    t0, q = solve(idx)
    misses, i = 0, n - seed_n - 1
    while i >= 0 and misses < 3:
        e = np.linalg.norm(fly(q[:3], q[3:], [ts[i] - t0])[0] - X[i])
        if e < tol:
            idx = np.concatenate([[i], idx]); misses = 0
            if len(idx) % 4 == 0:
                t0, q = solve(idx)
        else:
            misses += 1
        i -= 1
    t0, q = solve(idx)
    used = np.zeros(n, bool); used[idx] = True
    rms = float(np.sqrt(np.mean(np.sum((fly(q[:3], q[3:], ts[idx] - t0) - X[idx]) ** 2, 1))))
    return Fit(t0, q[:3], q[3:], used, rms)


def report(fit, jumper_x, mark_x=0.0):
    """Release (where the flight crosses the throwing mark), and the flight carried on to the jumper."""
    dt_rel, p_rel = cross_x(fit.p, fit.v, mark_x)
    _, v_rel = fly_state(fit.p, fit.v, dt_rel) if dt_rel is not None else (None, fit.v)
    dt_c, p_c = cross_x(fit.p, fit.v, jumper_x)
    sp = float(np.linalg.norm(v_rel))
    return dict(
        t_release=None if dt_rel is None else fit.t_ref + dt_rel,
        release_point=p_rel, speed=sp,
        launch_deg=float(np.degrees(np.arcsin(v_rel[1] / sp))),
        direction_deg=float(np.degrees(np.arctan2(v_rel[2], v_rel[0]))),
        t_catch=None if dt_c is None else fit.t_ref + dt_c, catch_point=p_c,
        fit_rms_m=fit.rms, points_used=int(fit.used.sum()))
