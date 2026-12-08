"""Virtual high-speed cameras: a pinhole model with lens distortion, and a renderer that
draws the rugby ball (exact ray-ellipsoid intersection), a cluttered gym background,
motion blur, lighting flicker and sensor noise. Modelled on a 0.4 MP mono global-shutter
camera at 300 fps (720 x 540), the class of camera the proof of concept would buy.
"""
import numpy as np
import cv2
from .physics import BALL_LEN, BALL_DIA

import os
W, H = int(os.environ.get('LS_W', 720)), int(os.environ.get('LS_H', 540))   # sensor size; other camera models via LS_W/LS_H/LS_F
F_DEFAULT = float(os.environ.get('LS_F', 520.0))


def look_at(cam_pos, target, up=(0, 1, 0)):
    """World->camera rotation (OpenCV convention: x right, y down, z forward) and translation."""
    c = np.asarray(cam_pos, float)
    f = np.asarray(target, float) - c; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ c


class Camera:
    def __init__(self, name, pos, target, f=None, dist=(-0.12, 0.05, 0, 0, 0), seed=0):
        self.name = name
        f = F_DEFAULT if f is None else f
        self.K = np.array([[f, 0, W / 2 + 3.5], [0, f, H / 2 - 2.0], [0, 0, 1]])
        self.dist = np.array(dist, float)
        self.R, self.t = look_at(pos, target)
        self.pos = np.asarray(pos, float)
        rng = np.random.default_rng(seed)
        self.bg = self._background(rng)
        self._map = None

    # --- geometry -----------------------------------------------------------
    def project(self, Pw):
        """World points (N,3) -> distorted pixel coords (N,2)."""
        rvec, _ = cv2.Rodrigues(self.R)
        uv, _ = cv2.projectPoints(np.asarray(Pw, float).reshape(-1, 1, 3), rvec, self.t, self.K, self.dist)
        return uv.reshape(-1, 2)

    def _distort_map(self):
        """For each distorted output pixel, where to sample in the ideal (undistorted) image."""
        if self._map is None:
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
            pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, self.K, self.dist, P=self.K).reshape(H, W, 2)
            self._map = (und[..., 0].astype(np.float32), und[..., 1].astype(np.float32))
        return self._map

    # --- scene --------------------------------------------------------------
    def _background(self, rng):
        """A gym wall: gradient, banners, a hooker-shaped silhouette, fine texture."""
        y = np.linspace(0, 1, H)[:, None]
        bg = (70 + 40 * y + 0 * np.zeros((1, W))).astype(np.float32)
        for _ in range(14):
            x0, y0 = rng.integers(0, W), rng.integers(0, H)
            w, h = rng.integers(30, 220), rng.integers(10, 120)
            bg[y0:y0 + h, x0:x0 + w] = rng.uniform(30, 160)
        bg += cv2.GaussianBlur(rng.normal(0, 10, (H, W)).astype(np.float32), (0, 0), 1.5)
        return np.clip(bg, 0, 255)

    def draw_person(self, img, foot, height=1.85, width=0.5, shade=45):
        """A simple dark standing figure (the hooker) at a world foot position, drawn into the ideal image."""
        foot = np.asarray(foot, float)
        corners = np.array([foot + [0, 0, -width / 2], foot + [0, 0, width / 2],
                            foot + [0, height, width / 2], foot + [0, height, -width / 2]])
        P = (self.K @ (self.R @ corners.T + self.t[:, None])).T
        if np.any(P[:, 2] <= 0):
            return
        uv = (P[:, :2] / P[:, 2:]).astype(np.int32)
        cv2.fillConvexPoly(img, uv, float(shade))

    def _ball_ideal(self, img, centre, axis, spin_phase, light, ambient=0.35):
        """Ray-trace the ball into the ideal image (in place)."""
        a, b = BALL_LEN / 2, BALL_DIA / 2
        # local frame: e0 = long axis, e1/e2 perpendicular (e1 carries the panel pattern / spin)
        e0 = axis / np.linalg.norm(axis)
        ref = np.array([0, 1.0, 0]) if abs(e0[1]) < .9 else np.array([1.0, 0, 0])
        e1 = np.cross(e0, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(e0, e1)
        c, s = np.cos(spin_phase), np.sin(spin_phase)
        e1, e2 = c * e1 + s * e2, -s * e1 + c * e2
        # bounding box in the ideal image
        box = centre + np.array([[sx * a, sy * a, sz * a] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        P = (self.K @ (self.R @ box.T + self.t[:, None]))
        if np.any(P[2] <= 0.05):
            return
        uv = P[:2] / P[2]
        x0, x1 = int(max(0, uv[0].min() - 2)), int(min(W, uv[0].max() + 3))
        y0, y1 = int(max(0, uv[1].min() - 2)), int(min(H, uv[1].max() + 3))
        if x1 <= x0 or y1 <= y0:
            return
        ys, xs = np.mgrid[y0:y1, x0:x1]
        rays_c = np.linalg.inv(self.K) @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])   # OpenCV: pixel i is centred on i
        rays_w = self.R.T @ rays_c                                  # world directions
        o = self.pos - centre
        M = np.stack([e0 / a, e1 / b, e2 / b])                      # world -> unit-sphere scaling
        ol, dl = M @ o, M @ rays_w
        A = (dl ** 2).sum(0); B = 2 * (ol[:, None] * dl).sum(0); C = (ol ** 2).sum() - 1
        disc = B ** 2 - 4 * A * C
        hit = disc > 0
        if not hit.any():
            return
        tt = (-B[hit] - np.sqrt(disc[hit])) / (2 * A[hit])
        pl = ol[:, None] + dl[:, hit] * tt                           # hit point on the unit sphere (local)
        n = (M.T @ (pl / np.array([[a], [b], [b]])))                # world normal (up to scale)
        n /= np.linalg.norm(n, axis=0)
        lam = np.clip((light[:, None] * n).sum(0), 0, 1)
        phi = np.arctan2(pl[2], pl[1])                              # angle around the long axis
        panel = np.where(np.cos(2 * phi) > 0.35, 0.75, 1.0)         # two coloured panels (darker in mono IR)
        val = 235 * panel * (ambient + (1 - ambient) * lam)
        flat = img[y0:y1, x0:x1].reshape(-1)
        flat[hit] = val
        img[y0:y1, x0:x1] = flat.reshape(y1 - y0, x1 - x0)

    def render(self, throw, t, rng, exposure=0.0008, sub=3, person=None, flicker=0.03, ir_light=True):
        """One frame at camera time t: background, hooker, ball (motion-blurred over the exposure), distortion, noise.
        ir_light: an IR floodlight beside the camera lights the ball from the camera's side (as in the parts list);
        False lights it from the gym ceiling instead."""
        light = np.array([0.3, 0.9, 0.3]); light /= np.linalg.norm(light)
        acc = np.zeros((H, W), np.float32)
        for k in range(sub):
            ideal = self.bg.copy()
            if person is not None:
                self.draw_person(ideal, person)
            st = throw.state(t + (k + .5) / sub * exposure - exposure / 2) if throw is not None else None
            if st is not None:
                p, v, axis, ph = st
                L = (self.pos - p) / np.linalg.norm(self.pos - p) if ir_light else light
                self._ball_ideal(ideal, p, axis, ph, L, ambient=0.55 if ir_light else 0.35)
            acc += ideal
        img = acc / sub
        mx, my = self._distort_map()
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img *= 1 + flicker * np.sin(2 * np.pi * 100 * t)          # 50 Hz mains lighting flickers at 100 Hz
        img += rng.normal(0, 3.0, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def default_rig(seed=0):
    """Two cameras on stands beside the throwing lane, 4 m apart, looking at the first 3 m of flight."""
    target = (1.6, 2.6, 0.0)
    camA = Camera('A', pos=(-0.8, 3.2, 2.6), target=target, seed=seed + 1, dist=(-0.12, 0.05, 0, 0, 0))
    camB = Camera('B', pos=(3.2, 3.2, 2.6), target=target, seed=seed + 2, dist=(-0.10, 0.04, 0, 0, 0))
    return camA, camB
