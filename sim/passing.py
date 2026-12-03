"""Passing mode: a spiral pass from a passer to a receiver's hands.

Same world frame as the lineout (x towards the target, y up, z sideways), so the cameras,
calibration and tracker are all reused. In the bay the passer throws at a screen about 5 m
away; the receiver is drawn on the screen at a chosen distance (5-15 m) and the tracker
carries the measured flight on to that distance, exactly as it carries a throw to the jumper.

A pass differs from a lineout throw in three ways that matter to the cameras:
  - it leaves the hands low (0.8-1.3 m, from beside the hip) and flies much flatter;
  - it is often faster over short range (9-17 m/s);
  - a poor pass wobbles or tumbles, which adds drag and makes the ball's outline change.
"""
import numpy as np

from .physics import Throw, aim_velocity, drag_k, CD_NOMINAL
from .camera import Camera

TARGET_H = (1.0, 1.45)   # receiver's hands: waist to chest, out in front


def random_pass(rng, t_release=0.20, dist=None, quality=None):
    """A realistic pass to a receiver 5-15 m away.

    quality 0..1 (1 = tight spiral). Wobble grows and drag rises as quality drops, and the
    passer's aim and power errors are larger than a hooker's (passing on the move, off either hand).
    """
    d = rng.uniform(5.0, 15.0) if dist is None else dist
    q = rng.uniform(0.2, 1.0) if quality is None else quality
    aim = np.array([d, rng.uniform(*TARGET_H), rng.normal(0, 0.05)])
    p0 = np.array([rng.normal(0, 0.06), rng.uniform(0.8, 1.3), rng.normal(0, 0.12)])   # released beside the hip
    speed = rng.uniform(9.0, 12.0) + 0.45 * d                       # longer passes are fired harder
    flight_time = d / speed * 1.04
    wobble = (1 - q) * rng.uniform(10, 30) + rng.uniform(0, 4)
    cd = float(np.clip(CD_NOMINAL * (1 + 0.025 * wobble) + rng.normal(0, 0.03), 0.1, 0.45))
    v0 = aim_velocity(p0, aim, flight_time, drag_k(cd))
    v0 = v0 * (1 + rng.normal(0, 0.04))                              # power error
    yaw, pitch = rng.normal(0, np.radians(1.8)), rng.normal(0, np.radians(1.5))
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    v0 = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]) @ v0
    v0 = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]]) @ v0
    return Throw(p0=p0, v0=v0, t_release=t_release, cd=cd, spin_rps=q * rng.uniform(4, 9),
                 wobble_deg=wobble, wobble_hz=rng.uniform(2, 5), jumper_x=d, aim=aim)


def passing_rig(seed=0):
    """Two cameras on stands either side of the first 3 m of the pass, at about head height,
    looking slightly down at hip-to-chest height. Same cameras as the lineout kit, lower stands."""
    target = (1.6, 1.2, 0.0)
    camA = Camera('A', pos=(-0.8, 2.1, 2.8), target=target, seed=seed + 1, dist=(-0.12, 0.05, 0, 0, 0))
    camB = Camera('B', pos=(3.4, 2.1, 2.8), target=target, seed=seed + 2, dist=(-0.10, 0.04, 0, 0, 0))
    return camA, camB


PASS_ANCHOR = (1.6, 1.2, 0.0)       # where the calibration board is held in the lane
PASSER = (-0.3, 0.0, 0.45)          # the passer stands just behind and beside the release point
