"""Rugby ball flight physics for the virtual test bench.

World frame (metres, seconds):
  x  down the lineout, from the hooker's release point towards the jumpers
  y  up from the ground
  z  across the lineout (sideways)
The hooker releases near x = 0. A jumper catches at some x between about 6 and 15 m.

The ball is a prolate spheroid (0.30 m long, 0.19 m wide, about 0.43 kg). In a good
spiral the long axis points roughly along the flight, spins about that axis, and wobbles
a little (a small cone around the flight direction).
"""
from dataclasses import dataclass, field
import numpy as np

G = 9.81
RHO = 1.2                      # air density, kg/m^3
BALL_LEN, BALL_DIA, BALL_MASS = 0.30, 0.19, 0.43
AREA = np.pi * (BALL_DIA / 2) ** 2   # frontal area when nose-on
CD_NOMINAL = 0.20              # spiral, nose-on; a real ball varies about this


def drag_k(cd=CD_NOMINAL):
    """Drag acceleration per (speed squared): a = -k |v| v."""
    return 0.5 * RHO * cd * AREA / BALL_MASS


def accel(v, k):
    return np.array([0.0, -G, 0.0]) - k * np.linalg.norm(v) * v


def integrate(p0, v0, t_span, k, dt=1e-4):
    """RK4 from (p0, v0) at t=0 to t_span (may be negative, to run backwards). Returns (ts, ps, vs)."""
    n = max(1, int(abs(t_span) / dt))
    h = t_span / n
    ps, vs, ts = [np.array(p0, float)], [np.array(v0, float)], [0.0]
    p, v = ps[0].copy(), vs[0].copy()
    for i in range(n):
        k1v, k1p = accel(v, k), v
        k2v, k2p = accel(v + .5 * h * k1v, k), v + .5 * h * k1v
        k3v, k3p = accel(v + .5 * h * k2v, k), v + .5 * h * k2v
        k4v, k4p = accel(v + h * k3v, k), v + h * k3v
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        p = p + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        ps.append(p.copy()); vs.append(v.copy()); ts.append((i + 1) * h)
    return np.array(ts), np.array(ps), np.array(vs)


def aim_velocity(p0, target, flight_time, k, iters=30):
    """Release velocity that reaches `target` after `flight_time`, with drag (shooting method)."""
    p0, target = np.asarray(p0, float), np.asarray(target, float)
    v = (target - p0) / flight_time + np.array([0, 0.5 * G * flight_time, 0])  # drag-free guess
    for _ in range(iters):
        _, ps, _ = integrate(p0, v, flight_time, k, dt=1e-3)
        err = target - ps[-1]
        if np.linalg.norm(err) < 1e-5:
            break
        v = v + err / flight_time
    return v


@dataclass
class Throw:
    """One simulated throw, with everything the tracker has to recover."""
    p0: np.ndarray            # release point
    v0: np.ndarray            # release velocity
    t_release: float          # release time on the camera clock (s)
    cd: float                 # true drag coefficient of this ball/throw
    spin_rps: float           # spiral, revolutions per second about the long axis
    wobble_deg: float         # half-angle of the wobble cone
    wobble_hz: float          # wobble frequency
    jumper_x: float           # jumper distance down the line (m)
    aim: np.ndarray = field(default=None)   # the catch point the hooker was aiming at
    _cache: dict = field(default_factory=dict, repr=False)

    def path(self, t_end=2.5):
        key = ('path', t_end)
        if key not in self._cache:
            self._cache[key] = integrate(self.p0, self.v0, t_end, drag_k(self.cd), dt=2e-4)
        return self._cache[key]

    def state(self, t):
        """Position, velocity and long-axis direction + spin phase at camera time t (None before release)."""
        tt = t - self.t_release
        if tt < 0:
            # in the hooker's hands: held cocked behind his head, then accelerated along the throw
            # (constant acceleration from rest over half a metre) until release
            sp = np.linalg.norm(self.v0); T = 2 * 0.5 / sp; d = self.v0 / sp
            tc = max(tt, -T)
            p = self.p0 + self.v0 * tc + self.v0 / (2 * T) * tc ** 2
            v = self.v0 * (1 + tc / T)
            return p, v, d, 0.0
        ts, ps, vs = self.path()
        i = min(int(tt / (ts[1] - ts[0])), len(ts) - 2)
        f = (tt - ts[i]) / (ts[1] - ts[0])
        p = ps[i] * (1 - f) + ps[i + 1] * f
        v = vs[i] * (1 - f) + vs[i + 1] * f
        d = v / np.linalg.norm(v)
        # wobble: tilt the long axis around the flight direction
        a = np.radians(self.wobble_deg)
        ref = np.array([0, 1.0, 0]) if abs(d[1]) < .9 else np.array([1.0, 0, 0])
        e1 = np.cross(d, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        ph = 2 * np.pi * self.wobble_hz * tt
        axis = np.cos(a) * d + np.sin(a) * (np.cos(ph) * e1 + np.sin(ph) * e2)
        spin_phase = 2 * np.pi * self.spin_rps * tt
        return p, v, axis / np.linalg.norm(axis), spin_phase

    def crossing(self, x):
        """Where and when the true flight crosses the plane x = const (time from release)."""
        ts, ps, _ = self.path()
        j = np.searchsorted(ps[:, 0], x)
        if j == 0 or j >= len(ps):
            return None, None
        f = (x - ps[j - 1, 0]) / (ps[j, 0] - ps[j - 1, 0])
        return ps[j - 1] * (1 - f) + ps[j] * f, ts[j - 1] * (1 - f) + ts[j] * f


def random_throw(rng, t_release=0.20):
    """A realistic lineout throw: a jumper 6-15 m away, catch 3.4-3.9 m up, with the
    hooker's own error in aim and power on top (so throws are not all perfect)."""
    jumper_x = rng.uniform(6.0, 15.0)
    aim = np.array([jumper_x, rng.uniform(3.4, 3.9), 0.0])
    p0 = np.array([rng.normal(0, 0.08), rng.uniform(2.1, 2.45), rng.normal(0, 0.05)])  # hands above head; release spot varies around the mark
    dist = jumper_x
    flight_time = 0.30 + 0.035 * dist + rng.normal(0, 0.03)                  # flatter for short throws
    cd = float(np.clip(rng.normal(CD_NOMINAL, 0.04), 0.1, 0.35))
    v0 = aim_velocity(p0, aim, flight_time, drag_k(cd))
    v0 = v0 * (1 + rng.normal(0, 0.03))                                     # power error
    yaw, pitch = rng.normal(0, np.radians(1.0)), rng.normal(0, np.radians(1.0))  # direction error
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    v0 = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]) @ v0
    v0 = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]]) @ v0
    return Throw(p0=p0, v0=v0, t_release=t_release, cd=cd, spin_rps=rng.uniform(6, 12),
                 wobble_deg=rng.uniform(0, 8), wobble_hz=rng.uniform(1.5, 4), jumper_x=jumper_x, aim=aim)
