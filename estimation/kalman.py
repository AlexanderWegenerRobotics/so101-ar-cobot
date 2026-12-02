"""Constant velocity Kalman filter in 3D, state (position, velocity) in the base frame, PC clock.

Measurements are the Quest palm position and the Quest velocity (position only if the velocity is missing).
Samples are applied in capture time order. The filter keeps the samples of the last `history` seconds and the
state just before the oldest of them. A sample that arrives late (capture time before the newest one already
applied) is inserted into that buffer and the buffer is filtered again from the stored state, so out-of-order
packets are used instead of moving the filter back in time. Samples older than the buffer, and duplicates, are
dropped. Lost samples need nothing special: the next prediction step is just longer.
"""
import bisect
from dataclasses import dataclass, replace

import numpy as np


def transition(dt):
    F = np.eye(6)
    F[:3, 3:] = np.eye(3) * dt
    return F


def process_noise(dt, accel_std):
    q = accel_std ** 2
    Q = np.zeros((6, 6))
    Q[:3, :3] = np.eye(3) * q * dt ** 3 / 3.0
    Q[:3, 3:] = np.eye(3) * q * dt ** 2 / 2.0
    Q[3:, :3] = np.eye(3) * q * dt ** 2 / 2.0
    Q[3:, 3:] = np.eye(3) * q * dt
    return Q


def propagate(x, P, dt, accel_std):
    """State and covariance dt seconds later under the constant velocity model (dt <= 0 returns a copy)."""
    if dt <= 0.0:
        return x.copy(), P.copy()
    F = transition(dt)
    return F @ x, F @ P @ F.T + process_noise(dt, accel_std)


@dataclass(frozen=True)
class Measurement:
    t: float
    position: np.ndarray
    velocity: np.ndarray | None = None
    seq: int | None = None


class ConstantVelocityKalman:
    def __init__(self, accel_std, pos_std, vel_std, init_pos_std, init_vel_std, history=0.3):
        self.accel_std = float(accel_std)
        self.R_pos = np.eye(3) * pos_std ** 2
        self.R_vel = np.eye(3) * vel_std ** 2
        self.init_pos_var = init_pos_std ** 2
        self.init_vel_var = init_vel_std ** 2
        self.history = float(history)
        self.reset()

    def reset(self):
        self.x = None
        self.P = None
        self.t = None
        self._base = None
        self._buffer = []

    @property
    def initialized(self):
        return self.x is not None

    def _initial(self, m):
        x = np.zeros(6)
        x[:3] = m.position
        P = np.diag([self.init_pos_var] * 3 + [self.init_vel_var] * 3)
        P[:3, :3] = np.minimum(P[:3, :3], self.R_pos)
        if m.velocity is not None:
            x[3:] = m.velocity
            P[3:, 3:] = np.minimum(P[3:, 3:], self.R_vel)
        return x, P, m.t

    def _correct(self, state, m):
        if state is None:
            return self._initial(m)
        x, P, t = state
        x, P = propagate(x, P, m.t - t, self.accel_std)
        if m.velocity is None:
            H = np.hstack([np.eye(3), np.zeros((3, 3))])
            z = m.position
            R = self.R_pos
        else:
            H = np.eye(6)
            z = np.concatenate([m.position, m.velocity])
            R = np.zeros((6, 6))
            R[:3, :3] = self.R_pos
            R[3:, 3:] = self.R_vel
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        x = x + K @ (z - H @ x)
        I_KH = np.eye(6) - K @ H
        P = I_KH @ P @ I_KH.T + K @ R @ K.T
        return x, 0.5 * (P + P.T), m.t

    def _run_buffer(self):
        state = self._base
        for m in self._buffer:
            state = self._correct(state, m)
        self.x, self.P, self.t = state

    def _trim(self):
        while len(self._buffer) > 1 and self.t - self._buffer[0].t > self.history:
            self._base = self._correct(self._base, self._buffer.pop(0))

    def update(self, t, position, velocity=None, seq=None):
        """Use one sample with capture time t (PC clock). Returns 'applied', 'reordered' or 'dropped'."""
        m = Measurement(float(t), np.asarray(position, float),
                        None if velocity is None else np.asarray(velocity, float), seq)
        if any((o.seq == m.seq) if m.seq is not None else (o.t == m.t) for o in self._buffer):
            return "dropped"
        if not self.initialized or m.t >= self.t:
            self._buffer.append(m)
            self.x, self.P, self.t = self._correct(None if not self.initialized else (self.x, self.P, self.t), m)
            self._trim()
            return "applied"
        if self._base is not None and m.t < self._base[2]:
            return "dropped"
        if self.t - m.t > self.history:
            return "dropped"
        i = bisect.bisect_right([o.t for o in self._buffer], m.t)
        self._buffer.insert(i, m)
        self._run_buffer()
        self._trim()
        return "reordered"

    def predict(self, t):
        """(x, P) at PC time t, without changing the filter. A t before the filter time gives the filter state."""
        if not self.initialized:
            return None, None
        return propagate(self.x, self.P, t - self.t, self.accel_std)


def predict_hand_state(state, horizon, accel_std):
    """The HandState predicted `horizon` seconds past its stamp (constant velocity, covariance grown by the
    process noise). Used once by the handover logic to place the handover point. Invalid states come back as is."""
    if not state.valid or state.position is None or state.velocity is None or state.covariance is None:
        return state
    x = np.concatenate([np.asarray(state.position, float), np.asarray(state.velocity, float)])
    x, P = propagate(x, np.asarray(state.covariance, float), float(horizon), accel_std)
    return replace(state, position=x[:3].tolist(), velocity=x[3:].tolist(), covariance=P.tolist(),
                   sample_age=None if state.sample_age is None else state.sample_age + horizon,
                   stamp=state.stamp + horizon)
