"""One hand: raw `HandSample`s in, a latency compensated `HandState` out.

Capture time of a sample on the PC clock: `quest_stamp - clock_offset` once the clock is synced, otherwise the
bridge receive time (`recv_stamp`), otherwise the sender's `stamp` (sim without the new fields). When that basis
changes the filter restarts, so two time bases are never mixed.

Validity of the output, checked in this order:

- `no data`: nothing tracked received yet
- `tracking lost`: the newest sample (by sequence number) is not tracked
- `stale`: the newest sample used is older than `max_sample_age`
- `covariance`: largest position std above `max_position_std`

Samples below `min_confidence` are not used (the state then goes stale). After a gap of more than `max_gap` without
a usable sample the filter restarts from the next one.
"""
from dataclasses import dataclass

from interfaces.messages import HandState
from estimation.kalman import ConstantVelocityKalman


@dataclass
class SampleInfo:
    capture: float
    basis: str
    age: float | None
    result: str
    lost: int = 0


class HandTracker:
    def __init__(self, side, cfg):
        """cfg: HandTrackingConfig."""
        self.side = side
        self.cfg = cfg
        k = cfg.kalman
        self.kf = ConstantVelocityKalman(k.process_accel_std, k.meas_pos_std, k.meas_vel_std, k.init_pos_std,
                                         k.init_vel_std, history=max(0.3, cfg.validity.max_sample_age * 2))
        self.basis = None
        self.last_seq = None
        self.newest_tracked = None
        self.newest_used = None
        self.received = 0
        self.lost = 0
        self.out_of_order = 0
        self.resets = 0

    def capture_time(self, sample, clock, now):
        if sample.quest_stamp is not None and clock is not None and clock.synced(now):
            return sample.quest_stamp - clock.offset, "quest"
        if sample.recv_stamp is not None:
            return sample.recv_stamp, "recv"
        return sample.stamp, "stamp"

    def add(self, sample, now, clock=None):
        """Use one sample. `now` is the PC time it is processed. Returns a SampleInfo for logging."""
        self.received += 1
        capture, basis = self.capture_time(sample, clock, now)
        arrival = sample.recv_stamp if sample.recv_stamp is not None else now
        age = arrival - capture if basis == "quest" else None
        lost = 0
        newest = True
        if sample.seq is not None and self.last_seq is not None:
            if sample.seq > self.last_seq + 1:
                lost = sample.seq - self.last_seq - 1
            elif sample.seq <= self.last_seq:
                newest = False
                self.out_of_order += 1
        if sample.seq is not None and newest:
            self.last_seq = sample.seq
        self.lost += lost
        usable = sample.tracked and sample.position is not None
        if newest:
            self.newest_tracked = usable
        if not usable:
            return SampleInfo(capture, basis, age, "untracked", lost)
        if sample.confidence < self.cfg.validity.min_confidence:
            return SampleInfo(capture, basis, age, "low confidence", lost)
        if basis != self.basis or (self.kf.initialized and capture - self.kf.t > self.cfg.validity.max_gap):
            if self.kf.initialized:
                self.resets += 1
            self.kf.reset()
            self.newest_used = None
            self.basis = basis
        result = self.kf.update(capture, sample.position, sample.velocity, sample.seq)
        if result != "dropped" and (self.newest_used is None or capture >= self.newest_used[0]):
            self.newest_used = (capture, sample.recv_stamp, sample.seq)
        return SampleInfo(capture, basis, age, result, lost)

    def state(self, now):
        """The HandState predicted to `now` (PC clock)."""
        if not self.kf.initialized or self.newest_used is None:
            return HandState(side=self.side, valid=False, reason="no data", stamp=now)
        x, P = self.kf.predict(now)
        capture, recv, seq = self.newest_used
        out = HandState(side=self.side, valid=True, position=x[:3].tolist(), velocity=x[3:].tolist(),
                        covariance=P.tolist(), sample_age=now - capture, recv_stamp=recv, seq=seq, stamp=now)
        v = self.cfg.validity
        if self.newest_tracked is False:
            out.valid, out.reason = False, "tracking lost"
        elif out.sample_age > v.max_sample_age:
            out.valid, out.reason = False, "stale"
        elif out.position_std() > v.max_position_std:
            out.valid, out.reason = False, "covariance"
        return out
