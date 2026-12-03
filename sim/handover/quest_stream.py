"""Simulated Quest hand stream: turns the true sim hand into `hand` messages the way the headset and Wi-Fi would.

Per hand frame (capture at `rate_hz`, interval jitter `rate_jitter`):

- the true palm is sampled at the capture time t; the Quest stamps it `tracking_latency` later (its internal
  pipeline delay, invisible in the stamps), in its own clock: quest = pc + clock_offset + drift_ppm * 1e-6 * t
- position noise (`pos_noise_std`, plus a slowly wandering bias `pos_bias_std`), the same offset on all 26 joints;
  velocity differenced on the noisy positions over the Quest's own stamps with light smoothing (`vel_smoothing`),
  like the headset does
- loss: independent (`loss_prob`) plus bursts (`burst_prob` to enter, `burst_len` mean length in frames). Every
  frame still counts in `seq`, so gaps show the loss
- network delay `latency_min` + exponential(`latency_jitter`), plus spikes (`spike_rate` per second, adding
  `spike_extra` for `spike_duration`). With `in_order` (TCP) a frame never overtakes the one before
- tracking loss and low confidence come from the hand script (`tracked`, `confidence` callbacks); untracked frames
  are sent with `tracked: false` and no position, like the Quest does

There is no bridge in sim, so `recv_stamp` is stamped here when the frame "arrives". Clock sync: every
`clock/request` is answered NTP style (by one stream only when a scenario streams both hands, `answer_clock`) over the same network model (`uplink_share` of the delay on the way out),
with `pc_recv` stamped at arrival.
"""
from dataclasses import dataclass, fields

import numpy as np

from interfaces.messages import HAND_JOINTS, ClockSyncReply, HandSample, Topic

INDEX_PROXIMAL = HAND_JOINTS.index("index_proximal")
INDEX_TIP = HAND_JOINTS.index("index_tip")


@dataclass
class QuestStreamConfig:
    rate_hz: float = 60.0
    rate_jitter: float = 0.05
    tracking_latency: float = 0.03
    pos_noise_std: float = 0.004
    pos_bias_std: float = 0.0
    bias_time: float = 2.0
    vel_smoothing: float = 0.5
    latency_min: float = 0.008
    latency_jitter: float = 0.006
    spike_rate: float = 0.0
    spike_extra: float = 0.08
    spike_duration: float = 0.3
    loss_prob: float = 0.0
    burst_prob: float = 0.0
    burst_len: float = 5.0
    in_order: bool = True
    clock_offset: float = 12.345
    clock_drift_ppm: float = 0.0
    clock_reply_proc: float = 0.0005
    uplink_share: float = 0.5
    seed: int = 0

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d or {}) - names
        if unknown:
            raise KeyError(f"quest stream: unknown keys {sorted(unknown)}")
        return cls(**(d or {}))


class SimQuestStream:
    """`hand` (HandSample) and `clock/reply` from a simulated Quest. `hand` is the SimHandDriver that knows the true
    pose (`palm_at(t)`, `joints_at(t)`, `tracked(t)`, `confidence(t)`, `pinch`)."""

    def __init__(self, harness, hand, cfg, side="right", answer_clock=True):
        self.h = harness
        self.hand = hand
        self.cfg = cfg
        self.side = side
        self.rng = np.random.default_rng(cfg.seed)
        self.seq = 0
        self.last_arrival = -np.inf
        self.prev = None
        self.velocity = np.zeros(3)
        self.bias = np.zeros(3)
        self.bias_t = 0.0
        self.burst = False
        self.spike_until = -np.inf
        self.stats = {"frames": 0, "sent": 0, "lost": 0, "tracked": 0, "comm": [], "clock_replies": 0}
        if answer_clock:
            harness.bus.listen(Topic.CLOCK_REQUEST, self._clock_request)

    def start(self, t=None):
        self.h.at(self.h.now if t is None else t, self._capture)

    def quest_clock(self, t):
        """Quest clock reading at sim time t."""
        c = self.cfg
        return self.h.clock.epoch + t + c.clock_offset + c.clock_drift_ppm * 1e-6 * t

    def true_offset(self, t):
        return self.quest_clock(t) - (self.h.clock.epoch + t)

    def _delay(self, t):
        c = self.cfg
        if c.spike_rate > 0 and self.rng.random() < c.spike_rate / c.rate_hz:
            self.spike_until = t + c.spike_duration
        d = c.latency_min + (self.rng.exponential(c.latency_jitter) if c.latency_jitter > 0 else 0.0)
        return d + (c.spike_extra if t < self.spike_until else 0.0)

    def _lost(self):
        c = self.cfg
        if self.burst:
            self.burst = self.rng.random() >= 1.0 / max(c.burst_len, 1.0)
            return True
        if c.burst_prob > 0 and self.rng.random() < c.burst_prob:
            self.burst = c.burst_len > 1.0
            return True
        return c.loss_prob > 0 and self.rng.random() < c.loss_prob

    def _noise(self, t):
        c = self.cfg
        if c.pos_bias_std > 0:
            a = np.exp(-(t - self.bias_t) / c.bias_time)
            self.bias = a * self.bias + np.sqrt(1 - a * a) * self.rng.normal(0.0, c.pos_bias_std, 3)
            self.bias_t = t
        return self.bias + (self.rng.normal(0.0, c.pos_noise_std, 3) if c.pos_noise_std > 0 else 0.0)

    def make_sample(self, t):
        """The frame captured at sim time t, before transport."""
        c = self.cfg
        self.seq += 1
        stamp_q = self.quest_clock(t + c.tracking_latency)
        tracked = bool(self.hand.tracked(t))
        msg = HandSample(side=self.side, tracked=tracked, source="sim_quest", seq=self.seq, quest_stamp=stamp_q,
                         confidence=float(self.hand.confidence(t)) if tracked else 0.0, stamp=stamp_q)
        if not tracked:
            self.prev = None
            self.velocity = np.zeros(3)
            return msg
        offset = self._noise(t)
        palm = self.hand.palm_at(t) + offset
        joints = self.hand.joints_at(t) + offset
        if self.prev is not None and stamp_q > self.prev[1]:
            v = (palm - self.prev[0]) / (stamp_q - self.prev[1])
            self.velocity = c.vel_smoothing * self.velocity + (1 - c.vel_smoothing) * v
        self.prev = (palm, stamp_q)
        ray = joints[INDEX_TIP] - joints[INDEX_PROXIMAL]
        msg.joints = joints.tolist()
        msg.position = palm.tolist()
        msg.velocity = self.velocity.tolist()
        msg.pinch = float(self.hand.pinch)
        msg.ray_origin = joints[INDEX_TIP].tolist()
        msg.ray_dir = (ray / max(np.linalg.norm(ray), 1e-9)).tolist()
        return msg

    def _capture(self):
        c = self.cfg
        t = self.h.now
        period = 1.0 / c.rate_hz
        self.h.at(t + max(period * (1.0 + c.rate_jitter * self.rng.normal()), 0.3 * period), self._capture)
        msg = self.make_sample(t)
        self.stats["frames"] += 1
        self.stats["tracked"] += int(msg.tracked)
        if self._lost():
            self.stats["lost"] += 1
            return
        arrival = t + c.tracking_latency + self._delay(t)
        if c.in_order:
            arrival = max(arrival, self.last_arrival)
        self.last_arrival = arrival
        self.stats["sent"] += 1
        self.stats["comm"].append(arrival - t - c.tracking_latency)
        self.h.at(arrival, lambda: self._deliver(msg))

    def _deliver(self, msg):
        msg.recv_stamp = self.h.clock.time()
        self.h.bus.publish(Topic.HAND, msg)

    def _clock_request(self, req):
        c = self.cfg
        t = self.h.now
        total = self._delay(t)
        up, down = total * c.uplink_share * 2, total * (1 - c.uplink_share) * 2
        t2 = t + up
        t3 = t2 + c.clock_reply_proc
        reply = ClockSyncReply(seq=req.seq, pc_send=req.pc_send, quest_recv=self.quest_clock(t2),
                               quest_send=self.quest_clock(t3))

        def deliver():
            reply.pc_recv = self.h.clock.time()
            self.stats["clock_replies"] += 1
            self.h.bus.publish(Topic.CLOCK_REPLY, reply)
        self.h.at(t3 + down, deliver)
