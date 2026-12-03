"""`HandStateEstimator` node: clock sync with the Quest, one Kalman filter per hand, latency monitoring.

Subscribes `hand`, `clock/reply`, `safety`. Publishes `hand/state` for every hand seen (every tick), `latency`
(`latency.publish_hz`) and `clock/request` (`clock_sync.rate_hz`). Params: `rate_hz` (default 60), `log`
(default true), `config` (overrides for config/hand_tracking.yaml, section by section).
"""
import time

from estimation.clock_sync import ClockSync
from estimation.latency import LatencyMonitor, NegativeCommWatch
from estimation.log import LatencyLog
from estimation.tracker import HandTracker
from interfaces.config import load_hand_tracking_config
from interfaces.messages import ClockSyncReply, ClockSyncRequest, HandSample, SafetyState, Topic
from interfaces.node import Node


class HandStateEstimator(Node):
    name = "hand_estimator"
    rate_hz = 60.0
    subscribe = [Topic.HAND, Topic.CLOCK_REPLY, Topic.SAFETY]

    def setup(self):
        self.cfg = cfg = load_hand_tracking_config(self.params.get("config"))
        self.rate_hz = float(self.params.get("rate_hz", self.rate_hz))
        cs = cfg.clock_sync
        self.clock = ClockSync(keep=cs.keep, max_rtt=cs.max_rtt, timeout=max(5.0, 10.0 / cs.rate_hz))
        self.monitor = LatencyMonitor(cfg, self.clock)
        self.trackers = {}
        self.clock_seq = 0
        self.next_clock = 0.0
        self.next_report = 0.0
        self.exceeded = None
        self.last_hand_stamp = None
        self.negative_comm = NegativeCommWatch(self.params.get("negative_comm_hold", 5.0))
        self.validity = {}
        self.logger = LatencyLog(cfg.latency.log_dir) if self.params.get("log", True) else None
        if self.logger:
            self.log.info(f"latency log in {self.logger.dir}")

    def _event(self, *args, **kwargs):
        if self.logger:
            self.logger.event(*args, **kwargs)

    def handle(self, topic, msg, now):
        if topic == Topic.HAND and isinstance(msg, HandSample):
            tracker = self.trackers.get(msg.side)
            if tracker is None:
                tracker = self.trackers[msg.side] = HandTracker(msg.side, self.cfg)
            resets = tracker.resets
            info = tracker.add(msg, now, self.clock)
            if info.age is not None:
                self.monitor.add_comm(now, info.age)
                self._event(now, "comm", info.age, msg.side, msg.seq)
            if msg.quest_pose_stamp is not None and msg.quest_stamp is not None:
                self._event(now, "pose_lead", msg.quest_pose_stamp - msg.quest_stamp, msg.side, msg.seq)
            if info.lost:
                self._event(now, "lost", info.lost, msg.side, msg.seq)
            if tracker.resets != resets:
                self._event(now, "reset", None, msg.side, msg.seq, info.basis)
        elif topic == Topic.CLOCK_REPLY and isinstance(msg, ClockSyncReply):
            used = self.clock.add(msg)
            if msg.pc_recv is not None:
                self._event(now, "clock", msg.offset(), seq=msg.seq,
                            extra=f"rtt={msg.rtt():.6f} used={int(used)}")
        elif topic == Topic.SAFETY and isinstance(msg, SafetyState) and msg.hand_stamp is not None:
            if self.last_hand_stamp is not None and msg.hand_stamp <= self.last_hand_stamp:
                return
            self.last_hand_stamp = msg.hand_stamp
            value = msg.stamp - msg.hand_stamp
            self.monitor.add_processing(now, value)
            self._event(now, "processing", value)

    def step(self):
        now = time.time()
        for topic, msg in self.sub.drain():
            self.handle(topic, msg, now)
        now = time.time()
        if now >= self.next_clock:
            self.clock_seq += 1
            self.publish(Topic.CLOCK_REQUEST, ClockSyncRequest(self.clock_seq, pc_send=now))
            self.next_clock = now + 1.0 / self.cfg.clock_sync.rate_hz
        for side, tracker in self.trackers.items():
            state = tracker.state(now)
            self.publish(Topic.HAND_STATE, state)
            valid = (state.valid, "" if state.valid else state.reason)
            if self.validity.get(side) != valid:
                self.validity[side] = valid
                self._event(now, "valid", 1.0 if state.valid else 0.0, side, state.seq, valid[1])
            if state.recv_stamp is not None:
                self.monitor.add_filter(now, now - state.recv_stamp)
                self._event(now, "filter", now - state.recv_stamp, side, state.seq)
        if now >= self.next_report:
            report = self.monitor.report(now)
            self.publish(Topic.LATENCY, report)
            if self.logger:
                self.logger.report(report)
            warning = self.negative_comm.update(now, report.comm_mean)
            if warning:
                self.log.warning(warning)
            if report.budget_exceeded != self.exceeded:
                self.exceeded = report.budget_exceeded
                self.log.info(f"latency budget {'exceeded' if self.exceeded else 'ok'}: synced={report.synced} "
                              f"total_p95={report.total_p95} budget={report.budget}")
            self.next_report = now + 1.0 / self.cfg.latency.publish_hz

    def teardown(self):
        if self.logger:
            self.logger.close()
