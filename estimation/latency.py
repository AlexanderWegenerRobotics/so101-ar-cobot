"""Runtime latency monitoring.

Stages, all on the PC clock:

    capture (Quest, converted with the clock offset) -> bridge receive -> filter output (hand/state) -> safety out

- comm: bridge receive - capture, for every hand sample with a Quest timestamp, once the clock is synced
- filter: hand/state publish time - bridge receive of the newest sample in it (logged, not in the report)
- processing: SafetyState.stamp - SafetyState.hand_stamp, i.e. bridge receive to supervisor output, counted once per
  new hand_stamp (the first output that accounts for that sample), so repeats while no new sample arrives (tracking
  lost, a 30 Hz Quest against the 30 Hz supervisor) don't add the sample's growing age

`total_p95 = tracking_latency + comm_p95 + processing_p95` is checked against the budget. The budget counts as
exceeded while the clock is not synced or while comm or processing has no samples in the window, so the
supervisor starts in fallback and only leaves it on measured numbers.
"""
from collections import deque

import numpy as np

from interfaces.messages import LatencyReport


class SlidingWindow:
    def __init__(self, window):
        self.window = float(window)
        self.items = deque()

    def add(self, t, value):
        self.items.append((float(t), float(value)))

    def _prune(self, now):
        while self.items and now - self.items[0][0] > self.window:
            self.items.popleft()

    def stats(self, now):
        """(mean, p95, max, n) over the window, Nones when empty."""
        self._prune(now)
        if not self.items:
            return None, None, None, 0
        v = np.fromiter((x for _, x in self.items), float, len(self.items))
        return float(v.mean()), float(np.percentile(v, 95)), float(v.max()), len(v)


class LatencyMonitor:
    def __init__(self, cfg, clock):
        """cfg: HandTrackingConfig, clock: ClockSync."""
        self.cfg = cfg
        self.clock = clock
        w = cfg.latency.window
        self.comm = SlidingWindow(w)
        self.filter = SlidingWindow(w)
        self.processing = SlidingWindow(w)

    def add_comm(self, now, value):
        self.comm.add(now, value)

    def add_filter(self, now, value):
        self.filter.add(now, value)

    def add_processing(self, now, value):
        self.processing.add(now, value)

    def report(self, now):
        lc = self.cfg.latency
        synced = self.clock.synced(now)
        c_mean, c_p95, c_max, c_n = self.comm.stats(now)
        p_mean, p_p95, p_max, _ = self.processing.stats(now)
        total = None
        if c_p95 is not None and p_p95 is not None:
            total = lc.tracking_latency + c_p95 + p_p95
        exceeded = not synced or total is None or total > lc.budget
        return LatencyReport(
            clock_offset=self.clock.offset, synced=synced, rtt=self.clock.last_rtt,
            comm_mean=c_mean, comm_p95=c_p95, comm_max=c_max,
            processing_mean=p_mean, processing_p95=p_p95, processing_max=p_max,
            tracking_latency=lc.tracking_latency, total_p95=total, budget=lc.budget, budget_exceeded=exceeded,
            window=lc.window, samples=c_n, stamp=now)
