"""Runtime latency monitoring.

Stages, all on the PC clock:

    capture (Quest, converted with the clock offset) -> bridge receive -> filter output (hand/state) -> safety out

- comm: bridge receive - capture, for every hand sample with a Quest timestamp, once the clock is synced
- filter: hand/state publish time - bridge receive of the newest sample in it (logged, not in the report)
- processing: SafetyState.stamp - SafetyState.hand_stamp, i.e. bridge receive to supervisor output, counted once per
  new hand_stamp (the first output that accounts for that sample), so repeats while no new sample arrives (tracking
  lost, a 30 Hz Quest against the 30 Hz supervisor) don't add the sample's growing age

A negative comm mean means the Quest stamps are ahead of the PC clock: they are not capture times (for example the
predicted display time of the pose), so the real latency is underestimated. `NegativeCommWatch` turns that into a
warning when it lasts.

`total_mean = tracking_latency + comm_mean + processing_mean` (a moving average over the window) is checked against
the budget, so a short spike doesn't send the supervisor to fallback; a lasting slowdown still does. Single late
samples are handled where they matter: the supervisor uses each sample's own age in S_p, and max_sample_age marks a
hand stale. `total_p95` is still reported and logged. The budget counts as exceeded while the clock is not synced
or while comm or processing has no samples in the window, so the supervisor starts in fallback and only leaves it
on measured numbers.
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
        total = total_mean = None
        if c_p95 is not None and p_p95 is not None:
            total = lc.tracking_latency + c_p95 + p_p95
            total_mean = lc.tracking_latency + c_mean + p_mean
        exceeded = not synced or total_mean is None or total_mean > lc.budget
        return LatencyReport(
            clock_offset=self.clock.offset, synced=synced, rtt=self.clock.last_rtt,
            comm_mean=c_mean, comm_p95=c_p95, comm_max=c_max,
            processing_mean=p_mean, processing_p95=p_p95, processing_max=p_max,
            tracking_latency=lc.tracking_latency, total_p95=total, total_mean=total_mean, budget=lc.budget, budget_exceeded=exceeded,
            window=lc.window, samples=c_n, stamp=now)


class NegativeCommWatch:
    """Warns once when the comm mean stays negative for `hold` seconds, and again after it was fine in between."""

    def __init__(self, hold=5.0):
        self.hold = hold
        self.since = None
        self.warned = False

    def update(self, now, comm_mean):
        """Returns the warning text when it is due, else None."""
        if comm_mean is None or comm_mean >= 0.0:
            self.since, self.warned = None, False
            return None
        if self.since is None:
            self.since = now
        if not self.warned and now - self.since >= self.hold:
            self.warned = True
            return (f"comm latency negative for {now - self.since:.0f} s (mean {comm_mean * 1000:.0f} ms): the Quest "
                    "stamps are ahead of the PC clock, so they are not capture times (predicted display time?) and "
                    "the latency is underestimated. Check HandStreamer's quest_stamp and the clock sync.")
        return None
