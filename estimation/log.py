"""Latency log for offline analysis: one folder per run under `latency.log_dir` (relative to the repo root),
`events.csv` with every single measurement and `reports.csv` with every published LatencyReport.

events.csv columns: t (PC time it was measured), kind, side, seq, value (seconds), extra
kinds: comm (capture to bridge receive), filter (bridge receive to hand/state), processing (bridge receive to
safety output), clock (offset of one reply, extra = rtt and whether it was used), lost (number of missing samples
before seq), reset (filter restart), valid (HandState validity changed: 1 valid, 0 invalid with the reason in extra,
for tracking statistics), pose_lead (quest_pose_stamp - quest_stamp: how far the pose the Quest sent is predicted
ahead of its capture stamp)
"""
import csv
import dataclasses
import time
from pathlib import Path

from interfaces.messages import LatencyReport

ROOT = Path(__file__).resolve().parents[1]
REPORT_FIELDS = [f.name for f in dataclasses.fields(LatencyReport)]


class LatencyLog:
    def __init__(self, log_dir, run_name=None, flush_every=1.0):
        d = Path(log_dir)
        if not d.is_absolute():
            d = ROOT / d
        self.dir = d / (run_name or time.strftime("%Y%m%d_%H%M%S"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self._events_f = open(self.dir / "events.csv", "w", newline="")
        self._reports_f = open(self.dir / "reports.csv", "w", newline="")
        self.events = csv.writer(self._events_f)
        self.events.writerow(["t", "kind", "side", "seq", "value", "extra"])
        self.reports = csv.writer(self._reports_f)
        self.reports.writerow(REPORT_FIELDS)
        self.flush_every = flush_every
        self._last_flush = time.time()

    def event(self, t, kind, value, side="", seq="", extra=""):
        self.events.writerow([f"{t:.6f}", kind, side, "" if seq is None else seq,
                              "" if value is None else f"{value:.6f}", extra])
        self._maybe_flush()

    def report(self, r):
        self.reports.writerow(["" if getattr(r, k) is None else getattr(r, k) for k in REPORT_FIELDS])
        self._maybe_flush()

    def _maybe_flush(self):
        now = time.time()
        if now - self._last_flush > self.flush_every:
            self.flush()
            self._last_flush = now

    def flush(self):
        self._events_f.flush()
        self._reports_f.flush()

    def close(self):
        self.flush()
        self._events_f.close()
        self._reports_f.close()
