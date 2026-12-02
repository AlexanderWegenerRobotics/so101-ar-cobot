"""Metrics that make the sorting and the handover scenario comparable, one run directory per task node start.

    logs/runs/<YYYYmmdd_HHMMSS>/trials.csv   one row per trial
    logs/runs/<YYYYmmdd_HHMMSS>/events.csv   one row per robot job, handover, request, slowdown, stop

Definitions (all while a trial runs, seconds):
- arm idle: the robot has no job (no cube in progress; driving home counts as idle).
- human wait: sorting: the human has no cube in hand and none suggested, while cubes are still open, i.e. only the
  robot's work is left. Handover: a request (pointing) is open and its cube has not been released yet.
- slowdown / stop: supervisor interventions while the robot has a job. `stop: true` is a stop, `speed_scale < 1`
  a slowdown. The monitored stop at the handover point (modes monitored_stop and release) is part of the handover,
  not an intervention.
- handover duration: arm stands at the handover point -> gripper open. Request to release: pointing -> gripper open.
- task completion time: Go -> all done (trial duration).

`summarize.py` prints the comparison for a run.
"""
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "logs" / "runs"

TRIAL_FIELDS = ["date", "trial", "scenario", "completed", "layout", "alpha", "duration_s", "arm_idle_s",
                "arm_idle_frac", "human_wait_s", "robot_jobs", "robot_cubes", "human_cubes", "robot_failures",
                "requests", "handovers", "handovers_cancelled", "handover_mean_s", "handover_max_s",
                "request_to_release_mean_s", "slowdowns", "slowdown_s", "stops", "stop_s"]
EVENT_FIELDS = ["trial", "scenario", "kind", "tag_id", "start_s", "end_s", "duration_s", "note"]
HANDOVER_HOLD_MODES = ("monitored_stop", "release")
MAX_DT = 0.5


def classify(msg):
    """clear, slow or stop for one SafetyState."""
    if getattr(msg, "mode", "normal") in HANDOVER_HOLD_MODES:
        return "clear"
    if msg.stop:
        return "stop"
    if msg.speed_scale < 1.0 - 1e-3:
        return "slow"
    return "clear"


def _mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else ""


class RunMetrics:
    """Event driven; every method takes the time `t` explicitly, so it is testable without a clock."""

    def __init__(self, log=None, run_dir=None):
        self.log = log
        self.run_dir = Path(run_dir) if run_dir is not None else RUNS / time.strftime("%Y%m%d_%H%M%S")
        self.trial = 0
        self.t0 = None
        self.last_row = None

    @property
    def running(self):
        return self.t0 is not None

    def start(self, t, scenario, alpha=None, layout=None):
        if self.running:
            return
        self.trial += 1
        self.t0 = t
        self.scenario = scenario
        self.alpha = alpha
        self.layout = layout
        self.last_tick = None
        self.acc = {"arm_idle_s": 0.0, "human_wait_s": 0.0}
        self.counts = {"robot_jobs": 0, "robot_cubes": 0, "human_cubes": 0, "robot_failures": 0, "requests": 0,
                       "handovers_cancelled": 0}
        self.events = []
        self.open = {}
        self.safety_state = "clear"

    def _rel(self, t):
        return round(t - self.t0, 3)

    def _event(self, kind, tag, start, end, note=""):
        self.events.append({"trial": self.trial, "scenario": self.scenario, "kind": kind, "tag_id": tag,
                            "start_s": self._rel(start), "end_s": self._rel(end),
                            "duration_s": round(end - start, 3), "note": note})

    def _open(self, key, t):
        if self.running:
            self.open.setdefault(key, t)

    def _close(self, key, t, kind, tag=None, note=""):
        if not self.running or key not in self.open:
            return None
        start = self.open.pop(key)
        self._event(kind, tag, start, t, note)
        return t - start

    def tick(self, t, arm_busy, human_waiting):
        if not self.running:
            return
        if self.last_tick is not None:
            dt = min(max(t - self.last_tick, 0.0), MAX_DT)
            if not arm_busy:
                self.acc["arm_idle_s"] += dt
            if human_waiting:
                self.acc["human_wait_s"] += dt
        self.last_tick = t

    def count(self, key, n=1):
        if self.running:
            self.counts[key] += n

    def safety(self, t, msg, arm_busy):
        if not self.running:
            return
        state = classify(msg) if arm_busy else "clear"
        if state == self.safety_state:
            return
        if self.safety_state != "clear":
            kind = "slowdown" if self.safety_state == "slow" else "stop"
            self._close(kind, t, kind, note=msg.reason or "")
        if state != "clear":
            self._open("slowdown" if state == "slow" else "stop", t)
        self.safety_state = state

    def job_started(self, t, tag):
        self.count("robot_jobs")
        self._open(("job", tag), t)

    def job_ended(self, t, tag, outcome):
        self._close(("job", tag), t, "robot_job", tag, outcome)

    def cube_done(self, who):
        self.count("robot_cubes" if who == "robot" else "human_cubes")

    def requested(self, t, tag):
        self.count("requests")
        self._open(("request", tag), t)

    def handover_stopped(self, t, tag):
        self._open(("handover", tag), t)

    def released(self, t, tag):
        self._close(("handover", tag), t, "handover", tag)
        self._close(("request", tag), t, "request_to_release", tag)

    def handover_cancelled(self, t, tag, reason):
        self.count("handovers_cancelled")
        self._close(("handover", tag), t, "handover_cancelled", tag, reason)
        self._close(("request", tag), t, "request_cancelled", tag, reason)

    def request_dropped(self, t, tag, reason):
        self._close(("request", tag), t, "request_cancelled", tag, reason)

    def waiting_for(self):
        """Tags with an open request (for the human wait in the handover scenario)."""
        return [k[1] for k in self.open if isinstance(k, tuple) and k[0] == "request"]

    def finish(self, t, completed=True):
        if not self.running:
            return None
        self.tick(t, True, False)
        for key in list(self.open):
            kind = key if isinstance(key, str) else {"job": "robot_job", "request": "request_open",
                                                     "handover": "handover_open"}[key[0]]
            tag = None if isinstance(key, str) else key[1]
            self._close(key, t, kind, tag, "trial ended")
        duration = t - self.t0
        ev = self.events

        def durations(kind):
            return [e["duration_s"] for e in ev if e["kind"] == kind]
        handovers = durations("handover")
        row = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "trial": self.trial, "scenario": self.scenario,
               "completed": int(completed), "layout": self.layout if self.layout is not None else "default",
               "alpha": self.alpha if self.alpha is not None else "", "duration_s": round(duration, 2),
               "arm_idle_s": round(self.acc["arm_idle_s"], 2),
               "arm_idle_frac": round(self.acc["arm_idle_s"] / duration, 3) if duration > 0 else "",
               "human_wait_s": round(self.acc["human_wait_s"], 2), **self.counts,
               "handovers": len(handovers), "handover_mean_s": _mean(handovers),
               "handover_max_s": round(max(handovers), 2) if handovers else "",
               "request_to_release_mean_s": _mean(durations("request_to_release")),
               "slowdowns": len(durations("slowdown")), "slowdown_s": round(sum(durations("slowdown")), 2),
               "stops": len(durations("stop")), "stop_s": round(sum(durations("stop")), 2)}
        self.t0 = None
        self.last_row = row
        self._write(row, ev)
        if self.log is not None:
            self.log.info("metrics " + ", ".join(f"{k} {v}" for k, v in row.items() if k != "date"))
        return row

    def _write(self, row, events):
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            for name, fields, rows in (("trials.csv", TRIAL_FIELDS, [row]), ("events.csv", EVENT_FIELDS, events)):
                path = self.run_dir / name
                new = not path.exists()
                with open(path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    if new:
                        w.writeheader()
                    w.writerows(rows)
        except OSError as e:
            if self.log is not None:
                self.log.warning(f"could not write metrics to {self.run_dir}: {e}")
