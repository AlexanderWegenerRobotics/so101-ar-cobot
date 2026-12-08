"""Metrics that make the sorting, handover and stacking scenarios comparable, one run directory per task node start.

    logs/runs/<YYYYmmdd_HHMMSS>/trials.csv     one row per trial
    logs/runs/<YYYYmmdd_HHMMSS>/events.csv     one row per robot job, handover, request, slowdown, stop
    logs/runs/<YYYYmmdd_HHMMSS>/handovers.csv  stacking: one row per handover (cube)

This module is the one implementation of the metric definitions (documented in task/README.md, Metrics). The task
node uses `RunMetrics` live; the sim (sim/handover/metrics.py) reads the task node's row and uses `SafetyEpisodes`
for the bus side, so the numbers mean the same in both.

Definitions (all while a trial runs, seconds):
- arm idle: the robot has no job (no cube in progress; driving home counts as idle).
- human wait: sorting: the human has no cube in hand and none suggested, while cubes are still open, i.e. only the
  robot's work is left. Handover: a request (pointing) is open and its cube is not ready to take yet (request until
  the supervisor's monitored stop at the handover point). The reach and the release dwell are the human's own time.
- interventions, each `SafetyState` while the robot has a job is one of:
  - handover hold: modes monitored_stop and release, part of the handover, not an intervention
  - fallback: `SafetyState.fallback` true, counted as its own episode whatever it did to the speed (fallbacks,
    fallback_s), never as a slowdown or stop
  - stop: `stop` true (stops, stop_s), slowdown: `speed_scale < 1` (slowdowns, slowdown_s), from SSM (or the fixed
    rule when SSM is off)
- handover duration: arm stands at the handover point (monitored stop) -> gripper open. Request to release:
  pointing -> gripper open.
- task completion time: Go -> all done (trial duration).
- stacking, per handover (cube): located = handover point locked and published, stopped = monitored stop, released =
  gripper open, placed = the cube entered the stacking zone or left the workspace (backdated: it is counted gone_time
  later). human wait = previous cube placed (or Go) -> stopped, robot wait = stopped -> released, reach lead =
  stopped - palm first within near_radius of the target, move lead = stopped - start of the palm's final approach (the
  last time its speed toward the target rose above the threshold before it first came within near_radius; motion
  that stops on the way, e.g. at the get-ready ring, starts over), handover cycle = located -> released, approach_* = slowdowns / stops / fallbacks while
  the supervisor is in handover_approach. makespan = Go -> the last cube of the pyramid placed.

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
                "request_to_release_mean_s", "slowdowns", "slowdown_s", "stops", "stop_s", "fallbacks", "fallback_s",
                "makespan_s", "placed", "dropped", "human_took", "robot_wait_s", "human_wait_mean_s",
                "robot_wait_mean_s", "reach_lead_mean_s", "move_lead_mean_s", "handover_cycle_mean_s",
                "approach_slowdowns", "approach_slowdown_s", "approach_stops", "approach_stop_s", "approach_fallbacks",
                "approach_fallback_s"]
METRIC_FIELDS = TRIAL_FIELDS[6:]
EVENT_FIELDS = ["trial", "scenario", "kind", "tag_id", "start_s", "end_s", "duration_s", "note"]
HANDOVER_FIELDS = ["trial", "index", "tag_id", "slot", "outcome", "located_s", "stopped_s", "released_s", "placed_s",
                   "human_wait_s", "robot_wait_s", "reach_lead_s", "move_lead_s", "handover_cycle_s",
                   "approach_slowdowns", "approach_slowdown_s", "approach_stops", "approach_stop_s",
                   "approach_fallbacks", "approach_fallback_s"]
APPROACH_MODE = "handover_approach"
HANDOVER_HOLD_MODES = ("monitored_stop", "release")
MAX_DT = 0.5


EPISODE_KIND = {"slow": "slowdown", "stop": "stop", "fallback": "fallback"}


def classify(msg):
    """clear, fallback, stop or slow for one SafetyState (see the definitions above)."""
    if getattr(msg, "mode", "normal") in HANDOVER_HOLD_MODES:
        return "clear"
    if getattr(msg, "fallback", False):
        return "fallback"
    if msg.stop:
        return "stop"
    if msg.speed_scale < 1.0 - 1e-3:
        return "slow"
    return "clear"


class SafetyEpisodes:
    """Turns a stream of SafetyStates into intervention episodes (slowdown, stop, fallback). `on_episode(kind, start,
    end, note)` is called when one ends. Used by RunMetrics and by the sim metrics."""

    def __init__(self, on_episode):
        self.on_episode = on_episode
        self.state = "clear"
        self.since = None
        self.reason = ""

    def feed(self, t, msg, arm_busy=True):
        """The episode's note is the reason of its first SafetyState."""
        state = classify(msg) if arm_busy else "clear"
        if state == self.state:
            return
        if self.state != "clear":
            self.on_episode(EPISODE_KIND[self.state], self.since, t, self.reason)
        self.state, self.since, self.reason = state, t, msg.reason or ""

    def open_episode(self):
        """(kind, start) of the episode still running, or None."""
        return (EPISODE_KIND[self.state], self.since) if self.state != "clear" else None

    def close(self, t, note=""):
        if self.state != "clear":
            self.on_episode(EPISODE_KIND[self.state], self.since, t, f"{self.reason} ({note})" if note else self.reason)
        self.state, self.since = "clear", None


def episode_totals(events, prefix=""):
    """slowdowns, slowdown_s, stops, stop_s, fallbacks, fallback_s from episode events (dicts with kind, duration_s),
    each name with `prefix` (approach_: the episodes during handover_approach, kinds approach_slowdown, ...)."""
    out = {}
    for kind, n_key, s_key in (("slowdown", "slowdowns", "slowdown_s"), ("stop", "stops", "stop_s"),
                               ("fallback", "fallbacks", "fallback_s")):
        d = [e["duration_s"] for e in events if e["kind"] == prefix + kind]
        out[prefix + n_key], out[prefix + s_key] = len(d), round(sum(d), 2)
    return out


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
                       "handovers_cancelled": 0, "placed": 0, "dropped": 0, "human_took": 0}
        self.events = []
        self.open = {}
        self.ready = set()
        self.stack = []
        self.stack_done_t = None
        self.safety_eps = SafetyEpisodes(lambda kind, a, b, note: self._event(kind, None, a, b, note))
        self.approach_eps = SafetyEpisodes(self._approach_episode)

    def _rel(self, t):
        return round(t - self.t0, 3)

    def _make_event(self, kind, tag, start, end, note=""):
        return {"trial": self.trial, "scenario": self.scenario, "kind": kind, "tag_id": tag,
                "start_s": self._rel(start), "end_s": self._rel(end), "duration_s": round(end - start, 3), "note": note}

    def _event(self, kind, tag, start, end, note=""):
        self.events.append(self._make_event(kind, tag, start, end, note))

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
        self.safety_eps.feed(t, msg, arm_busy)
        self.approach_eps.feed(t, msg, arm_busy and getattr(msg, "mode", "normal") == APPROACH_MODE)

    def _approach_episode(self, kind, start, end, note):
        kind = "approach_" + kind
        self._event(kind, None, start, end, note)
        rec = next((r for r in reversed(self.stack) if r["located"] <= start), None)
        if rec is not None:
            rec["approach"].append({"kind": kind, "duration_s": round(end - start, 3)})

    # ----- stacking, one record per handover (see the definitions above)

    def _stack_rec(self, tag):
        return next((r for r in reversed(self.stack) if r["tag"] == tag), None)

    def stack_located(self, t, tag):
        if self.running:
            self.stack.append({"tag": tag, "located": t, "stopped": None, "released": None, "placed": None,
                               "end": None, "near": None, "move": None, "moving_since": None, "slot": "",
                               "outcome": "",
                               "approach": []})

    def stack_hand(self, t, tag, near, moving):
        """The palm is within near_radius of the target (near) / moves toward it faster than the threshold (moving),
        from the handover point being located until the release. near counts the first time; the final approach
        starts when the palm began moving toward the target without stopping before that first near."""
        rec = self._stack_rec(tag) if self.running else None
        if rec is None or rec["released"] is not None or rec["near"] is not None:
            return
        if moving and rec["moving_since"] is None:
            rec["moving_since"] = t
        elif not moving and not near:
            rec["moving_since"] = None
        if near:
            rec["near"] = t
            rec["move"] = rec["moving_since"] if rec["moving_since"] is not None else t

    def stack_placed(self, t, tag, slot):
        """t: when the cube actually entered the zone or left the workspace (it is counted gone_time later)."""
        self.count("placed")
        rec = self._stack_rec(tag) if self.running else None
        if rec is not None:
            rec["placed"], rec["end"], rec["slot"], rec["outcome"] = t, t, slot, "placed"

    def stack_outcome(self, tag, outcome):
        """dropped (into its bin after a cancelled handover, or given up) or human_took (left the workspace without
        a handover)."""
        self.count(outcome)
        rec = self._stack_rec(tag) if self.running else None
        if rec is not None and not rec["outcome"]:
            rec["outcome"] = outcome

    def stack_done(self, t):
        if self.running and self.stack_done_t is None:
            self.stack_done_t = t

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
        if self.running:
            self.ready.add(tag)
            rec = self._stack_rec(tag)
            if rec is not None and rec["stopped"] is None and rec["released"] is None:
                rec["stopped"] = t

    def released(self, t, tag):
        self.ready.discard(tag)
        rec = self._stack_rec(tag) if self.running else None
        if rec is not None and rec["released"] is None:
            rec["released"] = t
        self._close(("handover", tag), t, "handover", tag)
        self._close(("request", tag), t, "request_to_release", tag)

    def handover_cancelled(self, t, tag, reason):
        self.count("handovers_cancelled")
        self.ready.discard(tag)
        rec = self._stack_rec(tag) if self.running else None
        if rec is not None and rec["released"] is None and rec["end"] is None:
            rec["end"], rec["outcome"] = t, "cancelled"
        self._close(("handover", tag), t, "handover_cancelled", tag, reason)
        self._close(("request", tag), t, "request_cancelled", tag, reason)

    def request_dropped(self, t, tag, reason):
        self.ready.discard(tag)
        self._close(("request", tag), t, "request_cancelled", tag, reason)

    def waiting_for(self):
        """Tags with an open request whose cube is not ready to take yet (the human wait in the handover scenario).
        Empty while no trial runs (e.g. switching to handover while paused)."""
        if not self.running:
            return []
        return [k[1] for k in self.open if isinstance(k, tuple) and k[0] == "request" and k[1] not in self.ready]

    def _closed_events(self, t, note="trial ended"):
        """Every event, with whatever is still open closed at t (nothing is changed)."""
        events = list(self.events)
        for key, start in self.open.items():
            kind = key if isinstance(key, str) else {"job": "robot_job", "request": "request_open",
                                                     "handover": "handover_open"}[key[0]]
            events.append(self._make_event(kind, None if isinstance(key, str) else key[1], start, t, note))
        ep = self.safety_eps.open_episode()
        if ep is not None:
            events.append(self._make_event(ep[0], None, ep[1], t, note))
        ep = self.approach_eps.open_episode()
        if ep is not None:
            events.append(self._make_event("approach_" + ep[0], None, ep[1], t, note))
        return events

    def stack_rows(self, t=None):
        """One dict per stacking handover in HANDOVER_FIELDS, times relative to Go."""
        rows = []
        prev_end = self.t0
        rel = (lambda v: "" if v is None else round(v - self.t0, 3))
        diff = (lambda a, b: "" if a is None or b is None else round(a - b, 3))
        for i, r in enumerate(sorted(self.stack, key=lambda r: r["located"])):
            wait = "" if r["stopped"] is None or prev_end is None else round(max(r["stopped"] - prev_end, 0.0), 3)
            open_ep = self.approach_eps.open_episode() if t is not None and r is self.stack[-1] else None
            approach = list(r["approach"]) + ([{"kind": "approach_" + open_ep[0], "duration_s": t - open_ep[1]}]
                                             if open_ep is not None and open_ep[1] >= r["located"] else [])
            rows.append({"trial": self.trial, "index": i, "tag_id": r["tag"], "slot": r["slot"],
                         "outcome": r["outcome"] or "open", "located_s": rel(r["located"]),
                         "stopped_s": rel(r["stopped"]), "released_s": rel(r["released"]), "placed_s": rel(r["placed"]),
                         "human_wait_s": wait, "robot_wait_s": diff(r["released"], r["stopped"]),
                         "reach_lead_s": diff(r["stopped"], r["near"]), "move_lead_s": diff(r["stopped"], r["move"]),
                         "handover_cycle_s": diff(r["released"], r["located"]),
                         **episode_totals(approach, "approach_")})
            prev_end = r["end"] if r["end"] is not None else r["released"]
        return rows

    def _row(self, t, completed, events):
        duration = t - self.t0

        def durations(kind):
            return [e["duration_s"] for e in events if e["kind"] == kind]
        handovers = durations("handover")
        stack = self.stack_rows(t)

        def column(key):
            return [r[key] for r in stack if r[key] != ""]
        human_wait = round(sum(column("human_wait_s")), 2) if self.scenario == "stacking" \
            else round(self.acc["human_wait_s"], 2)
        return {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "trial": self.trial, "scenario": self.scenario,
                "completed": int(completed), "layout": self.layout if self.layout is not None else "default",
                "alpha": self.alpha if self.alpha is not None else "", "duration_s": round(duration, 2),
                "arm_idle_s": round(self.acc["arm_idle_s"], 2),
                "arm_idle_frac": round(self.acc["arm_idle_s"] / duration, 3) if duration > 0 else "",
                "human_wait_s": human_wait, **self.counts,
                "handovers": len(handovers), "handover_mean_s": _mean(handovers),
                "handover_max_s": round(max(handovers), 2) if handovers else "",
                "request_to_release_mean_s": _mean(durations("request_to_release")), **episode_totals(events),
                "makespan_s": round(self.stack_done_t - self.t0, 2) if self.stack_done_t is not None else "",
                "robot_wait_s": round(sum(column("robot_wait_s")), 2) if stack else "",
                "human_wait_mean_s": _mean(column("human_wait_s")), "robot_wait_mean_s": _mean(column("robot_wait_s")),
                "reach_lead_mean_s": _mean(column("reach_lead_s")), "move_lead_mean_s": _mean(column("move_lead_s")),
                "handover_cycle_mean_s": _mean(column("handover_cycle_s")), **episode_totals(events, "approach_")}

    def snapshot(self, t, completed):
        """The row the trial would get if it ended at t, without ending it (the sim reads this at its own end)."""
        if not self.running:
            return self.last_row
        return self._row(t, completed, self._closed_events(t))

    def finish(self, t, completed=True):
        if not self.running:
            return None
        self.tick(t, True, False)
        self.events = self._closed_events(t)
        stack = self.stack_rows(t)
        self.open = {}
        self.safety_eps.state = "clear"
        ev = self.events
        row = self._row(t, completed, ev)
        self.approach_eps.state = "clear"
        self.t0 = None
        self.last_row = row
        self.last_stack = stack
        self._write(row, ev, stack)
        if self.log is not None:
            self.log.info("metrics " + ", ".join(f"{k} {v}" for k, v in row.items() if k != "date"))
        return row

    def _write(self, row, events, stack=()):
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            files = [("trials.csv", TRIAL_FIELDS, [row]), ("events.csv", EVENT_FIELDS, events)]
            if stack:
                files.append(("handovers.csv", HANDOVER_FIELDS, stack))
            for name, fields, rows in files:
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
