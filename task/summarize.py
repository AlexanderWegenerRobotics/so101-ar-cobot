"""Summarize one metrics run (task/metrics.py), per scenario.

    python -m task.summarize                       # newest run in logs/runs
    python -m task.summarize logs/runs/20261202_1800
    python -m task.summarize --all                 # include trials that were reset before they finished
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

from task.metrics import RUNS

TRIAL_COLUMNS = [("duration_s", "task completion time [s]"), ("arm_idle_s", "arm idle [s]"),
                 ("arm_idle_frac", "arm idle fraction"), ("human_wait_s", "human wait [s]"),
                 ("slowdowns", "slowdowns"), ("slowdown_s", "slowdown time [s]"), ("stops", "stops"),
                 ("stop_s", "stop time [s]"), ("fallbacks", "fallbacks"),
                 ("fallback_s", "fallback time [s]"), ("robot_cubes", "robot cubes"), ("human_cubes", "human cubes"),
                 ("handovers", "handovers"), ("handovers_cancelled", "handovers cancelled")]
EVENT_KINDS = [("handover", "handover (arm stopped -> released) [s]"),
               ("request_to_release", "request -> released [s]"), ("robot_job", "robot job [s]"),
               ("slowdown", "slowdown [s]"), ("stop", "stop [s]"), ("fallback", "fallback [s]")]


def latest_run(root=RUNS):
    runs = sorted(p for p in Path(root).glob("*") if (p / "trials.csv").exists())
    return runs[-1] if runs else None


def read(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def numbers(rows, key):
    out = []
    for r in rows:
        try:
            out.append(float(r[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def stat(xs):
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.2f}"
    return f"{statistics.mean(xs):.2f} +- {statistics.stdev(xs):.2f} (min {min(xs):.2f}, max {max(xs):.2f})"


def summarize(run_dir, include_incomplete=False):
    run_dir = Path(run_dir)
    trials = read(run_dir / "trials.csv")
    events = read(run_dir / "events.csv")
    if not include_incomplete:
        keep = {(r["trial"]) for r in trials if r["completed"] == "1"}
        trials = [r for r in trials if r["trial"] in keep]
        events = [e for e in events if e["trial"] in keep]
    lines = [f"run {run_dir.name}: {len(trials)} trial(s)" + ("" if include_incomplete else " (completed only)")]
    for scenario in sorted({r["scenario"] for r in trials}):
        rows = [r for r in trials if r["scenario"] == scenario]
        ev = [e for e in events if e["scenario"] == scenario]
        lines.append(f"\n{scenario} ({len(rows)} trial(s))")
        for key, label in TRIAL_COLUMNS:
            xs = numbers(rows, key)
            if xs and any(xs):
                lines.append(f"  {label:<42} {stat(xs)}")
        for kind, label in EVENT_KINDS:
            xs = numbers([e for e in ev if e["kind"] == kind], "duration_s")
            if xs:
                lines.append(f"  {label:<42} n {len(xs)}, {stat(xs)}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", nargs="?", help="run directory (default: newest in logs/runs)")
    ap.add_argument("--all", action="store_true", help="include trials that did not complete")
    a = ap.parse_args(argv)
    run = Path(a.run) if a.run else latest_run()
    if run is None or not (run / "trials.csv").exists():
        print("no metrics run found", file=sys.stderr)
        return 1
    print(summarize(run, a.all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
