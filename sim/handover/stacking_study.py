"""Task 9 analysis: preview vs late, the ready_standoff sweep and handover_from hand vs fixed, in the sim.

    python -m sim.handover.stacking_study                         all three, 5 seeds, one run after the other
    python -m sim.handover.stacking_study sweep --seeds 0 1 2 --jobs 2

Each seed also draws its own cube layout (layout_seed = 100 + seed). Writes logs/stacking_study/<time>/ (gitignored):
runs.csv (one row per run: the task node's trial row plus the sim ground truth), handovers.csv (one row per handover,
from the task node's handovers.csv) and summary.md (mean +- std per condition, the tables for the report).

Resumable: every finished run leaves result.json in its own folder and is not run again with the same --out, so a
long study can be split (--budget: stop starting new runs after this many seconds, then run the command again).
"""
import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim.handover.metrics import write_rows
from sim.handover.scenarios import ROOT

STANDOFFS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
STUDIES = {
    "conditions": [("preview", "stacking_preview", {}), ("late", "stacking_late", {})],
    "sweep": [(f"standoff {d:.2f}", "stacking_preview", {"task.params.stacking.ready_standoff": d}) for d in STANDOFFS],
    "handover_from": [(f"fixed {cond}", scen, {"task.params.stacking.handover_from": "fixed"})
                      for cond, scen in (("preview", "stacking_preview"), ("late", "stacking_late"))],
}
COLUMNS = [("completed", "done"), ("makespan_s", "makespan [s]"), ("human_wait_mean_s", "human wait / cube [s]"),
           ("robot_wait_mean_s", "robot wait / cube [s]"), ("reach_lead_mean_s", "reach lead [s]"),
           ("move_lead_mean_s", "move lead [s]"), ("handover_cycle_mean_s", "handover cycle [s]"),
           ("approach_slowdowns", "approach slowdowns"), ("approach_slowdown_s", "approach slowdown [s]"),
           ("approach_stops", "approach stops"), ("approach_stop_s", "approach stop [s]"),
           ("handovers_cancelled", "cancelled"), ("placed", "placed"), ("contact_moving_s", "contact moving [s]")]


def run(job):
    label, scenario, overrides, seed, out = job
    import logging
    from sim.handover.run import run_one
    sub = folder(out, label, seed)
    sub.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s",
                        handlers=[logging.FileHandler(sub / "run.log")], force=True)
    row = run_one(scenario, seed, {**overrides, "layout_seed": 100 + seed}, sub, timeseries=False)
    handovers = []
    for path in sub.glob("task_*/handovers.csv"):
        with open(path, newline="") as f:
            handovers += [{"condition": label, "seed": seed, **r} for r in csv.DictReader(f)]
    result = ({"condition": label, **row}, handovers)
    (sub / "result.json").write_text(json.dumps(result))
    return result


def folder(out, label, seed):
    return out / f"{label.replace(' ', '_')}_seed{seed}"


def finished(out, label, seed):
    path = folder(out, label, seed) / "result.json"
    return tuple(json.loads(path.read_text())) if path.exists() else None


def stats(rows, key):
    vals = []
    for r in rows:
        try:
            vals.append(float(r.get(key, "")))
        except (TypeError, ValueError):
            pass
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"


def markdown(title, labels, rows):
    head = "| condition | n | " + " | ".join(c[1] for c in COLUMNS) + " |"
    lines = [f"### {title}", "", head, "|" + "---|" * (len(COLUMNS) + 2)]
    for label in labels:
        sel = [r for r in rows if r["condition"] == label]
        lines.append(f"| {label} | {len(sel)} | " + " | ".join(stats(sel, c[0]) for c in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("studies", nargs="*", help=f"default: all ({', '.join(STUDIES)})")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--jobs", type=int, default=1, help="processes; >1 needs RAM and races on sim/generated/scene_manifest.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--budget", type=float, help="s, start no new run after this (resume with the same --out)")
    args = parser.parse_args(argv)
    unknown = set(args.studies) - set(STUDIES)
    if unknown:
        parser.error(f"unknown studies {sorted(unknown)}, use {list(STUDIES)}")
    args.studies = args.studies or list(STUDIES)
    out = args.out or ROOT / "logs" / "stacking_study" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(label, scen, ov, seed, out) for study in args.studies for label, scen, ov in STUDIES[study]
            for seed in args.seeds]
    t0 = time.monotonic()
    todo = [j for j in jobs if finished(out, j[0], j[3]) is None]
    if args.budget is not None:
        if args.jobs > 1:
            raise SystemExit("--budget needs --jobs 1")
        results = []
        for j in todo:
            if time.monotonic() - t0 > args.budget:
                break
            results.append(run(j))
            print(f"{j[0]} seed {j[3]}: {results[-1][0]['end_reason']}", flush=True)
    elif args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(run, todo))
    else:
        for j in todo:
            run(j)
    rows, handovers = [], []
    for j in jobs:
        res = finished(out, j[0], j[3])
        if res is not None:
            rows.append(res[0])
            handovers += res[1]
    left = len(jobs) - len(rows)
    write_rows(out / "runs.csv", rows)
    if handovers:
        write_rows(out / "handovers.csv", handovers)
    if left:
        print(f"{left} of {len(jobs)} runs left, run the same command again")
        return rows
    text = [f"# Stacking study, seeds {args.seeds}\n"]
    for study in args.studies:
        text.append(markdown(study, [label for label, _, _ in STUDIES[study]], rows))
    (out / "summary.md").write_text("\n".join(text))
    print("\n".join(text))
    print(f"\n{out}")


if __name__ == "__main__":
    main()
