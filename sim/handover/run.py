"""Run sim scenarios and write their metrics.

    python -m sim.handover.run                                   every scenario in config/sim_handover.yaml
    python -m sim.handover.run static_handover catch_up
    python -m sim.handover.run static_handover --seeds 0 1 2 --set quest.loss_prob=0.05
    mjpython -m sim.handover.run static_handover --viewer --realtime 1

Writes to logs/sim_handover/<time>/ (gitignored): metrics.csv (one row per scenario and seed), timeseries and
events per run, the resolved config, and run.log with every node's log.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import yaml

from sim.handover.metrics import write_rows
from sim.handover.scenarios import ROOT, Scenario, parse_value, scenario_config, scenario_names

SHOWN = ["scenario", "seed", "completed", "duration_s", "arm_idle_s", "human_wait_s", "slowdowns", "slowdown_s", "stops",
         "stop_s", "fallbacks", "fallback_s", "handover_mean_s", "request_to_release_mean_s", "min_clearance_moving_m",
         "contact_moving_s"]


def parse_sets(items):
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        out[key.strip()] = parse_value(value)
    return out


def table(rows, keys):
    cells = [[str(r.get(k, "")) for k in keys] for r in rows]
    widths = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    lines = ["  ".join(k.ljust(w) for k, w in zip(keys, widths))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def run_one(name, seed, overrides, out, viewer=False, realtime=0.0, timeseries=True):
    cfg = scenario_config(name, {**overrides, "seed": seed})
    tag = f"{name}_seed{seed}"
    if cfg.get("task") and cfg["task"]["node"] == "task.node:TaskManager":
        cfg["task"]["params"] = {**(cfg["task"].get("params") or {}), "metrics_dir": str(out / f"task_{tag}")}
    (out / f"config_{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    wall = time.monotonic()
    sc = Scenario(cfg, viewer=viewer, realtime=realtime)
    row = sc.run()
    wall = time.monotonic() - wall
    row["wall_time_s"] = round(wall, 1)
    row["realtime_factor"] = round(row["sim_time_s"] / max(wall, 1e-6), 1)
    if timeseries:
        sc.metrics.write_timeseries(out / f"timeseries_{tag}.csv")
    (out / f"events_{tag}.json").write_text(json.dumps(
        {"hand": {k: round(v, 3) for k, v in sc.driver.events.items()}, "stream": {
            k: v for k, v in sc.stream.stats.items() if k != "comm"}}, indent=2))
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", help=f"default: all ({', '.join(scenario_names())})")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--set", action="append", metavar="KEY=VALUE", help="override, e.g. quest.loss_prob=0.05")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--viewer", action="store_true", help="MuJoCo viewer (mjpython on macOS)")
    parser.add_argument("--realtime", type=float, default=0.0, help="pace at this multiple of real time, 0: max")
    parser.add_argument("--no-timeseries", action="store_true")
    args = parser.parse_args(argv)
    names = args.scenarios or scenario_names()
    overrides = parse_sets(args.set)
    out = args.out or ROOT / "logs" / "sim_handover" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s",
                        handlers=[logging.FileHandler(out / "run.log")], force=True)
    rows = []
    for name in names:
        for seed in args.seeds:
            print(f"running {name} seed {seed} ...", flush=True)
            logging.getLogger("sim_handover").info(f"===== {name} seed {seed}")
            rows.append(run_one(name, seed, overrides, out, args.viewer, args.realtime, not args.no_timeseries))
            r = rows[-1]
            print(f"  {r['end_reason']}, {r['sim_time_s']} s sim in {r['wall_time_s']} s", flush=True)
            write_rows(out / "metrics.csv", rows)
    print()
    print(table(rows, SHOWN))
    print(f"\nmetrics: {out / 'metrics.csv'}")
    return rows


if __name__ == "__main__":
    main()
