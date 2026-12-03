"""One run at a glance, from the launch log (logs/<time>_<profile>.log) and its latency folder.

    python -m tools.run_report logs/20261203_135905_vr.log
    python -m tools.run_report logs/20261203_135905_vr.log --latency logs/latency/20261203_135907

Sections:
  latency    RTT, clock offset jitter, comm / processing / total p50 and p95, how often over budget
             (needs the latency folder: found from the log's "latency log in" line, or --latency)
  fallback   count and time per cause (which hand, which reason)
  supervisor time per mode, slowdowns and stops with duration, false stops (stops that began with no hand within
             --false-stop m of the arm; distance as the supervisor logged it, nan = not logged)
  handovers  per handover: request -> ready -> release -> taken, outcome
  tracking   per hand: fraction of time the hand state was valid and number of losses (needs the `valid` events
             of the estimator, logs from Dec 3 2026 on; older runs show the fallbacks per hand instead)

Also reads the run.log of `python -m sim.handover.run` (one scenario per run; stamps are sim time there). The latency
section needs the estimator's log on (`log: true`, it is off in the sim scenarios by default).
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LINE = re.compile(r"^(?:\d{4}-\d\d-\d\d )?(\d\d):(\d\d):(\d\d)[.,](\d{3}) (\S+) (\w+): (.*)$")
MODE = re.compile(r"^mode (\w+) -> (\w+)(?: \((.*)\))?$")
ZONE = re.compile(r"^zone (\w+) -> (\w+) \(hand-arm (\S+) m, [\d.]+ s in \w+, (\w+)\)")
INVALID = re.compile(r"hand invalid \((\w+): ([^),]+)")


class Entry:
    __slots__ = ("t", "node", "level", "msg")

    def __init__(self, t, node, level, msg):
        self.t, self.node, self.level, self.msg = t, node, level, msg


def read_log(path):
    out, day, last = [], 0.0, None
    for raw in Path(path).read_text(errors="replace").splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        h, mi, s, ms = (int(x) for x in m.groups()[:4])
        t = h * 3600 + mi * 60 + s + ms / 1000.0 + day
        if last is not None and t < last - 3600:
            day += 86400.0
            t += 86400.0
        last = t
        out.append(Entry(t, m.group(5), m.group(6), m.group(7)))
    return out


def find_latency_dir(entries, log_path):
    for e in entries:
        if e.msg.startswith("latency log in "):
            p = Path(e.msg[len("latency log in "):].strip())
            for cand in (p, Path(log_path).parent / "latency" / p.name):
                if (cand / "events.csv").exists():
                    return cand
    return None


def pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def ms(x):
    return "-" if x is None or not np.isfinite(x) else f"{x * 1000:.0f} ms"


def fmt_s(x):
    return f"{x:.1f} s"


def cause_key(cause):
    m = INVALID.search(cause or "")
    if m:
        return f"hand invalid ({m.group(1)}: {m.group(2).strip()})"
    if not cause:
        return "unknown"
    for sep in (" (", ","):
        if sep in cause:
            cause = cause.split(sep)[0]
    return cause.strip()


def episodes(entries, start_pred, end_pred, t_end):
    """[(start entry, end time)] of the spans between a start and the next end."""
    out, cur = [], None
    for e in entries:
        if cur is None and start_pred(e):
            cur = e
        elif cur is not None and end_pred(e):
            out.append((cur, e.t))
            cur = None
    if cur is not None:
        out.append((cur, t_end))
    return out


def latency_section(lat_dir):
    lines = ["latency"]
    if lat_dir is None:
        return lines + ["  no latency folder found (pass --latency)"], {}
    events = defaultdict(list)
    clock = []
    valid = defaultdict(list)
    with open(lat_dir / "events.csv", newline="") as f:
        for r in csv.DictReader(f):
            kind = r["kind"]
            if kind == "clock":
                if "used=1" in (r["extra"] or ""):
                    rtt = re.search(r"rtt=([\d.eE+-]+)", r["extra"])
                    clock.append((float(r["value"]), float(rtt.group(1)) if rtt else float("nan")))
            elif kind == "valid":
                valid[r["side"]].append((float(r["t"]), r["value"] == "1.000000", r["extra"]))
            elif r["value"]:
                events[kind].append((float(r["t"]), float(r["value"])))
    reports = []
    with open(lat_dir / "reports.csv", newline="") as f:
        reports = list(csv.DictReader(f))
    synced = [r for r in reports if r["synced"] == "True"]
    rtts = [float(r["rtt"]) for r in synced if r["rtt"]]
    offsets = np.array([o for o, _ in clock])
    lines.append(f"  clock sync: {len(clock)} replies used, RTT p50 {ms(pct(rtts, 50))} p95 {ms(pct(rtts, 95))}, "
                 f"offset jitter (std) {ms(float(np.std(offsets - np.median(offsets))) if len(offsets) else None)}")
    for kind, label in (("comm", "comm (capture -> PC)"), ("processing", "processing (PC -> safety out)"),
                        ("pose_lead", "pose stamp ahead of capture")):
        xs = [v for _, v in events.get(kind, [])]
        if xs:
            neg = sum(1 for x in xs if x < 0) / len(xs)
            lines.append(f"  {label:<32} p50 {ms(pct(xs, 50))}  p95 {ms(pct(xs, 95))}  n {len(xs)}"
                         + (f"  ({neg:.0%} negative)" if kind == "comm" and neg > 0 else ""))
    totals = [float(r["total_p95"]) for r in synced if r["total_p95"]]
    if totals:
        lines.append(f"  total_p95 (tracking + comm + processing): p50 {ms(pct(totals, 50))}  p95 {ms(pct(totals, 95))}"
                     f"  max {ms(max(totals))}")
    over = [r for r in synced if r["budget_exceeded"] == "True"]
    if synced:
        budget = float(synced[0]["budget"])
        spells, prev = 0, False
        for r in synced:
            cur = r["budget_exceeded"] == "True"
            spells += int(cur and not prev)
            prev = cur
        lines.append(f"  over budget ({ms(budget)}): {len(over)}/{len(synced)} reports ({len(over) / len(synced):.1%}) "
                     f"in {spells} spell(s) once synced")
    comm = [v for _, v in events.get("comm", [])]
    if comm and np.median(comm) < 0:
        lines.append("  WARNING: comm median is negative, the Quest stamps are ahead of the PC clock (not capture "
                     "times), so the real latency is underestimated")
    return lines, valid


def fallback_section(entries, t_end):
    sup = [e for e in entries if e.node == "supervisor"]
    eps = episodes(sup, lambda e: bool(MODE.match(e.msg)) and MODE.match(e.msg).group(2) == "fallback",
                   lambda e: bool(MODE.match(e.msg)) and MODE.match(e.msg).group(1) == "fallback", t_end)
    quest = next((e.t for e in entries if e.node == "quest_bridge" and e.msg.startswith("receiving hand")), None)
    by = defaultdict(list)
    for start, end in eps:
        cause = cause_key(MODE.match(start.msg).group(3))
        if quest is not None and start.t < quest:
            cause = "startup, before the Quest stream (" + cause + ")"
        by[cause].append(end - start.t)
    total = sum(sum(v) for v in by.values())
    lines = [f"fallback: {len(eps)} episode(s), {fmt_s(total)}"]
    for cause, ds in sorted(by.items(), key=lambda kv: -sum(kv[1])):
        lines.append(f"  {cause:<52} {len(ds):>3} x, {fmt_s(sum(ds)):>7} (longest {fmt_s(max(ds))})")
    return lines


def supervisor_section(entries, t_start, t_end, false_stop):
    sup = [e for e in entries if e.node == "supervisor"]
    mode_time = defaultdict(float)
    mode, since = "normal", t_start
    for e in sup:
        m = MODE.match(e.msg)
        if m:
            mode_time[mode] += e.t - since
            mode, since = m.group(2), e.t
    mode_time[mode] += t_end - since
    total = sum(mode_time.values()) or 1.0
    lines = [f"supervisor ({fmt_s(t_end - t_start)} logged)", "  time per mode: " + ", ".join(
        f"{k} {fmt_s(v)} ({v / total:.0%})" for k, v in sorted(mode_time.items(), key=lambda kv: -kv[1]))]
    zones = []
    for e in sup:
        m = ZONE.match(e.msg)
        if m:
            zones.append((e.t, m.group(1), m.group(2), float(m.group(3)), m.group(4)))
    for kind in ("slow", "stop"):
        eps = []
        for i, (t, _, to, d, md) in enumerate(zones):
            if to == kind:
                end = next((z[0] for z in zones[i + 1:]), t_end)
                eps.append((end - t, d, md))
        if not eps:
            lines.append(f"  {kind}s: none")
            continue
        durs = [x[0] for x in eps]
        by_mode = defaultdict(list)
        for dur, _, md in eps:
            by_mode[md].append(dur)
        lines.append(f"  {kind}s: {len(eps)}, {fmt_s(sum(durs))} (median {fmt_s(float(np.median(durs)))}, longest "
                     f"{fmt_s(max(durs))}); by mode: " + ", ".join(
                         f"{md} {len(v)} x {fmt_s(sum(v))}" for md, v in sorted(by_mode.items())))
        if kind == "stop":
            false = [x for x in eps if np.isfinite(x[1]) and x[1] > false_stop]
            unknown = [x for x in eps if not np.isfinite(x[1])]
            lines.append(f"  false stops (no hand within {false_stop:.2f} m at the start): {len(false)}, "
                         f"{fmt_s(sum(x[0] for x in false))}"
                         + (f"; {len(unknown)} stop(s) without a logged distance" if unknown else ""))
    return lines


def handover_section(entries):
    hos, cur = [], None
    for e in entries:
        msg = e.msg
        m = re.match(r"bringing tag (\d+)", msg)
        if m and e.node == "task":
            hos.append({"tag": int(m.group(1)), "request": e.t})
            continue
        m = re.match(r"handover point for tag (\d+)", msg)
        if m:
            cur = next((h for h in reversed(hos) if h["tag"] == int(m.group(1)) and "outcome" not in h), None)
            if cur is None:
                cur = {"tag": int(m.group(1)), "request": e.t}
                hos.append(cur)
            cur["point"] = e.t
            continue
        if cur is None:
            continue
        if re.match(r"handover: tag \d+ ready", msg):
            cur.setdefault("ready", e.t)
        elif e.node == "supervisor" and msg.startswith("mode monitored_stop -> release"):
            cur.setdefault("release", e.t)
        elif e.node == "supervisor" and msg.startswith("release triggered by"):
            cur.setdefault("trigger", msg[len("release triggered by "):].split(":")[0])
        elif re.match(r"handover: tag \d+ taken out of the closed gripper", msg):
            cur.setdefault("trigger", "taken from the closed gripper")
        elif re.match(r"handed tag \d+ over", msg):
            cur.setdefault("taken", e.t)
        elif re.match(r"handover of tag \d+ done", msg):
            cur["outcome"] = "taken" if "taken" in cur else "done"
            cur = None
        elif msg.startswith("handover cancelled: "):
            cur["outcome"] = "cancelled: " + msg[len("handover cancelled: "):]
            cur = None
        elif re.match(r"robot failed tag \d+: ", msg) or re.match(r"robot stopped tag \d+: ", msg):
            cur["outcome"] = "failed: " + msg.split(": ", 1)[1]
            cur = None
    lines = [f"handovers: {sum(1 for h in hos if 'point' in h)} started, "
             f"{sum(1 for h in hos if h.get('outcome') in ('taken', 'done'))} taken"]
    for i, h in enumerate(hos, 1):
        if "point" not in h:
            continue
        r = h["request"]

        def rel(key):
            return f"{h[key] - r:+.1f} s" if key in h else "-"
        lines.append(f"  {i}. tag {h['tag']}: request 0.0 s, ready {rel('ready')}, release {rel('release')}"
                     + (f" ({h['trigger']})" if "trigger" in h else "")
                     + f", taken {rel('taken')}; {h.get('outcome', 'unfinished')}")
    return lines


def tracking_section(valid, entries, t_end_pc):
    lines = ["hand tracking"]
    if valid:
        for side, evs in sorted(valid.items()):
            evs.sort()
            t0 = evs[0][0]
            span = max(t_end_pc - t0, 1e-9)
            ok_time, losses, reasons = 0.0, 0, defaultdict(int)
            for (t, ok, why), nxt in zip(evs, evs[1:] + [(t_end_pc, None, None)]):
                if ok:
                    ok_time += nxt[0] - t
                elif t > t0 or not ok:
                    losses += 1
                    reasons[why or "?"] += 1
            lines.append(f"  {side}: valid {ok_time / span:.0%} of {fmt_s(span)}, {losses} loss(es)"
                         + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) + ")" if reasons else ""))
        return lines
    per = defaultdict(int)
    for e in entries:
        m = MODE.match(e.msg) if e.node == "supervisor" else None
        if m and m.group(2) == "fallback":
            inv = INVALID.search(m.group(3) or "")
            if inv:
                per[inv.group(1)] += 1
    lines.append("  no hand validity events in this run (estimator before Dec 3); fallbacks from an invalid hand: "
                 + (", ".join(f"{k} {v}" for k, v in sorted(per.items())) or "none"))
    return lines


def report(log_path, lat_dir=None, false_stop=0.3):
    entries = read_log(log_path)
    if not entries:
        return f"{log_path}: no log lines"
    lat_dir = Path(lat_dir) if lat_dir else find_latency_dir(entries, log_path)
    span = [e.t for e in entries if e.node == "supervisor"] or [e.t for e in entries]
    t_start, t_end = span[0], span[-1]
    lat_lines, valid = latency_section(lat_dir)
    t_end_pc = max((evs[-1][0] for evs in valid.values()), default=0.0)
    if lat_dir is not None and valid:
        with open(lat_dir / "events.csv", newline="") as f:
            t_end_pc = max(t_end_pc, max(float(r["t"]) for r in csv.DictReader(f)))
    out = [f"run {Path(log_path).name}" + (f" (latency {lat_dir.name})" if lat_dir else ""), ""]
    out += lat_lines + [""]
    out += fallback_section(entries, t_end) + [""]
    out += supervisor_section(entries, t_start, t_end, false_stop) + [""]
    out += handover_section(entries) + [""]
    out += tracking_section(valid, entries, t_end_pc)
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", help="launch log, e.g. logs/20261203_135905_vr.log")
    ap.add_argument("--latency", help="latency folder (default: from the log)")
    ap.add_argument("--false-stop", type=float, default=0.3, help="m, stops starting farther than this are false")
    a = ap.parse_args(argv)
    if not Path(a.log).exists():
        print(f"no such log: {a.log}", file=sys.stderr)
        return 1
    print(report(a.log, a.latency, a.false_stop))
    return 0


if __name__ == "__main__":
    sys.exit(main())
