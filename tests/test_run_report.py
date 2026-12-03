import csv

from tools import run_report

LOG = """\
10:00:00.000 root INFO: logging to /x/logs/run.log
10:00:00.100 hand_estimator INFO: latency log in /elsewhere/logs/latency/RUN1
10:00:00.200 supervisor INFO: mode normal -> fallback (latency budget exceeded)
10:00:01.000 quest_bridge INFO: receiving hand from the Quest
10:00:02.000 supervisor INFO: mode fallback -> normal
10:00:03.000 supervisor INFO: mode normal -> fallback (hand invalid (left: tracking lost), lost 0.10 s, could be 0.40 m from the arm, inside S_p 0.56 m)
10:00:03.000 supervisor INFO: zone clear -> stop (hand-arm 0.612 m, 2.0 s in clear, fallback): hand 0.61 m
10:00:04.500 supervisor INFO: fallback ended after 1.50 s (cause: hand invalid (left: tracking lost))
10:00:04.500 supervisor INFO: mode fallback -> normal
10:00:04.500 supervisor INFO: zone stop -> clear (hand-arm 0.700 m, 1.5 s in stop, normal)
10:00:05.000 task INFO: bringing tag 16
10:00:06.000 task INFO: handover point for tag 16: palm [0.7, 0.1, 0.1] predicted [0.7, 0.1, 0.1] -> [0.3, 0.1, 0.1] pitch 0 deg
10:00:06.100 supervisor INFO: mode normal -> handover_approach
10:00:09.000 supervisor INFO: mode handover_approach -> monitored_stop
10:00:09.100 task INFO: handover: tag 16 ready, reach in
10:00:10.000 supervisor INFO: zone clear -> stop (hand-arm 0.150 m, 5.0 s in clear, monitored_stop): arm moving
10:00:10.200 supervisor INFO: zone stop -> clear (hand-arm 0.120 m, 0.2 s in stop, monitored_stop)
10:00:11.000 supervisor INFO: release triggered by fingertips: fingertip 0.030 m from the target for 0.3 s
10:00:11.000 supervisor INFO: mode monitored_stop -> release
10:00:11.500 supervisor INFO: mode release -> retreat
10:00:11.600 task INFO: handed tag 16 over
10:00:14.000 task INFO: handover of tag 16 done in 8.0 s
10:00:15.000 supervisor INFO: mode retreat -> normal
"""


def write_latency(d):
    d.mkdir(parents=True)
    with open(d / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "kind", "side", "seq", "value", "extra"])
        for i in range(10):
            w.writerow([f"{100 + i:.6f}", "comm", "right", i, f"{0.02 + 0.001 * i:.6f}", ""])
            w.writerow([f"{100 + i:.6f}", "processing", "", "", "0.010000", ""])
        w.writerow(["100.000000", "clock", "", 1, "5.000000", "rtt=0.008000 used=1"])
        w.writerow(["100.000000", "valid", "left", 1, "1.000000", ""])
        w.writerow(["103.000000", "valid", "left", 50, "0.000000", "tracking lost"])
        w.writerow(["104.000000", "valid", "left", 60, "1.000000", ""])
        w.writerow(["110.000000", "comm", "left", 70, "0.020000", ""])
    with open(d / "reports.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clock_offset", "synced", "rtt", "comm_mean", "comm_p95", "comm_max", "processing_mean",
                    "processing_p95", "processing_max", "tracking_latency", "total_p95", "budget", "budget_exceeded",
                    "window", "samples", "stamp"])
        for i, over in enumerate([False, False, True, True, False]):
            w.writerow([5.0, True, 0.008, 0.02, 0.03, 0.03, 0.01, 0.02, 0.02, 0.03, 0.13 if over else 0.08, 0.12,
                        over, 2.0, 10, 100 + i])


def test_run_report_on_a_small_log(tmp_path):
    log = tmp_path / "logs" / "run.log"
    log.parent.mkdir()
    log.write_text(LOG)
    write_latency(tmp_path / "logs" / "latency" / "RUN1")
    text = run_report.report(log)
    assert "latency RUN1" in text
    assert "RTT p50 8 ms" in text
    assert "comm (capture -> PC)             p50 24 ms" in text
    assert "over budget (120 ms): 2/5 reports (40.0%) in 1 spell(s)" in text
    assert "fallback: 2 episode(s), 3.3 s" in text
    assert "startup, before the Quest stream (latency budget exceeded)" in text
    line = next(x for x in text.splitlines() if x.strip().startswith("hand invalid (left: tracking lost)"))
    assert line.split()[-7:] == ["1", "x,", "1.5", "s", "(longest", "1.5", "s)"]
    assert "stops: 2, 1.7 s" in text
    assert "false stops (no hand within 0.30 m at the start): 1, 1.5 s" in text
    assert "1. tag 16: request 0.0 s, ready +4.1 s, release +6.0 s (fingertips), taken +6.6 s; taken" in text
    assert "left: valid 90% of 10.0 s, 1 loss(es) (tracking lost 1)" in text


def test_run_report_without_latency_folder_or_validity_events(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(LOG.replace("latency log in /elsewhere/logs/latency/RUN1", "something else"))
    text = run_report.report(log)
    assert "no latency folder found" in text
    assert "fallbacks from an invalid hand: left 1" in text
