import csv

import pytest

from interfaces.messages import SafetyState
import task.metrics
from task.metrics import RunMetrics, classify
from task.summarize import latest_run, summarize


def safety(scale=1.0, stop=False, mode="normal", reason="", fallback=False):
    return SafetyState(speed_scale=scale, stop=stop, mode=mode, reason=reason, fallback=fallback)


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_classify():
    assert classify(safety()) == "clear"
    assert classify(safety(0.5)) == "slow"
    assert classify(safety(0.0, stop=True)) == "stop"
    assert classify(safety(0.0, stop=True, mode="monitored_stop")) == "clear"
    assert classify(safety(0.0, stop=True, mode="release")) == "clear"
    assert classify(safety(0.0, stop=True, mode="fallback")) == "stop"
    assert classify(safety(0.0, stop=True, mode="fallback", fallback=True)) == "fallback"
    assert classify(safety(1.0, mode="fallback", fallback=True)) == "fallback"


def test_idle_wait_and_interventions(tmp_path, monkeypatch):
    monkeypatch.setattr(task.metrics, "MAX_DT", 10.0)
    m = RunMetrics(run_dir=tmp_path)
    m.tick(0.0, False, False)
    m.start(10.0, "sorting", alpha=0.5)
    m.tick(10.0, False, True)
    m.tick(11.0, False, True)
    m.tick(12.0, True, False)
    m.tick(14.0, True, False)
    m.tick(15.0, False, True)
    m.job_started(11.0, 3)
    m.safety(12.0, safety(0.5), arm_busy=True)
    m.safety(12.5, safety(0.0, stop=True, reason="hand"), arm_busy=True)
    m.safety(13.0, safety(), arm_busy=True)
    m.safety(13.2, safety(0.4), arm_busy=False)
    m.job_ended(14.0, 3, "placed")
    m.cube_done("robot")
    m.cube_done("human")
    row = m.finish(15.0)
    assert row["duration_s"] == 5.0
    assert row["arm_idle_s"] == pytest.approx(2.0)
    assert row["arm_idle_frac"] == pytest.approx(0.4)
    assert row["human_wait_s"] == pytest.approx(2.0)
    assert row["slowdowns"] == 1 and row["slowdown_s"] == pytest.approx(0.5)
    assert row["stops"] == 1 and row["stop_s"] == pytest.approx(0.5)
    assert row["robot_cubes"] == 1 and row["human_cubes"] == 1 and row["robot_jobs"] == 1
    trials = read(tmp_path / "trials.csv")
    events = read(tmp_path / "events.csv")
    assert trials[0]["scenario"] == "sorting"
    assert {e["kind"] for e in events} == {"slowdown", "stop", "robot_job"}
    assert next(e for e in events if e["kind"] == "stop")["note"] == "hand"


def test_dt_is_capped(tmp_path):
    m = RunMetrics(run_dir=tmp_path)
    m.start(0.0, "sorting")
    m.tick(0.0, False, False)
    m.tick(10.0, False, False)
    assert m.finish(10.0)["arm_idle_s"] == pytest.approx(0.5)


def test_handover_events(tmp_path):
    m = RunMetrics(run_dir=tmp_path)
    m.start(0.0, "handover")
    m.requested(1.0, 5)
    assert m.waiting_for() == [5]
    m.job_started(1.0, 5)
    m.safety(3.0, safety(0.0, stop=True, mode="monitored_stop"), arm_busy=True)
    m.handover_stopped(4.0, 5)
    assert m.waiting_for() == []
    m.released(5.5, 5)
    assert m.waiting_for() == []
    m.job_ended(7.0, 5, "handed over")
    m.requested(8.0, 6)
    m.handover_cancelled(9.0, 6, "timeout")
    m.requested(9.5, 7)
    row = m.finish(10.0, completed=False)
    assert row["handovers"] == 1
    assert row["handover_mean_s"] == pytest.approx(1.5)
    assert row["request_to_release_mean_s"] == pytest.approx(4.5)
    assert row["handovers_cancelled"] == 1 and row["requests"] == 3
    assert row["stops"] == 0 and row["completed"] == 0
    kinds = [e["kind"] for e in read(tmp_path / "events.csv")]
    assert "request_open" in kinds and "request_cancelled" in kinds


def test_summarize(tmp_path):
    root = tmp_path / "runs"
    run = root / "20261202_180000"
    m = RunMetrics(run_dir=run)
    for scenario, t0 in (("sorting", 0.0), ("handover", 100.0)):
        m.start(t0, scenario)
        m.tick(t0, False, False)
        m.tick(t0 + 0.4, False, True)
        if scenario == "handover":
            m.requested(t0 + 1, 2)
            m.handover_stopped(t0 + 2, 2)
            m.released(t0 + 3, 2)
        m.finish(t0 + 20.0)
    m.start(200.0, "sorting")
    m.finish(201.0, completed=False)
    assert latest_run(root) == run
    text = summarize(run)
    assert "sorting (1 trial(s))" in text and "handover (1 trial(s))" in text
    assert "handover (arm stopped -> released)" in text
    assert "sorting (2 trial(s))" in summarize(run, include_incomplete=True)


def test_fallback_counted_apart_from_slowdowns_and_stops(tmp_path):
    m = RunMetrics(run_dir=tmp_path)
    m.start(0.0, "handover")
    m.safety(1.0, safety(0.5), arm_busy=True)
    m.safety(2.0, safety(0.0, stop=True, mode="fallback", fallback=True), arm_busy=True)
    m.safety(2.5, safety(1.0, mode="fallback", fallback=True), arm_busy=True)
    m.safety(3.5, safety(0.0, stop=True), arm_busy=True)
    m.safety(4.0, safety(), arm_busy=True)
    m.safety(5.0, safety(1.0, mode="fallback", fallback=True), arm_busy=True)
    snap = m.snapshot(6.0, True)
    assert snap["fallbacks"] == 2 and snap["fallback_s"] == pytest.approx(2.5)
    assert m.running
    row = m.finish(6.0)
    assert row == {**snap, "date": row["date"]}
    assert row["slowdowns"] == 1 and row["slowdown_s"] == pytest.approx(1.0)
    assert row["stops"] == 1 and row["stop_s"] == pytest.approx(0.5)
    assert row["fallbacks"] == 2 and row["fallback_s"] == pytest.approx(2.5)


def test_handover_human_wait_ends_when_the_cube_is_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(task.metrics, "MAX_DT", 10.0)
    m = RunMetrics(run_dir=tmp_path)
    m.start(0.0, "handover")
    m.tick(1.0, True, False)
    m.requested(1.0, 4)
    for t in (2.0, 3.0):
        m.tick(t, True, bool(m.waiting_for()))
    m.handover_stopped(3.0, 4)
    for t in (4.0, 5.0):
        m.tick(t, True, bool(m.waiting_for()))
    m.released(5.0, 4)
    assert m.finish(6.0)["human_wait_s"] == pytest.approx(2.0)


def test_safety_episodes_are_the_same_code_for_the_sim():
    from task.metrics import SafetyEpisodes, episode_totals
    events = []
    eps = SafetyEpisodes(lambda kind, a, b, note: events.append({"kind": kind, "duration_s": b - a}))
    for t, msg, busy in ((0.0, safety(0.5), True), (1.0, safety(0.5), False), (2.0, safety(0.0, stop=True), True),
                         (2.4, safety(0.0, stop=True, mode="monitored_stop"), True)):
        eps.feed(t, msg, busy)
    eps.close(3.0)
    assert episode_totals(events) == {"slowdowns": 1, "slowdown_s": 1.0, "stops": 1, "stop_s": 0.4,
                                      "fallbacks": 0, "fallback_s": 0}
