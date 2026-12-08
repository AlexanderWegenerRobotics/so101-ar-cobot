import csv

import numpy as np
import pytest

from estimation import (ClockSync, ConstantVelocityKalman, HandTracker, LatencyMonitor, SlidingWindow,
                        predict_hand_state)
from estimation.log import LatencyLog
from estimation.node import HandStateEstimator
from interfaces.config import load_hand_tracking_config
from interfaces.messages import (ClockSyncReply, ClockSyncRequest, HandSample, HandState, LatencyReport,
                                 SafetyState, Topic)

OFFSET = 1234.567
T0 = 1_700_000_000.0


def cfg(**sections):
    return load_hand_tracking_config(sections or None)


def truth(t):
    """Palm path: slow circle plus a reach, base frame."""
    w = 2.0
    p = np.array([0.30 + 0.08 * np.cos(w * t), 0.10 * np.sin(w * t), 0.15 + 0.05 * np.sin(0.5 * w * t)])
    v = np.array([-0.08 * w * np.sin(w * t), 0.10 * w * np.cos(w * t), 0.05 * 0.5 * w * np.cos(0.5 * w * t)])
    return p, v


def reply(rng, t_pc, offset=OFFSET, seq=0, up=None, down=None):
    up = rng.exponential(0.008) + 0.002 if up is None else up
    down = rng.exponential(0.008) + 0.002 if down is None else down
    t2 = t_pc + up + offset
    t3 = t2 + 0.001
    return ClockSyncReply(seq=seq, pc_send=t_pc, quest_recv=t2, quest_send=t3, pc_recv=t3 - offset + down)


def quest_stream(rng, duration=4.0, rate=60.0, drop=0.1, swap=0.05, pos_std=0.005, vel_std=0.05,
                 latency=0.02, jitter=0.01, side="right"):
    """(arrival time, HandSample) sorted by arrival, Quest clock = PC clock + OFFSET."""
    out = []
    for seq, k in enumerate(range(int(duration * rate))):
        t = T0 + k / rate
        if rng.random() < drop:
            continue
        p, v = truth(t - T0)
        arrival = t + latency + rng.exponential(jitter)
        out.append((arrival, HandSample(side=side, tracked=True, position=(p + rng.normal(0, pos_std, 3)).tolist(),
                                        velocity=(v + rng.normal(0, vel_std, 3)).tolist(),
                                        quest_stamp=t + OFFSET, seq=seq, recv_stamp=arrival)))
    out.sort(key=lambda a: a[0])
    for i in range(len(out) - 1):
        if rng.random() < swap:
            out[i], out[i + 1] = out[i + 1], out[i]
    return out


def synced_clock(rng, n=8):
    c = ClockSync(keep=8, max_rtt=0.1)
    for i in range(n):
        c.add(reply(rng, T0 - 5 + 0.5 * i, seq=i))
    return c


def test_clock_sync_converges_with_asymmetric_jitter():
    rng = np.random.default_rng(0)
    c = ClockSync(keep=8, max_rtt=0.1, min_samples=3)
    assert c.offset is None and not c.synced(T0)
    for i in range(40):
        c.add(reply(rng, T0 + 0.5 * i, seq=i))
    assert c.synced(T0 + 20)
    assert c.offset == pytest.approx(OFFSET, abs=0.004)
    assert abs(c.offset - OFFSET) <= c.offset_rtt / 2 + 1e-9
    assert c.to_pc(OFFSET + 5.0) == pytest.approx(5.0, abs=0.004)


def test_clock_sync_rejects_slow_negative_and_duplicate_replies_and_times_out():
    rng = np.random.default_rng(1)
    c = ClockSync(keep=4, max_rtt=0.05, min_samples=2, timeout=2.0)
    assert not c.add(reply(rng, T0, seq=1, up=0.2, down=0.01))
    bad = reply(rng, T0, seq=2)
    bad.pc_recv = bad.pc_send - 0.5
    assert not c.add(bad)
    assert c.add(reply(rng, T0 + 0.5, seq=3, up=0.004, down=0.004))
    assert not c.add(reply(rng, T0 + 0.6, seq=3))
    assert c.add(reply(rng, T0 + 1.0, seq=4, up=0.004, down=0.004))
    assert c.synced(T0 + 1.1)
    assert c.offset == pytest.approx(OFFSET, abs=1e-6)
    assert not c.synced(T0 + 10.0)


def test_kalman_constant_velocity_converges_and_covariance_shrinks():
    rng = np.random.default_rng(2)
    kf = ConstantVelocityKalman(3.0, 0.01, 0.15, 0.05, 1.0)
    p0, v = np.array([0.2, 0.0, 0.1]), np.array([0.4, -0.2, 0.1])
    stds, vel = [], []
    for k in range(120):
        t = k / 60
        kf.update(t, p0 + v * t + rng.normal(0, 0.01, 3), v + rng.normal(0, 0.15, 3), seq=k)
        stds.append(np.sqrt(np.trace(kf.P[:3, :3])))
        vel.append(kf.x[3:].copy())
    t = 2.0
    x, P = kf.predict(t)
    assert np.linalg.norm(x[:3] - (p0 + v * t)) < 0.015
    assert np.linalg.norm(np.mean(vel[60:], axis=0) - v) < 0.04
    assert np.linalg.norm(x[3:] - v) < 0.25
    assert stds[-1] < stds[0]
    x2, P2 = kf.predict(t + 0.1)
    assert np.trace(P2) > np.trace(P)
    assert np.allclose(np.linalg.eigvalsh(P2) > 0, True)


def test_kalman_position_only_measurement_estimates_velocity():
    kf = ConstantVelocityKalman(3.0, 0.005, 0.15, 0.05, 1.0)
    v = np.array([0.5, 0.0, 0.0])
    for k in range(60):
        kf.update(k / 60, v * k / 60)
    assert np.linalg.norm(kf.x[3:] - v) < 0.05


def test_kalman_reordered_equals_in_order_and_old_duplicates_dropped():
    rng = np.random.default_rng(3)
    samples = []
    for k in range(40):
        p, v = truth(k / 60)
        samples.append((k / 60, p + rng.normal(0, 0.01, 3), v + rng.normal(0, 0.1, 3), k))
    a = ConstantVelocityKalman(3.0, 0.01, 0.15, 0.05, 1.0)
    for s in samples:
        a.update(*s[:3], seq=s[3])
    b = ConstantVelocityKalman(3.0, 0.01, 0.15, 0.05, 1.0)
    order = list(range(40))
    order[10], order[12] = order[12], order[10]
    order[30], order[31] = order[31], order[30]
    results = [b.update(*samples[i][:3], seq=samples[i][3]) for i in order]
    assert results.count("reordered") == 3
    assert np.allclose(a.x, b.x) and np.allclose(a.P, b.P)
    assert b.update(*samples[39][:3], seq=39) == "dropped"
    assert b.update(*samples[0][:3], seq=0) == "dropped"


def test_predict_hand_state():
    P = np.diag([1e-4] * 3 + [1e-2] * 3)
    s = HandState(side="right", valid=True, position=[0.3, 0.0, 0.1], velocity=[0.5, 0.0, -0.2], covariance=P,
                  sample_age=0.03, stamp=10.0)
    p = predict_hand_state(s, 0.15, 3.0)
    assert p.position == pytest.approx([0.375, 0.0, 0.07])
    assert p.stamp == pytest.approx(10.15) and p.sample_age == pytest.approx(0.18)
    assert p.position_std([1, 0, 0]) > s.position_std([1, 0, 0])
    bad = HandState(side="right", valid=False, reason="stale")
    assert predict_hand_state(bad, 0.15, 3.0) is bad


def run_tracker(tracker, stream, clock, query_every=1 / 30):
    """Feed samples by arrival time and query the state on a fixed tick, returning (t, state) pairs."""
    out = []
    t = stream[0][0]
    i = 0
    while i < len(stream):
        while i < len(stream) and stream[i][0] <= t:
            tracker.add(stream[i][1], stream[i][0], clock)
            i += 1
        out.append((t, tracker.state(t)))
        t += query_every
    return out


def test_tracker_state_converges_with_offset_jitter_drops_and_reordering():
    rng = np.random.default_rng(4)
    stream = quest_stream(rng)
    clock = synced_clock(rng)
    tr = HandTracker("right", cfg())
    states = run_tracker(tr, stream, clock)
    assert tr.lost > 0 and tr.out_of_order > 0
    errs, verrs, ages = [], [], []
    for t, s in states[30:]:
        assert s.valid, s.reason
        p, v = truth(t - T0)
        errs.append(np.linalg.norm(np.array(s.position) - p))
        verrs.append(np.linalg.norm(np.array(s.velocity) - v))
        ages.append(s.sample_age)
    assert np.sqrt(np.mean(np.square(errs))) < 0.012
    assert np.sqrt(np.mean(np.square(verrs))) < 0.12
    assert 0.015 < np.median(ages) < 0.08
    raw_err = []
    for t, s in states[30:]:
        p_old, _ = truth(t - s.sample_age - T0)
        raw_err.append(np.linalg.norm(p_old - truth(t - T0)[0]))
    assert np.mean(errs) < np.mean(raw_err)


def test_tracker_validity_tracking_lost_stale_covariance_and_confidence():
    rng = np.random.default_rng(5)
    clock = synced_clock(rng)
    tr = HandTracker("left", cfg())
    assert tr.state(T0).reason == "no data"
    p, v = truth(0)
    for k in range(10):
        t = T0 + k / 60
        tr.add(HandSample("left", True, position=p.tolist(), velocity=v.tolist(), quest_stamp=t + OFFSET, seq=k,
                          recv_stamp=t + 0.02), t + 0.02, clock)
    t_last = T0 + 9 / 60
    assert tr.state(t_last + 0.03).valid
    assert tr.state(t_last + 0.2).reason == "stale"
    tr.add(HandSample("left", False, quest_stamp=t_last + 1 / 60 + OFFSET, seq=10, recv_stamp=t_last + 0.04),
           t_last + 0.04, clock)
    s = tr.state(t_last + 0.05)
    assert not s.valid and s.reason == "tracking lost"
    info = tr.add(HandSample("left", True, position=p.tolist(), quest_stamp=t_last + 2 / 60 + OFFSET, seq=11,
                             confidence=0.2, recv_stamp=t_last + 0.06), t_last + 0.06, clock)
    assert info.result == "low confidence"
    assert tr.state(t_last + 0.06).valid
    assert tr.state(t_last + 0.2).reason == "stale"
    strict = HandTracker("left", cfg(validity={"max_position_std": 0.001}))
    strict.add(HandSample("left", True, position=p.tolist(), quest_stamp=T0 + OFFSET, seq=0, recv_stamp=T0),
               T0, clock)
    assert strict.state(T0 + 0.05).reason == "covariance"


def test_tracker_resets_after_gap_and_on_time_basis_change():
    rng = np.random.default_rng(6)
    clock = synced_clock(rng)
    tr = HandTracker("right", cfg())
    for k in range(5):
        tr.add(HandSample("right", True, position=[0.2, 0, 0.1], recv_stamp=T0 + k / 60, seq=k), T0 + k / 60)
    assert tr.basis == "recv"
    tr.add(HandSample("right", True, position=[0.2, 0, 0.1], quest_stamp=T0 + 0.1 + OFFSET,
                      recv_stamp=T0 + 0.12, seq=5), T0 + 0.12, clock)
    assert tr.basis == "quest" and tr.resets == 1
    tr.add(HandSample("right", True, position=[0.4, 0, 0.1], quest_stamp=T0 + 1.0 + OFFSET,
                      recv_stamp=T0 + 1.02, seq=6), T0 + 1.02, clock)
    assert tr.resets == 2
    assert tr.state(T0 + 1.03).position[0] == pytest.approx(0.4, abs=1e-6)


def test_sliding_window_stats():
    w = SlidingWindow(1.0)
    assert w.stats(0.0) == (None, None, None, 0)
    for i in range(100):
        w.add(i * 0.01, i * 0.001)
    mean, p95, mx, n = w.stats(0.99)
    assert n == 100 and mx == pytest.approx(0.099) and p95 == pytest.approx(0.094, abs=0.001)
    assert w.stats(1.5)[3] == 50


def test_latency_monitor_budget():
    rng = np.random.default_rng(7)
    c = cfg(latency={"budget": 0.10, "tracking_latency": 0.03})
    clock = ClockSync(keep=8, max_rtt=0.1)
    mon = LatencyMonitor(c, clock)
    r = mon.report(T0)
    assert isinstance(r, LatencyReport) and r.budget_exceeded and not r.synced
    for i in range(5):
        clock.add(reply(rng, T0 + 0.5 * i, seq=i))
    now = T0 + 2.5
    for i in range(50):
        mon.add_comm(now - i * 0.01, 0.02)
    r = mon.report(now)
    assert r.synced and r.budget_exceeded and r.total_p95 is None
    for i in range(50):
        mon.add_processing(now - i * 0.01, 0.01)
    r = mon.report(now)
    assert not r.budget_exceeded
    assert r.total_p95 == pytest.approx(0.06) and r.total_mean == pytest.approx(0.06) and r.samples == 50
    for i in range(50):
        mon.add_comm(now, 0.2)
    assert mon.report(now).budget_exceeded


def test_short_latency_spike_stays_within_budget_lasting_one_does_not():
    rng = np.random.default_rng(7)
    c = cfg(latency={"budget": 0.12, "tracking_latency": 0.03, "window": 2.0})
    clock = ClockSync(keep=8, max_rtt=0.1)
    mon = LatencyMonitor(c, clock)
    for i in range(5):
        clock.add(reply(rng, T0 + 0.5 * i, seq=i))
    now = T0 + 2.5
    for i in range(120):
        t = now - 2.0 + i / 60
        mon.add_comm(t, 0.15 if i >= 110 else 0.01)
        mon.add_processing(t, 0.012)
    r = mon.report(now)
    assert r.total_p95 > r.budget and not r.budget_exceeded
    for i in range(60):
        mon.add_comm(now + i / 60, 0.15)
        mon.add_processing(now + i / 60, 0.012)
    assert mon.report(now + 1.0).budget_exceeded


def test_latency_log_writes_csv(tmp_path):
    log = LatencyLog(tmp_path, run_name="run")
    log.event(1.0, "comm", 0.021, "right", 3)
    log.report(LatencyReport(clock_offset=1.0, synced=True, comm_p95=0.02))
    log.close()
    rows = list(csv.reader(open(tmp_path / "run" / "events.csv")))
    assert rows[1][1] == "comm" and float(rows[1][4]) == pytest.approx(0.021)
    reports = list(csv.DictReader(open(tmp_path / "run" / "reports.csv")))
    assert reports[0]["synced"] == "True"


class FakeSub:
    def __init__(self):
        self.queue = []

    def drain(self):
        out, self.queue = self.queue, []
        return out


def test_node_step_publishes_states_reports_and_clock_requests(monkeypatch):
    import estimation.node as node_mod
    rng = np.random.default_rng(8)
    clock_now = [T0]
    monkeypatch.setattr(node_mod.time, "time", lambda: clock_now[0])
    n = HandStateEstimator(log=False, config={"latency": {"budget": 0.2}})
    n.setup()
    n.sub = FakeSub()
    published = []
    n.publish = lambda topic, msg: published.append((topic, msg))
    stream = quest_stream(rng, duration=3.0)
    i = 0
    t = T0
    while t < T0 + 3.0:
        clock_now[0] = t
        while i < len(stream) and stream[i][0] <= t:
            n.sub.queue.append((Topic.HAND, stream[i][1]))
            i += 1
        reqs = [m for tp, m in published if tp == Topic.CLOCK_REQUEST]
        if reqs and isinstance(reqs[-1], ClockSyncRequest) and not getattr(reqs[-1], "_answered", False):
            reqs[-1]._answered = True
            n.sub.queue.append((Topic.CLOCK_REPLY, reply(rng, reqs[-1].pc_send, seq=reqs[-1].seq)))
        states = [m for tp, m in published if tp == Topic.HAND_STATE]
        if states and states[-1].recv_stamp is not None:
            n.sub.queue.append((Topic.SAFETY, SafetyState(1.0, hand_stamp=states[-1].recv_stamp, stamp=t)))
        n.step()
        t += 1 / 60
    topics = {tp for tp, _ in published}
    assert {Topic.HAND_STATE, Topic.LATENCY, Topic.CLOCK_REQUEST} <= topics
    assert 4 <= sum(tp == Topic.CLOCK_REQUEST for tp, _ in published) <= 8
    last = [m for tp, m in published if tp == Topic.LATENCY][-1]
    assert last.synced and last.clock_offset == pytest.approx(OFFSET, abs=0.005)
    assert 0.02 < last.comm_mean < 0.06 and last.processing_p95 is not None
    assert not last.budget_exceeded
    s = [m for tp, m in published if tp == Topic.HAND_STATE][-1]
    assert s.valid and np.linalg.norm(np.array(s.position) - truth(clock_now[0] - T0)[0]) < 0.03


def test_staleness_limit_is_the_sample_age_and_covariance_is_the_backup():
    c = cfg()
    v = c.validity
    for rate in (30.0, 60.0):
        tr = HandTracker("right", c)
        for k in range(60):
            t = T0 + k / rate
            tr.add(HandSample("right", True, position=[0.3, 0.0, 0.2], velocity=[0.0, 0.0, 0.0], seq=k,
                              recv_stamp=t), t)
        last = T0 + 59 / rate
        before = tr.state(last + v.max_sample_age - 0.005)
        assert before.valid and before.position_std() < v.max_position_std
        assert tr.state(last + v.max_sample_age + 0.005).reason == "stale"
        supervisor_limit = v.max_sample_age + 1.0 / 30.0
        assert tr.state(last + supervisor_limit).position_std() < v.max_position_std


def test_processing_latency_counted_once_per_hand_stamp():
    n = HandStateEstimator(log=False)
    n.setup()
    for k in range(5):
        n.handle(Topic.SAFETY, SafetyState(1.0, hand_stamp=T0, stamp=T0 + 0.02 + k / 30), T0 + k / 30)
    n.handle(Topic.SAFETY, SafetyState(1.0, hand_stamp=T0 + 0.1, stamp=T0 + 0.13), T0 + 0.2)
    _, p95, mx, count = n.monitor.processing.stats(T0 + 0.2)
    assert count == 2 and mx == pytest.approx(0.03, abs=1e-5)


def test_negative_comm_mean_warns_once_while_it_lasts():
    from estimation.latency import NegativeCommWatch
    w = NegativeCommWatch(hold=5.0)
    assert w.update(0.0, -0.013) is None
    assert w.update(4.9, -0.013) is None
    msg = w.update(5.0, -0.013)
    assert msg and "negative" in msg and "-13 ms" in msg
    assert w.update(6.0, -0.013) is None
    assert w.update(7.0, 0.02) is None
    assert w.update(8.0, None) is None
    assert w.update(9.0, -0.01) is None
    assert w.update(14.0, -0.01)
