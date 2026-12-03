import math

import numpy as np
import pytest

from controls.kinematics import SO101Kinematics
from controls.planner import Planner, Unreachable
from controls.trajectory import Trajectory
from hardware import load_robot_config
from interfaces.config import Region, load_handover_config

DT = 1 / 60


@pytest.fixture(scope="module")
def setup():
    cfg = load_robot_config()
    kin = SO101Kinematics(cfg.get("sim", {}).get("joint_map", {}))
    planner = Planner(kin)
    home = np.array(cfg["home_qpos"][:5], float)
    cube = np.array([0.22, 0.06, 0.015])
    segs, _ = planner.plan_pose(home, (cube, -math.pi / 2, 0.0), 0.25)
    return kin, planner, home, segs[-1].q[-1].copy()


def run(segments, scale=1.0):
    tr = Trajectory(segments)
    qs = [segments[0].q[0]]
    while not tr.done:
        qs.append(tr.advance(DT * scale))
    return np.array(qs)


def end_rates(qs):
    v = np.diff(qs, axis=0) / DT
    a = np.diff(v, axis=0) / DT
    return np.abs(v[-1]).max(), np.abs(a[-1]).max(), np.abs(v).max()


def test_handover_pose_clamps_into_region(setup):
    kin, planner, _, q_grasp = setup
    hcfg = load_handover_config()
    region = hcfg.reachable_region
    pos, pitch = planner.handover_pose([0.6, 0.4, 0.5], hcfg.pitch, 0.0, q_grasp, region)
    assert region.contains(pos)
    assert pos[0] == pytest.approx(region.x[1])
    assert pos[1] == pytest.approx(region.y[1])
    assert pos[2] == pytest.approx(region.z[1])
    assert abs(pitch - hcfg.pitch) <= planner.cfg.pitch_tolerance + 1e-9
    r = kin.ik(pos, pitch, 0.0, q_grasp)
    assert r.ok


def test_handover_pose_walks_to_reachable_point(setup):
    _, planner, _, q_grasp = setup
    region = load_handover_config().reachable_region
    pos, _ = planner.handover_pose([0.15, 0.0, 0.08], 0.0, 0.0, q_grasp, region)
    assert region.contains(pos)
    assert not np.allclose(pos, [0.15, 0.0, 0.08])


def test_handover_pose_unreachable_region_raises(setup):
    _, planner, _, q_grasp = setup
    far = Region(x=(0.7, 0.8), y=(-0.05, 0.05), z=(0.1, 0.2))
    with pytest.raises(Unreachable):
        planner.handover_pose([0.75, 0.0, 0.15], 0.0, 0.0, q_grasp, far)


def test_approach_to_handover_point_ends_at_standstill(setup):
    kin, planner, _, q_grasp = setup
    hcfg = load_handover_config()
    pos, pitch = planner.handover_pose([0.40, -0.05, 0.14], hcfg.pitch, 0.0, q_grasp, hcfg.reachable_region)
    segs, used = planner.plan_pose(q_grasp, (pos, pitch, 0.0), 0.15)
    qs = run(segs)
    v_end, a_end, v_peak = end_rates(qs)
    assert v_peak > 0.05
    assert v_end < 0.02 * v_peak
    assert a_end < 0.5
    p, pitch_end, _ = kin.fk(qs[-1])
    assert np.linalg.norm(p - pos) < 0.003
    assert pitch_end == pytest.approx(used, abs=math.radians(2))


def test_retreat_lifts_then_ends_at_home_at_standstill(setup):
    kin, planner, home, q_grasp = setup
    hcfg = load_handover_config()
    pos, pitch = planner.handover_pose([0.40, 0.0, 0.12], hcfg.pitch, 0.0, q_grasp, hcfg.reachable_region)
    segs, _ = planner.plan_pose(q_grasp, (pos, pitch, 0.0), 0.15)
    q_hand = segs[-1].q[-1]
    retreat = planner.plan_retreat(q_hand, hcfg.retreat_lift, home, 0.15)
    qs = run(retreat)
    assert np.allclose(qs[-1], home, atol=1e-6)
    p0 = kin.fk(q_hand)[0]
    d = next(kin.fk(q)[0] - p0 for q in qs if np.linalg.norm(kin.fk(q)[0] - p0) > 0.04)
    assert d[2] > 3 * np.linalg.norm(d[:2])
    v_end, a_end, v_peak = end_rates(qs)
    assert v_end < 0.02 * v_peak
    assert a_end < 0.5


def test_retreat_from_home_is_empty(setup):
    _, planner, home, _ = setup
    assert planner.plan_retreat(home, 0.0, home, 0.15) == []


def test_speed_scale_zero_holds_and_resumes(setup):
    _, planner, _, q_grasp = setup
    hcfg = load_handover_config()
    pos, pitch = planner.handover_pose([0.40, 0.0, 0.12], hcfg.pitch, 0.0, q_grasp, hcfg.reachable_region)
    segs, _ = planner.plan_pose(q_grasp, (pos, pitch, 0.0), 0.15)
    tr = Trajectory(segs)
    for _ in range(20):
        tr.advance(DT)
    q_held = tr.advance(DT)
    for _ in range(30):
        q = tr.advance(0.0)
        assert np.allclose(q, q_held)
    half = run(segs, scale=0.5)
    full = run(segs)
    assert len(half) > 1.8 * len(full)
    assert np.allclose(half[-1], full[-1])


def test_high_handover_point_from_the_table(setup):
    kin, planner, _, q_grasp = setup
    hcfg = load_handover_config()
    region = hcfg.reachable_region
    pos, pitch = planner.handover_pose([0.40, 0.30, 0.25], hcfg.pitch, 0.0, q_grasp, region)
    assert pos[2] == pytest.approx(region.z[1])
    segs, _ = planner.plan_pose(q_grasp, (pos, pitch, 0.0), 0.15)
    qs = run(segs)
    assert np.linalg.norm(kin.fk(qs[-1])[0] - pos) < 0.003
    v_end, a_end, v_peak = end_rates(qs)
    assert v_end < 0.02 * v_peak


def test_approach_ends_within_the_supervisor_tolerance_everywhere(setup, monkeypatch):
    """Issue 5: the approach ends within ssm.handover_position_tolerance of target.pos, also when the pitch is
    relaxed and when the lift only reaches safe_z (lift fallback)."""
    from interfaces.config import load_ssm_config
    kin, planner, home, q_grasp = setup
    hcfg = load_handover_config()
    region = hcfg.reachable_region
    tol = load_ssm_config().handover_position_tolerance
    lift = planner._lift
    lifts = []

    def spy(q, start, heights):
        out = lift(q, start, heights)
        if out is not start:
            lifts.append(out[0][2] < heights[0] - 1e-9)
        return out

    monkeypatch.setattr(planner, "_lift", spy)
    cases = {"relaxed": 0, "lift_fallback": 0, "plain": 0}
    worst = 0.0
    for x in np.linspace(region.x[0], region.x[1], 3):
        for y in np.linspace(region.y[0], region.y[1], 3):
            for z in np.linspace(region.z[0], region.z[1], 3):
                for start in (q_grasp, home):
                    lifts.clear()
                    try:
                        pos, pitch = planner.handover_pose([x, y, z], hcfg.pitch, 0.0, start, region)
                        segs, used = planner.plan_pose(start, (pos, pitch, 0.0), 0.15)
                    except Unreachable:
                        continue
                    err = float(np.linalg.norm(kin.fk(run(segs)[-1])[0] - np.asarray(pos)))
                    worst = max(worst, err)
                    assert err < tol, (x, y, z, err)
                    relaxed, fallback = abs(used - hcfg.pitch) > 1e-6, any(lifts)
                    cases["relaxed"] += relaxed
                    cases["lift_fallback"] += fallback
                    cases["plain"] += not (relaxed or fallback)
    assert cases["relaxed"] > 0 and cases["lift_fallback"] > 0 and cases["plain"] > 0, cases
    assert worst < 0.003
