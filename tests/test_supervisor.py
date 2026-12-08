from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import supervisor.node as sup
from interfaces.config import load_hand_tracking_config, load_ssm_config
from interfaces.messages import (HAND_JOINTS, ArmGoal, ArmState, HandoverGoal, HandSample, HandState, LatencyReport,
                                 ToolTarget, Topic)
from supervisor import ssm as ssm_math
from supervisor.modes import ModeMachine

DT = 1.0 / 30.0
COV = np.diag([0.01 ** 2] * 3 + [0.1 ** 2] * 3).tolist()
WORK = {"shoulder_pan": -50.0, "shoulder_lift": -20.0, "elbow_flex": 40.0, "wrist_flex": 60.0, "wrist_roll": 0.0,
        "gripper": 10.0}


class FakeSub:
    def __init__(self):
        self.queue = []

    def drain(self):
        msgs, self.queue = self.queue, []
        return msgs


HELD = {"hand_accel_max": 0.0}


class Rig:
    def __init__(self, **params):
        self.t = 1000.0
        self.node = sup.SafetySupervisor(bus_cfg=None, **params)
        self.node.sub = FakeSub()
        self.out = []
        self.node.publish = lambda topic, msg: self.out.append((topic, msg))
        with self.clock():
            self.node.setup()
        self.joints = dict(WORK)
        self.hand = None
        self.hand_vel = np.zeros(3)
        self.hand_valid = True
        self.hand_tracked = True
        self.tips = np.zeros(3)
        self.left = None
        self.left_valid = True
        self.left_tracked = True
        self.latency_p95 = 0.06
        self.budget_exceeded = False
        self.send_latency = True
        self.goal_id = None

    def clock(self):
        return mock.patch.object(sup.time, "time", lambda: self.t)

    def tick(self, *extra):
        self.t += DT
        q = [(Topic.ARM_STATE, ArmState(joints=dict(self.joints), goal_id=self.goal_id, stamp=self.t))]
        if self.hand is not None:
            q += self.hand_messages("right", self.hand, self.hand_vel, self.hand_valid, self.hand_tracked, self.tips)
        if self.left is not None:
            q += self.hand_messages("left", self.left, np.zeros(3), self.left_valid, self.left_tracked, np.zeros(3))
        if self.send_latency:
            q.append((Topic.LATENCY, LatencyReport(
                clock_offset=0.0, synced=True, total_p95=self.latency_p95, total_mean=self.latency_p95,
                tracking_latency=0.03, budget=0.1,
                budget_exceeded=self.budget_exceeded, stamp=self.t)))
        self.node.sub.queue = q + list(extra)
        self.out = []
        with self.clock():
            self.node.step()
        return self.safety

    def hand_messages(self, side, pos, vel, valid, tracked, tips):
        p = pos.tolist()
        joints = [p] * 26
        for name in ("thumb_tip", "index_tip"):
            joints[HAND_JOINTS.index(name)] = (pos + tips).tolist()
        return [(Topic.HAND, HandSample(side=side, tracked=tracked, joints=joints if tracked else [])),
                (Topic.HAND_STATE, HandState(
                    side=side, valid=valid, position=p if valid else None, velocity=vel.tolist() if valid else None,
                    covariance=COV, sample_age=0.03, reason="" if valid else "tracking lost", stamp=self.t,
                    recv_stamp=self.t - 0.03))]

    def run(self, seconds, *extra):
        states = [self.tick(*extra)]
        for _ in range(int(round(seconds / DT)) - 1):
            states.append(self.tick())
        return states

    @property
    def safety(self):
        return [m for t, m in self.out if t == Topic.SAFETY][-1]

    def sent(self, topic):
        return [m for t, m in self.out if t == topic]

    def tool(self):
        return self.node.tool_position(self.joints)


@pytest.fixture(scope="module")
def cfg():
    return SimpleNamespace(ssm=load_ssm_config(), tracking=load_hand_tracking_config())


def test_closest_point_on_segment():
    a, b = np.zeros(3), np.array([1.0, 0, 0])
    assert np.allclose(ssm_math.closest_point_on_segment(a, b, [0.3, 0.5, 0]), [0.3, 0, 0])
    assert np.allclose(ssm_math.closest_point_on_segment(a, b, [-2, 1, 0]), a)
    assert np.allclose(ssm_math.closest_point_on_segment(a, b, [5, 1, 0]), b)
    assert np.allclose(ssm_math.closest_point_on_segment(a, a, [5, 1, 0]), a)


def test_separation_speeds_along_the_line():
    sep = ssm_math.separation([0, 0, 0], [1.0, 0.5, 0], [0.5, 0, 0], [0.2, 0, 0], 0.13)
    assert sep.distance == pytest.approx(0.37)
    assert sep.hand_speed == pytest.approx(1.0)
    assert sep.arm_speed == pytest.approx(-0.2)
    assert sep.closing_speed == pytest.approx(0.8)


def test_protective_distance_terms(cfg):
    s = cfg.ssm
    t_r = ssm_math.reaction_time(0.06, 30.0, s.command_latency)
    assert t_r == pytest.approx(0.06 + 1 / 30 + s.command_latency)
    fixed = s.stopping_distance + s.intrusion_distance + 0.03 + s.robot_position_uncertainty
    assert ssm_math.protective_distance(1.0, 0.2, t_r, s, 0.03) == pytest.approx(1.2 * t_r + s.stopping_time + fixed)
    assert ssm_math.protective_distance(0.2, -0.2, t_r, s, 0.03) == pytest.approx(0.2 * s.stopping_time + fixed)
    assert ssm_math.protective_distance(-0.5, 0.0, t_r, s, 0.03) == pytest.approx(fixed)


def test_fallback_distance_follows_iso_13855_and_never_undercuts_fixed_s(cfg):
    s = cfg.ssm
    t_r = ssm_math.reaction_time(0.1, 30.0, s.command_latency)
    rest = (0.5 * t_r + s.stopping_distance + s.intrusion_distance + s.human_position_uncertainty
            + s.robot_position_uncertainty)
    far = max(s.human_speed_fallback_far * (t_r + s.stopping_time) + rest, s.far_distance)
    assert ssm_math.fallback_distance(0.2, 0.5, s, 0.1, 30.0) == pytest.approx(far)
    assert ssm_math.fallback_distance(far + 0.1, 0.5, s, 0.1, 30.0) == pytest.approx(far + 0.1)
    slow = load_ssm_config({"human_speed_fallback": 0.5})
    near = 0.5 * (t_r + s.stopping_time) + rest
    assert near < s.far_distance
    assert ssm_math.fallback_distance(0.2, 0.5, slow, 0.1, 30.0) == pytest.approx(near)


def test_speed_from_margin_hysteresis():
    assert ssm_math.speed_from_margin(-0.01, 0.1, 0.03, False) == (0.0, "stop")
    assert ssm_math.speed_from_margin(0.02, 0.1, 0.03, True) == (0.0, "stop")
    assert ssm_math.speed_from_margin(0.02, 0.1, 0.03, False) == pytest.approx((0.2, "slow"))
    assert ssm_math.speed_from_margin(0.2, 0.1, 0.03, True) == (1.0, "clear")


def test_arm_point_velocity_from_jacobian():
    rig = Rig()
    node = rig.node
    j0 = dict(WORK)
    rates = {"shoulder_pan": 30.0, "shoulder_lift": -20.0, "elbow_flex": 15.0, "wrist_flex": 10.0, "wrist_roll": 5.0}
    h = 1e-4
    j1 = {k: v + rates.get(k, 0.0) * h for k, v in j0.items()}
    node.dq = (node.kin.robot_to_q(j1) - node.kin.robot_to_q(j0)) / h
    for a, b, body in node.capsules(j0):
        p0 = (a + b) / 2
        local = node.kin.data.xmat[body].reshape(3, 3).T @ (p0 - node.kin.data.xpos[body])
        v = node.point_velocity(p0, body)
        d1 = node._fk(j1)
        p1 = d1.xpos[body] + d1.xmat[body].reshape(3, 3) @ local
        node._fk(j0)
        assert np.allclose(v, (p1 - p0) / h, atol=1e-3)


def test_starts_in_fallback_without_latency_report():
    rig = Rig()
    rig.send_latency = False
    rig.hand = rig.tool() + np.array([0.5, 0.0, 0.1])
    s = rig.tick()
    assert s.mode == "fallback" and s.fallback
    assert s.protective_distance == pytest.approx(rig.node.S_fallback, abs=1e-4)
    assert rig.node.S_fallback >= rig.node.S


def first_stop(rig, speed, start=0.5):
    away = rig.tool() - rig.node.kin.pan_axis
    away[2] = 0.0
    u = away / np.linalg.norm(away)
    rig.hand = rig.tool() + start * u
    rig.hand_vel = -speed * u
    rig.run(0.6)
    assert rig.safety.mode == "normal"
    while rig.safety.zone != "stop":
        rig.hand = rig.hand + rig.hand_vel * DT
        rig.tick()
        assert np.linalg.norm(rig.hand - rig.tool()) > rig.node.ssm_radii, "hand reached the arm before a stop"
    return rig.safety


def test_head_on_approach_stops_earlier_when_faster():
    fast = first_stop(Rig(ssm=HELD), 1.0)
    slow = first_stop(Rig(ssm=HELD), 0.1)
    assert not fast.fallback and fast.mode == "normal"
    assert fast.closing_speed == pytest.approx(1.0, abs=0.02)
    assert fast.min_distance <= fast.protective_distance
    assert fast.min_distance > 0.0
    assert fast.protective_distance > slow.protective_distance + 0.1
    assert fast.min_distance > slow.min_distance + 0.1


def catch_up(legacy, trail=0.38, omega=60.0, seconds=1.6, accel=False):
    rig = Rig(ssm={"enabled": not legacy, "hand_model": "palm_sphere", **({} if accel else HELD)})
    axis = rig.node.kin.pan_axis.copy()
    axis[2] = 0.0
    tip0 = rig.tool()
    tip1 = rig.node.tool_position(dict(rig.joints, shoulder_pan=rig.joints["shoulder_pan"] + 1.0))
    r0, r1 = tip0 - axis, tip1 - axis
    yaw_per_deg = np.arctan2(r0[0] * r1[1] - r0[1] * r1[0], r0 @ r1)
    ahead = (tip1 - tip0) / np.linalg.norm(tip1 - tip0)
    h0 = tip0 - trail * ahead
    rate = yaw_per_deg * omega
    scale, yaw, states = 1.0, 0.0, []
    for _ in range(int(seconds / DT)):
        yaw += rate * DT
        rig.joints["shoulder_pan"] += omega * scale * DT
        c, s = np.cos(yaw), np.sin(yaw)
        rig.hand = axis + np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ (h0 - axis)
        rig.hand_vel = np.cross([0.0, 0.0, rate], rig.hand - axis)
        states.append(rig.tick())
        scale = states[-1].speed_scale
    return states


def test_catch_up_parallel_motion_does_not_stop_with_ssm():
    # 0.44 m: inside the fixed S (0.42 m plus the link and finger radii), so the legacy rule stops; with the measured
    # latency (Dec 8) SSM keeps full speed from about 0.44 m on (0.38 m was enough with the placeholders)
    legacy = catch_up(legacy=True, trail=0.44)
    assert any(s.zone == "stop" for s in legacy)
    states = catch_up(legacy=False, trail=0.44)
    assert all(s.mode == "normal" and not s.fallback for s in states)
    assert not any(s.stop for s in states)
    assert all(s.speed_scale > 0.8 for s in states)
    assert abs(states[-1].closing_speed) < 0.05
    c = sup.load_config()
    assert states[-1].raw_distance < sup.safe_distance(c) + c["slow_buffer"]


def test_tracking_loss_falls_back_and_recovers():
    rig = Rig(ssm=HELD)
    rig.hand = rig.tool() + np.array([0.30, 0.0, 0.10])
    rig.run(0.6)
    assert rig.safety.mode == "normal" and not rig.safety.stop
    rig.hand_valid, rig.hand_tracked = False, False
    s = rig.tick()
    assert s.mode == "fallback" and s.fallback
    assert s.protective_distance == pytest.approx(rig.node.S_fallback, abs=1e-4)
    assert s.stop
    assert "tracking lost" in s.reason
    rig.hand_valid, rig.hand_tracked = True, True
    recovery = rig.node.ssm.fallback_recovery_time
    states = rig.run(recovery - 2 * DT)
    assert all(s.mode == "fallback" for s in states)
    rig.run(4 * DT)
    assert rig.safety.mode == "normal" and not rig.safety.fallback


def test_tracking_loss_far_away_keeps_moving_in_fallback():
    rig = Rig(ssm={"lost_hand_model": "fallback"})
    rig.hand = rig.tool() + np.array([rig.node.S_fallback + 0.3, 0.0, 0.2])
    rig.run(0.3)
    rig.hand_valid, rig.hand_tracked = False, False
    s = rig.tick()
    assert s.fallback and not s.stop


def lost_margin(rig, side, now=None):
    node = rig.node
    reason, last, captured = node.lost[side]
    t_r = node.reaction_time()
    return node.lost_hand_margin(last, captured, rig.t if now is None else now, node.capsules(rig.joints), t_r)


def test_left_hand_lost_far_away_does_not_stop_immediately_and_grace_runs_out():
    rig = Rig()
    rig.hand = rig.tool() + np.array([1.0, -0.3, 0.2])
    rig.left = rig.tool() + np.array([1.2, 0.5, 0.2])
    rig.run(0.5)
    assert rig.safety.mode == "normal"
    rig.left_valid, rig.left_tracked = False, False
    s = rig.tick()
    assert s.mode == "normal" and not s.fallback and not s.stop
    assert "left hand lost" in s.reason and "reachable set" in s.reason
    margin = lost_margin(rig, "left")[0]
    k = rig.node.ssm.human_speed_fallback
    grace = margin / k
    assert 0.1 < grace < 1.0
    ticks = int(grace / DT)
    states = [rig.tick() for _ in range(ticks - 1)]
    assert all(st.mode == "normal" and not st.stop for st in states)
    assert any(st.zone == "slow" for st in states)
    states = [rig.tick() for _ in range(3)]
    assert states[-1].mode == "fallback" and states[-1].fallback
    assert "left: tracking lost" in rig.node.fallback_cause
    rig.left_valid, rig.left_tracked = True, True
    rig.run(rig.node.ssm.fallback_recovery_time + 3 * DT)
    assert rig.safety.mode == "normal"


def test_left_hand_lost_close_to_the_arm_falls_back_at_once():
    rig = Rig()
    rig.hand = rig.tool() + np.array([1.0, -0.3, 0.2])
    rig.left = rig.tool() + np.array([0.35, 0.0, 0.05])
    rig.run(0.5)
    rig.left_valid, rig.left_tracked = False, False
    s = rig.tick()
    assert s.mode == "fallback" and s.stop
    assert "left: tracking lost" in s.reason and "inside S_p" in s.reason


def test_lost_hand_grace_is_shorter_when_the_arm_moves_fast():
    rig = Rig()
    rig.left = rig.tool() + np.array([1.2, 0.5, 0.2])
    rig.run(0.3)
    rig.left_valid, rig.left_tracked = False, False
    rig.tick()
    still = lost_margin(rig, "left")[0]
    rig.joints["shoulder_lift"] += 0.5
    rig.tick()
    moving = lost_margin(rig, "left", rig.t - DT)[0]
    assert moving < still


def test_lost_hand_model_fallback_restores_the_old_behavior():
    rig = Rig(ssm={"lost_hand_model": "fallback"})
    rig.hand = rig.tool() + np.array([1.0, -0.3, 0.2])
    rig.left = rig.tool() + np.array([1.2, 0.5, 0.2])
    rig.run(0.5)
    rig.left_valid, rig.left_tracked = False, False
    assert rig.tick().mode == "fallback"


def test_hand_never_valid_since_startup_stays_conservative():
    rig = Rig()
    rig.hand = rig.tool() + np.array([1.0, -0.3, 0.2])
    rig.left = rig.tool() + np.array([1.2, 0.5, 0.2])
    rig.left_valid = False
    rig.run(1.0)
    assert rig.safety.mode == "fallback"
    assert "left: tracking lost" in rig.safety.reason


def test_active_hand_ignores_the_other_hands_tracking_loss():
    rig = Rig(ssm={"active_hand": "right"})
    rig.hand = rig.tool() + np.array([1.0, -0.3, 0.2])
    rig.left = rig.tool() + np.array([0.35, 0.0, 0.05])
    rig.run(0.5)
    rig.left_valid, rig.left_tracked = False, False
    states = rig.run(2.0)
    assert all(st.mode == "normal" and not st.fallback for st in states)
    rig.left_valid, rig.left_tracked = True, True
    rig.left = rig.tool() + np.array([0.10, 0.0, 0.0])
    assert rig.tick().stop
    rig.left = rig.tool() + np.array([1.2, 0.5, 0.2])
    rig.run(0.3)
    rig.hand = rig.tool() + np.array([0.35, 0.0, 0.05])
    rig.run(0.3)
    rig.hand_valid, rig.hand_tracked = False, False
    assert rig.tick().mode == "fallback"


def test_invalid_config_values_are_rejected():
    with pytest.raises(ValueError):
        load_ssm_config({"lost_hand_model": "ignore"})
    with pytest.raises(ValueError):
        load_ssm_config({"active_hand": "none"})


def test_latency_spike_falls_back_and_recovers():
    rig = Rig(ssm=HELD)
    offset = np.array([0.30, 0.0, 0.10])
    rig.hand = rig.tool() + offset
    rig.hand_vel = -0.3 * offset / np.linalg.norm(offset)
    rig.run(0.6)
    assert rig.safety.mode == "normal"
    normal_sp = rig.safety.protective_distance
    rig.latency_p95, rig.budget_exceeded = 0.25, True
    s = rig.tick()
    assert s.mode == "fallback" and s.fallback and s.stop
    assert "latency" in s.reason
    rig.latency_p95, rig.budget_exceeded = 0.08, False
    rig.run(rig.node.ssm.fallback_recovery_time + 3 * DT)
    assert rig.safety.mode == "normal"
    assert rig.safety.protective_distance == pytest.approx(normal_sp, abs=2e-3)


def test_stale_latency_report_falls_back():
    rig = Rig()
    rig.hand = rig.tool() + np.array([0.9, 0.0, 0.2])
    rig.run(0.3)
    rig.send_latency = False
    states = rig.run(0.4)
    assert states[0].mode == "normal"
    assert states[-1].mode == "fallback"


def test_covariance_too_large_falls_back():
    global COV
    rig = Rig()
    rig.hand = rig.tool() + np.array([rig.node.S_fallback + 0.3, 0.0, 0.2])
    rig.run(0.3)
    old, COV = COV, np.diag([0.2 ** 2] * 3 + [0.1] * 3).tolist()
    try:
        s = rig.tick()
        assert s.mode == "normal" and "reachable set" in s.reason
        rig.hand = rig.tool() + np.array([0.3, 0.0, 0.1])
        rig.run(0.3)
        assert rig.tick().mode == "fallback"
    finally:
        COV = old
    rig = Rig(ssm={"lost_hand_model": "fallback"})
    rig.hand = rig.tool() + np.array([0.9, 0.0, 0.2])
    rig.run(0.3)
    COV = np.diag([0.2 ** 2] * 3 + [0.1] * 3).tolist()
    try:
        assert "covariance" in rig.tick().reason
    finally:
        COV = old


def test_full_handover_sequence():
    rig = Rig()
    target_joints = dict(WORK, shoulder_pan=0.0)
    target = rig.node.tool_position(target_joints)
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.run(0.6)
    goal = HandoverGoal("h1", ToolTarget(target.tolist(), pitch=0.0), side="right")
    assert rig.tick((Topic.HANDOVER_GOAL, goal)).mode == "handover_approach"

    start = rig.joints["shoulder_pan"]
    for k in range(30):
        rig.joints["shoulder_pan"] = start + (0.0 - start) * (k + 1) / 30
        s = rig.tick()
        assert s.mode == "handover_approach"
    rig.run(rig.node.ssm.standstill_time - DT)
    assert rig.safety.mode == "handover_approach"
    rig.run(3 * DT)
    assert rig.safety.mode == "monitored_stop"

    pose = ArmGoal("g-pose", "pose", ToolTarget([0.2, 0.0, 0.1]))
    rig.tick((Topic.ARM_GOAL, pose))
    assert rig.sent(Topic.ARM_COMMAND) == []
    assert [g.status for g in rig.sent(Topic.ARM_STATUS)] == ["rejected"]

    rig.hand = target + np.array([0.02, 0.0, 0.01])
    rig.hand_vel = np.zeros(3)
    s = rig.tick()
    assert s.mode == "monitored_stop" and not s.stop and s.speed_scale == 1.0
    rig.run(0.3)
    rig.hand_valid = False
    rig.tick()
    rig.hand_valid = True
    rig.run(rig.node.handover.release_dwell - 2 * DT)
    assert rig.safety.mode == "monitored_stop"
    rig.run(4 * DT)
    assert rig.safety.mode == "release"
    assert not rig.safety.stop

    rig.joints["wrist_flex"] += 3.0
    s = rig.tick()
    assert not s.stop and "pulled" in s.reason
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.tick()
    rig.joints["wrist_flex"] += 3.0
    assert rig.tick().stop
    assert not rig.tick().stop
    rig.hand = target + np.array([0.02, 0.0, 0.01])

    opening = ArmGoal("g-open", "gripper", gripper=100.0)
    rig.tick((Topic.ARM_GOAL, opening))
    assert rig.sent(Topic.ARM_COMMAND) == [opening]
    rig.joints["gripper"] = 80.0
    s = rig.tick()
    assert s.mode == "retreat"
    assert s.stop and not s.fallback

    rig.hand = target + np.array([0.6, 0.0, 0.15])
    retreat = ArmGoal("g-retreat", "pose", ToolTarget([0.2, 0.0, 0.15]))
    rig.tick((Topic.ARM_GOAL, retreat))
    assert rig.sent(Topic.ARM_COMMAND) == [retreat]
    s = rig.tick((Topic.HANDOVER_GOAL, HandoverGoal("h1", goal.target, active=False)))
    assert s.mode == "normal"


def test_monitored_stop_holds_without_valid_hand_and_cancel_returns_to_normal():
    rig = Rig()
    target = rig.tool()
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.run(0.6)
    goal = HandoverGoal("h2", ToolTarget(target.tolist()))
    rig.tick((Topic.HANDOVER_GOAL, goal))
    rig.run(rig.node.ssm.standstill_time + 3 * DT)
    assert rig.safety.mode == "monitored_stop"
    rig.hand = target.copy()
    rig.hand_valid = False
    states = rig.run(1.0)
    assert all(s.mode == "monitored_stop" for s in states)
    s = rig.tick((Topic.HANDOVER_GOAL, HandoverGoal("h2", goal.target, active=False)))
    assert s.mode == "fallback" and s.stop
    assert rig.node.modes.base.value == "normal"
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.hand_valid = True
    rig.run(rig.node.ssm.fallback_recovery_time + 3 * DT)
    assert rig.safety.mode == "normal"


def test_unlocked_handover_goal_is_ignored(cfg):
    m = ModeMachine(cfg.ssm, sup.load_handover_config())
    note = m.on_goal(HandoverGoal("x", ToolTarget([0.2, 0, 0.1]), locked=False))
    assert "not locked" in note and m.mode.value == "normal"


def test_disabled_supervisor_only_monitors():
    rig = Rig(enabled=False)
    rig.hand = rig.tool() + np.array([0.05, 0.0, 0.0])
    s = rig.run(0.3)[-1]
    assert s.zone == "stop" and not s.stop and s.speed_scale == 1.0


def test_hand_stamp_filled_in_fallback_and_while_tracking_is_lost():
    rig = Rig()
    rig.budget_exceeded = True
    rig.hand = rig.tool() + np.array([0.5, 0.0, 0.1])
    s = rig.tick()
    assert s.fallback and s.hand_stamp == pytest.approx(rig.t - 0.03)
    rig.hand_valid, rig.hand_tracked = False, False
    raw = (Topic.HAND, HandSample(side="right", tracked=False, recv_stamp=rig.t + DT - 0.01))
    s = rig.tick(raw)
    assert s.fallback and s.hand_stamp == pytest.approx(rig.t - 0.01)
    rig2 = Rig()
    rig2.send_latency = False
    s = rig2.tick((Topic.HAND, HandSample(side="left", tracked=False, recv_stamp=rig2.t + DT - 0.02)))
    assert s.fallback and s.hand_stamp == pytest.approx(rig2.t - 0.02)


def test_human_uncertainty_is_taken_along_the_separation_line():
    def protective(cov):
        rig = Rig()
        rig.hand = rig.tool() + np.array([0.45, 0.0, 0.0])
        rig.run(0.3)
        state = HandState(side="right", valid=True, position=rig.hand.tolist(), velocity=[0.0, 0.0, 0.0],
                          covariance=cov, stamp=rig.t + DT, recv_stamp=rig.t)
        return rig.tick((Topic.HAND_STATE, state)).protective_distance, rig

    along, rig = protective(np.diag([0.03 ** 2, 0.002 ** 2, 0.002 ** 2, 0.01, 0.01, 0.01]).tolist())
    across, _ = protective(np.diag([0.002 ** 2, 0.03 ** 2, 0.03 ** 2, 0.01, 0.01, 0.01]).tolist())
    k = rig.node.ssm.sigma_factor
    assert along - across == pytest.approx(k * (0.03 - 0.002), abs=0.01)


def to_retreat(rig):
    target = rig.tool()
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.run(0.6)
    goal = HandoverGoal("h9", ToolTarget(target.tolist()), side="right")
    rig.tick((Topic.HANDOVER_GOAL, goal))
    rig.run(rig.node.ssm.standstill_time + 3 * DT)
    assert rig.safety.mode == "monitored_stop"
    rig.hand = target + np.array([0.02, 0.0, 0.0])
    rig.run(rig.node.handover.release_dwell + 3 * DT)
    assert rig.safety.mode == "release"
    rig.joints["gripper"] = 80.0
    assert rig.tick().mode == "retreat"
    return goal


def test_retreat_goal_kind_is_forwarded_in_retreat_and_normal_and_held_in_stop():
    rig = Rig()
    goal = to_retreat(rig)
    retreat = ArmGoal("r1", "retreat", max_speed=0.15)
    rig.tick((Topic.ARM_GOAL, retreat))
    assert rig.sent(Topic.ARM_COMMAND) == [retreat]
    rig.tick((Topic.HANDOVER_GOAL, HandoverGoal("h9", goal.target, active=False)))
    assert rig.safety.mode == "normal"
    again = ArmGoal("r2", "retreat", max_speed=0.15)
    rig.tick((Topic.ARM_GOAL, again))
    assert rig.sent(Topic.ARM_COMMAND) == [again]

    rig2 = Rig()
    target = rig2.tool()
    rig2.hand = target + np.array([0.6, 0.0, 0.15])
    rig2.run(0.3)
    rig2.tick((Topic.HANDOVER_GOAL, HandoverGoal("h8", ToolTarget(target.tolist()))))
    rig2.run(rig2.node.ssm.standstill_time + 3 * DT)
    held = ArmGoal("r3", "retreat")
    rig2.tick((Topic.ARM_GOAL, held))
    assert rig2.sent(Topic.ARM_COMMAND) == []
    assert rig2.sent(Topic.ARM_STATUS)[0].reason == "monitored_stop"


def test_retreat_holds_next_to_the_hand_and_survives_a_short_dropout():
    rig = Rig()
    to_retreat(rig)
    states = rig.run(1.0)
    assert all(s.mode == "retreat" and s.stop for s in states)
    rig.hand_valid, rig.hand_tracked = False, False
    states = rig.run(0.2)
    assert all(s.mode == "fallback" and s.stop for s in states)
    assert rig.node.modes.base.value == "retreat"
    rig.hand_valid, rig.hand_tracked = True, True
    rig.hand = rig.tool() + np.array([0.6, 0.0, 0.2])
    rig.run(rig.node.ssm.fallback_recovery_time + 3 * DT)
    s = rig.safety
    assert s.mode == "retreat" and not s.stop


def to_monitored_stop(rig, side="right"):
    target = rig.tool()
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.run(0.6)
    goal = HandoverGoal("h5", ToolTarget(target.tolist()), side=side)
    rig.tick((Topic.HANDOVER_GOAL, goal))
    rig.run(rig.node.ssm.standstill_time + 3 * DT)
    assert rig.safety.mode == "monitored_stop"
    return target


def test_fingertips_not_the_palm_trigger_the_release():
    rig = Rig()
    target = to_monitored_stop(rig)
    dwell = rig.node.handover.release_dwell
    rig.hand = target + np.array([0.13, 0.0, 0.0])
    rig.tips = np.array([-0.12, 0.0, 0.0])
    states = rig.run(dwell - 2 * DT)
    assert all(st.mode == "monitored_stop" and not st.stop for st in states)
    progress = [st.release_progress for st in states]
    assert progress == sorted(progress) and 0.5 < progress[-1] < 1.0
    assert states[-1].min_distance is not None and np.isfinite(states[-1].min_distance)
    rig.run(4 * DT)
    assert rig.safety.mode == "release"
    assert rig.node.modes.release_cause == "fingertips"

    rig = Rig()
    target = to_monitored_stop(rig)
    rig.hand = target + np.array([0.01, 0.0, 0.0])
    rig.tips = np.array([0.12, 0.0, 0.05])
    states = rig.run(1.0)
    assert all(st.mode == "monitored_stop" and st.release_progress == 0.0 for st in states)


def test_fingertip_dwell_restarts_when_the_fingers_leave():
    rig = Rig()
    target = to_monitored_stop(rig)
    rig.hand = target + np.array([0.13, 0.0, 0.0])
    rig.tips = np.array([-0.12, 0.0, 0.0])
    rig.run(rig.node.handover.release_dwell - 3 * DT)
    rig.tips = np.zeros(3)
    rig.tick()
    rig.tips = np.array([-0.12, 0.0, 0.0])
    states = rig.run(rig.node.handover.release_dwell - 3 * DT)
    assert all(st.mode == "monitored_stop" for st in states)


def test_tug_with_the_hand_at_the_cube_releases_instead_of_stopping():
    rig = Rig()
    target = to_monitored_stop(rig)
    rig.hand = target + np.array([0.10, 0.0, 0.0])
    rig.tips = np.array([0.10, 0.0, 0.0])
    rig.run(0.3)
    assert rig.safety.mode == "monitored_stop"
    rig.joints["wrist_flex"] += 0.7
    s = rig.tick()
    assert s.mode == "release" and not s.stop
    assert rig.node.modes.release_cause == "tug"


def test_motion_without_a_hand_near_stays_a_stop():
    rig = Rig()
    target = to_monitored_stop(rig)
    rig.hand = target + np.array([0.30, 0.0, 0.0])
    rig.run(0.2)
    rig.joints["wrist_flex"] += 0.7
    s = rig.tick()
    assert s.mode == "monitored_stop" and s.stop
    assert "no hand at the target" not in s.reason and "arm moving" in s.reason


def test_gripper_pulled_closed_with_the_hand_near_is_a_tug():
    rig = Rig()
    target = to_monitored_stop(rig)
    rig.hand = target + np.array([0.08, 0.0, 0.0])
    rig.tips = np.array([0.1, 0.0, 0.0])
    rig.run(0.2)
    rig.joints["gripper"] = 3.0
    s = rig.tick()
    assert s.mode == "release" and not s.stop
    rig.joints["gripper"] = 90.0
    assert rig.tick().mode == "retreat"


def test_gripper_opened_in_monitored_stop_moves_on_to_retreat():
    rig = Rig()
    to_monitored_stop(rig)
    rig.joints["gripper"] = 70.0
    rig.tick()
    rig.joints["gripper"] = 90.0
    assert rig.tick().mode in ("release", "retreat")
    assert rig.tick().mode == "retreat"


def test_lost_hand_in_monitored_stop_holds_and_does_not_release():
    rig = Rig()
    target = to_monitored_stop(rig)
    rig.hand = target + np.array([0.05, 0.0, 0.0])
    rig.tips = np.array([-0.04, 0.0, 0.0])
    rig.hand_valid, rig.hand_tracked = False, False
    rig.joints["wrist_flex"] += 0.7
    s = rig.tick()
    assert s.mode == "monitored_stop" and s.stop


def test_no_monitored_stop_while_a_goal_runs():
    rig = Rig()
    target = rig.tool()
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.run(0.6)
    goal = HandoverGoal("h7", ToolTarget(target.tolist()), side="right")
    rig.tick((Topic.HANDOVER_GOAL, goal))
    rig.goal_id = "approach"
    states = rig.run(rig.node.ssm.standstill_time + 0.5)
    assert all(s.mode == "handover_approach" for s in states)
    rig.goal_id = None
    rig.run(rig.node.ssm.standstill_time + 3 * DT)
    assert rig.safety.mode == "monitored_stop" and not rig.safety.stop


def test_gripper_opens_only_in_release_with_the_hand_still_there():
    rig = Rig()
    target = rig.tool()
    rig.hand = target + np.array([0.6, 0.0, 0.15])
    rig.run(0.6)
    rig.tick((Topic.HANDOVER_GOAL, HandoverGoal("h6", ToolTarget(target.tolist()), side="right")))
    rig.run(rig.node.ssm.standstill_time + 3 * DT)
    assert rig.safety.mode == "monitored_stop"
    early = ArmGoal("o1", "gripper", gripper=100.0)
    rig.tick((Topic.ARM_GOAL, early))
    assert rig.sent(Topic.ARM_COMMAND) == []
    assert rig.sent(Topic.ARM_STATUS)[0].reason == "hand not at the handover point"
    rig.hand = target + np.array([0.02, 0.0, 0.0])
    rig.run(rig.node.handover.release_dwell + 3 * DT)
    assert rig.safety.mode == "release"
    rig.hand = target + np.array([0.3, 0.0, 0.0])
    late = ArmGoal("o2", "gripper", gripper=100.0)
    rig.tick((Topic.ARM_GOAL, late))
    assert rig.sent(Topic.ARM_COMMAND) == []
    assert rig.safety.mode == "release"
    rig.hand = target + np.array([0.02, 0.0, 0.0])
    again = ArmGoal("o3", "gripper", gripper=100.0)
    rig.tick((Topic.ARM_GOAL, again))
    assert rig.sent(Topic.ARM_COMMAND) == [again]


def test_accel_bound_reach_and_protective_distance():
    from dataclasses import replace
    assert ssm_math.reach(0.0, 0.2, 5.0, 0.5) == pytest.approx(0.025 + 0.05)
    assert ssm_math.reach(0.4, 0.2, 5.0, 0.5) == pytest.approx(0.4 * 0.02 + 0.5 * 0.18 + 0.001, abs=1e-9)
    assert ssm_math.reach(-0.3, 0.1, 2.0, 0.5) == 0.0
    cfg = replace(load_ssm_config(), hand_accel_max=5.0, hand_speed_max=0.5, hand_speed_error=0.1, arm_accel=3.0)
    held = ssm_math.protective_distance(0.0, 0.0, 0.158, cfg, 0.03)
    bounded = ssm_math.protective_distance_accel(0.0, 0.0, 0.158, 0.0, cfg, 0.03, 0.5, 1 / 30)
    assert bounded > held
    away = ssm_math.protective_distance_accel(-0.3, 0.0, 0.158, 0.0, cfg, 0.03, 0.5, 1 / 30)
    assert away < bounded
    capped = replace(cfg, hand_accel_max=50.0)
    assert ssm_math.protective_distance_accel(0.0, 0.0, 0.158, 0.0, capped, 0.03, 0.5, 1 / 30) <= (
        0.5 * (0.158 + cfg.stopping_time) + ssm_math.reach(0.0, 0.158 + 1 / 30, 3.0, 0.5) + cfg.stopping_distance
        + cfg.intrusion_distance + 0.03 + cfg.robot_position_uncertainty + 1e-9)


def test_head_on_with_bounded_hand_acceleration_stops_at_least_as_early():
    held = first_stop(Rig(ssm=HELD), 0.3)
    bounded = first_stop(Rig(), 0.3)
    assert bounded.protective_distance > held.protective_distance
    assert bounded.min_distance >= held.min_distance


def test_catch_up_with_bounded_hand_acceleration_stops():
    """The hand trailing the arm at the arm's speed may speed up toward it: with the acceleration bound the arm
    can't count on the hand keeping its speed, so it stops (the price of the bound)."""
    states = catch_up(legacy=False, accel=True)
    assert any(s.stop for s in states)


def test_hand_geometry_spheres_and_forearm(cfg):
    joints = np.zeros((26, 3))
    joints[HAND_JOINTS.index("middle_metacarpal")] = [0.05, 0.0, 0.0]
    centers, radii = ssm_math.hand_geometry(joints, cfg.ssm)
    forearm = centers[26:]
    assert len(centers) == len(radii) > 26
    assert radii[HAND_JOINTS.index("palm")] == cfg.ssm.palm_radius
    assert np.allclose(forearm[:, 1:], 0.0) and forearm[:, 0].min() == pytest.approx(-cfg.ssm.forearm_length)
    assert np.diff(np.sort(forearm[:, 0])).max() <= cfg.ssm.forearm_radius + 1e-9
    flat, flat_r = ssm_math.hand_geometry(np.zeros((26, 3)), cfg.ssm)
    assert len(flat) == 26 and len(flat_r) == 26


def test_clearance_is_sphere_surface_to_capsule_surface():
    d = ssm_math.clearance(np.array([[0.0, 0.3, 0.0], [0.0, 0.1, 0.0]]), np.array([0.05, 0.02]),
                           [(np.array([-1.0, 0, 0]), np.array([1.0, 0, 0]))], 0.03)
    assert d == pytest.approx(0.1 - 0.02 - 0.03)


def test_joint_hand_model_stops_closer_than_the_palm_sphere():
    gaps = {}
    for model in ("joints", "palm_sphere"):
        rig = Rig(ssm={**HELD, "hand_model": model})
        first_stop(rig, 0.3)
        gaps[model] = float(np.linalg.norm(rig.hand - rig.tool()))
    s = load_ssm_config()
    gain = (s.hand_radius - s.palm_radius) + (s.intrusion_distance - s.joint_intrusion_distance)
    assert gaps["joints"] == pytest.approx(gaps["palm_sphere"] - gain, abs=0.02)


def test_joint_hand_model_falls_back_to_the_palm_sphere_without_raw_joints():
    rig = Rig(ssm={"hand_model": "joints"})
    rig.hand = rig.tool() + np.array([0.0, 0.0, 0.3])
    rig.run(0.3)
    state, _ = rig.node.hand_states["right"]
    centers, radii, c = rig.node.hand_spheres("right", state, rig.t)
    assert len(centers) == 26 and c == rig.node.ssm.joint_intrusion_distance
    rig.node.hands.clear()
    centers, radii, c = rig.node.hand_spheres("right", state, rig.t)
    assert len(centers) == 1 and radii[0] == rig.node.ssm.hand_radius and c == rig.node.ssm.intrusion_distance


def test_reaction_time_has_no_comm_or_processing(cfg):
    rig = Rig()
    rig.hand = rig.tool() + np.array([0.6, 0.0, 0.2])
    rig.run(0.3)
    assert rig.node.reaction_time() == pytest.approx(0.03 + 1 / rig.node.rate_hz + cfg.ssm.command_latency)
    rig.latency_p95 = 0.11
    rig.run(0.1)
    assert rig.node.reaction_time() == pytest.approx(0.03 + 1 / rig.node.rate_hz + cfg.ssm.command_latency)


def test_late_sample_raises_s_p_only_for_its_own_age():
    rig = Rig()
    offset = np.array([0.30, 0.0, 0.10])
    rig.hand = rig.tool() + offset
    rig.hand_vel = -0.2 * offset / np.linalg.norm(offset)
    rig.run(0.5)
    state, _ = rig.node.hand_states["right"]
    fresh = rig.node.ssm_check(rig.t)[2]
    late = HandState(**{**state.__dict__, "sample_age": 0.12})
    rig.node.hand_states["right"] = (late, rig.t)
    assert rig.node.sample_age(late, rig.t) == pytest.approx(0.12 + rig.t - state.stamp)
    assert rig.node.ssm_check(rig.t)[2] > fresh


def test_hand_faster_than_the_speed_cap_keeps_its_measured_speed(cfg):
    s = cfg.ssm
    fast = ssm_math.protective_distance_accel(1.5, 0.0, 0.1, 0.0, s, 0.0, 0.5)
    at_cap = ssm_math.protective_distance_accel(s.hand_speed_max, 0.0, 0.1, 0.0, s, 0.0, 0.5)
    tau = 0.1 + s.stopping_time
    assert fast - at_cap >= (1.5 - s.hand_speed_max) * tau - 1e-9
