import time

import numpy as np
import pytest

import task.node as node_mod
from interfaces.config import load_stacking_config
from interfaces.messages import (ArmState, GoalStatus, HandoverGoal, HandState, ObjectArray, SafetyState, TaskState,
                                 Topic, ToolTarget)
from interfaces.objects import ObjectState
from interfaces.transforms import Pose
from sim.hand import Grasper
from task.metrics import RunMetrics
from task.objects import Bin, Cube
from task.stacking import ExitWatch, Pyramid, best_order, pyramid_slots, ready_point, retreat_end

CUBES = {10: [0.24, 0.06], 11: [0.22, -0.10], 12: [0.26, 0.14], 13: [0.20, 0.12], 14: [0.28, -0.04],
         15: [0.21, -0.02]}
ZONE = [0.455, 0.35, 0.015]
HAND = [0.60, 0.15, 0.13]


def test_pyramid_slots_3_2_1():
    s = pyramid_slots([3, 2, 1], 0.03, 0.004, (0.45, 0.35), 0.0)
    assert [x.layer for x in s] == [0, 0, 0, 1, 1, 2]
    assert np.allclose([x.pos for x in s[:3]], [[0.45, 0.316, 0.015], [0.45, 0.35, 0.015], [0.45, 0.384, 0.015]])
    assert s[3].supports == (0, 1) and s[4].supports == (1, 2) and s[5].supports == (3, 4)
    for top in s[3:]:
        a, b = (s[i].pos for i in top.supports)
        assert np.allclose(top.pos[:2], (a[:2] + b[:2]) / 2) and top.pos[2] == pytest.approx(a[2] + 0.03)


def test_pyramid_slots_2_1_and_yaw():
    s = pyramid_slots([2, 1], 0.03, 0.004, (0.0, 0.0), 90.0)
    assert np.allclose(s[0].pos, [0.017, 0.0, 0.015]) and np.allclose(s[1].pos, [-0.017, 0.0, 0.015])
    assert np.allclose(s[2].pos, [0.0, 0.0, 0.045]) and s[2].supports == (0, 1)
    with pytest.raises(ValueError):
        pyramid_slots([3, 1], 0.03, 0.004, (0, 0), 0)


def test_next_slot_only_when_its_supports_are_filled():
    p = Pyramid(pyramid_slots([3, 2, 1], 0.03, 0.004, (0, 0), 0))
    p.filled = [True, True, False, False, False, False]
    assert p.next_index() == 2
    p.filled = [True, False, True, False, False, False]
    assert p.next_index() == 1
    p.filled = [True, True, False, True, False, False]
    assert p.next_index() == 2
    p.reset()
    assert [p.fill() for _ in range(7)] == [0, 1, 2, 3, 4, 5, None] and p.complete
    st = p.state(0.03, 0.0, True)
    assert st["filled"] == 6 and st["next_slot"] is None and st["layers"] == [3, 2, 1] and len(st["slots"]) == 6


def test_best_order_is_the_exact_minimum():
    import itertools

    def travel(a, b):
        return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))
    cubes = {1: [0.0, 1.0], 2: [3.0, 0.0], 3: [1.0, 1.0], 4: [0.5, -2.0]}
    start, handover, after = [2.5, 0.0], [0.0, 0.0], [0.2, 0.0]
    order, total = best_order(start, cubes, handover, after, travel, 1.0)
    assert order[0] == 2

    def cost(o):
        return travel(start, cubes[o[0]]) + sum(travel(after, cubes[t]) for t in o[1:]) + \
            sum(1.0 + travel(cubes[t], handover) for t in o)
    assert total == pytest.approx(min(cost(o) for o in itertools.permutations(cubes)))
    del cubes[2]
    assert best_order(start, cubes, handover, after, travel, 1.0)[0][0] == 3
    assert best_order(start, {}, handover, after, travel, 1.0) == ((), 0.0)


def test_ready_point_retreat_end_and_exit_watch():
    r = ready_point([0.3, 0.0, 0.12], (0.0, 0.0), 0.2)
    assert np.allclose(r, [0.5, 0.0, 0.12])
    assert np.allclose(retreat_end([0.3, 0.0, 0.12], (0.0, 0.0), 0.06, 0.05), [0.25, 0.0, 0.18])
    w = ExitWatch(1.0)
    assert not w.update(0.0, True) and not w.update(0.9, True) and w.update(1.0, True) and w.since == 0.0
    assert not w.update(1.1, False) and w.since is None


def test_stack_metrics_per_handover():
    m = RunMetrics(run_dir="/nonexistent/never")
    m._write = lambda *a: None
    m.start(100.0, "stacking")
    m.stack_located(102.0, 10)
    m.safety(103.0, SafetyState(0.5, mode="handover_approach"), True)
    m.safety(104.0, SafetyState(1.0, mode="handover_approach"), True)
    m.stack_hand(104.5, 10, False, True)
    m.stack_hand(104.7, 10, False, False)
    m.stack_hand(105.0, 10, False, True)
    m.stack_hand(105.5, 10, True, True)
    m.handover_stopped(106.0, 10)
    m.released(108.0, 10)
    m.stack_placed(109.0, 10, 0)
    m.stack_located(110.0, 11)
    m.handover_stopped(111.0, 11)
    m.stack_hand(111.5, 11, True, False)
    m.released(112.0, 11)
    m.stack_placed(113.0, 11, 1)
    m.stack_done(113.0)
    rows = m.stack_rows()
    a, b = rows
    assert a["human_wait_s"] == 6.0 and a["robot_wait_s"] == 2.0 and a["handover_cycle_s"] == 6.0
    assert a["reach_lead_s"] == 0.5 and a["move_lead_s"] == 1.0
    assert a["approach_slowdowns"] == 1 and a["approach_slowdown_s"] == 1.0 and a["slot"] == 0
    assert b["human_wait_s"] == 2.0 and b["reach_lead_s"] == -0.5 and b["move_lead_s"] == -0.5
    row = m.finish(113.5)
    assert row["makespan_s"] == 13.0 and row["placed"] == 2 and row["human_wait_s"] == 8.0
    assert row["robot_wait_mean_s"] == 1.5 and row["approach_slowdowns"] == 1


def test_human_wait_is_zero_when_the_next_cube_is_ready_before_the_last_is_placed():
    m = RunMetrics(run_dir="/nonexistent/never")
    m.start(0.0, "stacking")
    m.stack_located(1.0, 10)
    m.handover_stopped(2.0, 10)
    m.released(3.0, 10)
    m.stack_located(4.0, 11)
    m.handover_stopped(5.0, 11)
    m.stack_placed(6.0, 10, 0)
    assert [r["human_wait_s"] for r in m.stack_rows()] == [2.0, 0.0]


class Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, topic, msg):
        self.msgs.append((topic, msg))

    def of(self, topic):
        return [m for t, m in self.msgs if t == topic]


class Sub:
    def __init__(self):
        self.queue = []

    def drain(self):
        out, self.queue = self.queue, []
        return out


def objects(pos, hidden=()):
    def obj(tag, kind, p):
        return ObjectState(tag, f"o{tag}", kind, Pose(p), time.time(), "test")
    cubes = [obj(t, "cube", p if len(p) == 3 else [p[0], p[1], 0.015]) for t, p in pos.items() if t not in hidden]
    return Topic.OBJECTS, ObjectArray(cubes + [obj(1, "bin", [0.10, 0.25, 0.0]), obj(2, "bin", [0.10, -0.25, 0.0])],
                                      "test")


def make_node(tmp_path, monkeypatch, **stacking):
    cubes = {t: Cube(t, f"c{t}", "standard", "red" if t % 2 else "blue", 0.03, 0.03, True, "") for t in CUBES}
    bins = {1: Bin(1, "bin_blue", "blue"), 2: Bin(2, "bin_red", "red")}
    monkeypatch.setattr(node_mod, "load_objects", lambda: (cubes, bins))
    n = node_mod.TaskManager(scenario="stacking", autostart=True, propose_time=0.0, idle_home_delay=60.0,
                             settle_time=0.0, metrics_dir=str(tmp_path / "run"),
                             stacking={"gone_time": 0.05, "unseen_time": 0.02, **stacking})
    n.pub, n.sub = Pub(), Sub()
    n.setup()
    n.trials.path = tmp_path / "trials.csv"
    return n


def pump(n, *msgs):
    n.sub.queue.extend(msgs)
    n.step()


def reply(n, status="succeeded"):
    g = n.pub.of(Topic.ARM_GOAL)[-1]
    pump(n, (Topic.ARM_STATUS, GoalStatus(g.goal_id, status)))
    return g


def arm_state(n, gripper, tool):
    joints = dict(n.kin.q_to_robot(n.home_q))
    joints["gripper"] = gripper
    return Topic.ARM_STATE, ArmState(joints=joints, tool=ToolTarget(list(tool)))


def hand(p=HAND):
    return Topic.HAND_STATE, HandState("right", True, position=list(p), velocity=[0.0, 0.0, 0.0])


def safety(mode, stop=None):
    stop = mode in ("monitored_stop", "release") if stop is None else stop
    return Topic.SAFETY, SafetyState(speed_scale=0.0 if stop else 1.0, stop=stop, mode=mode)


def hand_over_current(n, pos):
    tag = n.job.tag
    for step in ("approach", "descend", "close"):
        assert n.job.step == step
        reply(n)
    p = pos[tag]
    pump(n, arm_state(n, 20.0, [p[0], p[1], 0.015]), hand())
    time.sleep(0.16)
    pump(n, hand())
    assert n.job.step == "handover"
    pump(n, hand())
    goal = n.pub.of(Topic.HANDOVER_GOAL)[-1]
    assert isinstance(goal, HandoverGoal) and goal.active and goal.tag_id == tag
    pump(n, safety("handover_approach"))
    reply(n)
    pump(n, safety("monitored_stop"))
    pump(n, safety("release"))
    reply(n)
    pump(n, safety("retreat"))
    assert n.tracks[tag].handed
    reply(n)
    assert n.job is None
    return tag, goal


def test_stacking_trial_with_fake_arm_and_hand_through_all_cubes(tmp_path, monkeypatch):
    n = make_node(tmp_path, monkeypatch)
    pos = {t: list(p) for t, p in CUBES.items()}
    pump(n, objects(pos), hand())
    assert n.metrics.running and n.metrics.scenario == "stacking"
    pump(n, objects(pos), hand())
    assert n.job is not None and n.handover.tag == n.job.tag
    assert n.job.tag == n.stack_order[0]
    cfg = load_stacking_config()
    for k in range(6):
        tag, goal = hand_over_current(n, pos)
        assert goal.preview is True
        target = np.asarray(goal.target.pos)
        assert np.allclose(goal.ready, ready_point(target, n.pan_axis, cfg.ready_standoff), atol=1e-3)
        pump(n, objects(pos), hand())
        if k < 5:
            assert n.job is not None and n.job.tag != tag and n.job.step == "approach"
            assert n.pub.of(Topic.ARM_GOAL)[-1].kind == "pose"
        pos[tag] = list(ZONE)
        pump(n, objects(pos), hand())
        time.sleep(0.06)
        pump(n, objects(pos), hand())
        assert n.tracks[tag].outcome == "placed" and n.pyramid.count == k + 1
        assert tag not in n.stack_order
    pump(n, objects(pos), hand())
    assert not n.metrics.running and n.stack_finished
    row = n.metrics.last_row
    assert row["placed"] == 6 and row["dropped"] == 0 and row["completed"] == 1 and row["makespan_s"] != ""
    assert row["handovers"] == 6
    state = n.pub.of(Topic.TASK_STATE)[-1]
    assert isinstance(state, TaskState) and state.scenario == "stacking"
    assert state.stack["done"] and state.stack["filled"] == 6 and state.stack["next_slot"] is None
    assert (tmp_path / "run" / "handovers.csv").exists()


def test_late_condition_and_fixed_handover_point(tmp_path, monkeypatch):
    n = make_node(tmp_path, monkeypatch, preview=False, handover_from="fixed")
    pos = {t: list(p) for t, p in CUBES.items()}
    pump(n, objects(pos), hand())
    pump(n, objects(pos), hand())
    _, goal = hand_over_current(n, pos)
    assert goal.preview is False and goal.ready is not None
    assert np.linalg.norm(np.asarray(goal.target.pos) - np.asarray(load_stacking_config().fixed_point)) < 0.02


def test_placed_after_gone_time_but_not_after_a_short_occlusion(tmp_path, monkeypatch):
    n = make_node(tmp_path, monkeypatch, gone_time=0.3)
    pos = {t: list(p) for t, p in CUBES.items()}
    n.mode = "paused"
    pump(n, objects(pos))
    tr = n.tracks[10]
    tr.handed, tr.status = True, "done"
    pump(n, objects(pos, hidden=(10,)))
    time.sleep(0.1)
    pump(n, objects(pos, hidden=(10,)))
    pump(n, objects(pos))
    time.sleep(0.25)
    pump(n, objects(pos))
    assert tr.outcome is None and n.pyramid.count == 0
    pump(n, objects(pos, hidden=(10,)))
    time.sleep(0.05)
    pump(n, objects(pos, hidden=(10,)))
    time.sleep(0.32)
    pump(n, objects(pos, hidden=(10,)))
    assert tr.outcome == "placed" and n.pyramid.count == 1


def test_cube_taken_from_the_workspace_without_a_handover_is_human_took(tmp_path, monkeypatch):
    n = make_node(tmp_path, monkeypatch)
    pos = {t: list(p) for t, p in CUBES.items()}
    n.mode = "paused"
    pump(n, objects(pos))
    n.mode = "auto"
    n._set_mode("auto")
    pos[11] = [0.47, 0.30, 0.015]
    pump(n, objects(pos))
    time.sleep(0.06)
    pump(n, objects(pos))
    assert n.tracks[11].outcome == "human_took" and n.tracks[11].status == "done"
    assert 11 not in n._stack_candidates() and 11 not in n.stack_order
    assert n.pyramid.count == 0


class FakeWorld:
    def __init__(self, poses, tool):
        self.poses = {k: np.asarray(v, float) for k, v in poses.items()}
        self.tool = np.asarray(tool, float)
        self.manifest = {"cubes": [{"name": k} for k in poses]}
        self.grabbed = None

    def body_pose_base(self, name):
        return Pose(self.poses[name])

    def site_pose(self, name):
        return Pose(self.tool)

    def base_from_mujoco(self):
        return Pose()

    def held(self, side):
        return None

    def gripper_holds(self, name):
        return False

    def grasp(self, side, name, target):
        self.grabbed = name


def test_grasp_rule_in_stacking():
    zone = load_stacking_config().zone
    world = FakeWorld({"table": [0.25, 0.0, 0.015], "gripper": [0.30, 0.10, 0.12], "stack": [0.455, 0.35, 0.015]},
                      tool=[0.30, 0.10, 0.12])
    g = Grasper(world, "right", rule="stacking", zone=zone)
    g.try_grab(Pose([0.25, 0.0, 0.02]))
    assert world.grabbed is None
    g.try_grab(Pose([0.30, 0.10, 0.12]))
    assert world.grabbed == "gripper"
    world.grabbed, g.offset = None, None
    g.try_grab(Pose([0.455, 0.35, 0.02]))
    assert world.grabbed == "stack"
    world.grabbed, g.offset = None, None
    g.set_rule(None)
    g.try_grab(Pose([0.25, 0.0, 0.02]))
    assert world.grabbed == "table"
    world.tool = np.array([0.25, 0.0, 0.03])
    g2 = Grasper(world, "right", rule="stacking")
    assert g2.zone is not None and not g2.allowed("table")


def test_stack_state_has_the_zone_and_the_robot_pick_ring(tmp_path, monkeypatch):
    n = make_node(tmp_path, monkeypatch)
    pump(n, objects({t: list(p) for t, p in CUBES.items()}), hand())
    stack = n.pub.of(Topic.TASK_STATE)[-1].stack
    cfg = load_stacking_config()
    assert stack["zone"] == [cfg.zone.x[0], cfg.zone.x[1], cfg.zone.y[0], cfg.zone.y[1]]
    assert np.allclose(stack["pick"]["axis"], n.pan_axis, atol=1e-4)
    assert 0 < stack["pick"]["r_min"] < stack["pick"]["r_max"] < np.hypot(cfg.zone.x[0], cfg.zone.y[0])


def test_switching_to_stacking_and_back_resets_the_cubes_for_that_scenario(tmp_path, monkeypatch):
    n = make_node(tmp_path, monkeypatch)
    n.scenario = "sorting"
    n.mode = "paused"
    pos = {t: list(p) for t, p in CUBES.items()}
    pump(n, objects(pos), hand())
    for name, mode in (("stacking", "near"), ("sorting", None)):
        pump(n, objects(pos), (Topic.OPERATOR_COMMAND, node_mod.OperatorCommand(kind="set_scenario", mode=name)))
        assert n.scenario == name and n.mode == "resetting"
        assert n.pub.of(Topic.ARM_GOAL)[-1].kind == "home"
        reply(n)
        cmd = [c for c in n.pub.of(Topic.OPERATOR_COMMAND) if c.kind == "reset_world"][-1]
        assert cmd.mode == mode
        n.reset_world_at = time.time() - 2.0
        pump(n, objects(pos))
        assert n.mode == "paused" and n.trial_pending


def test_near_layout_keeps_every_cube_in_the_spawn_ring():
    from sim.scene_builder import build, load_config, sample_layout
    cfg = load_config()
    _, _, manifest = build(cfg)
    assert any(c["far"] for c in manifest["cubes"])
    r_max = cfg["cubes"]["spawn"]["radius"][1]
    far = sample_layout(cfg, manifest, 3)
    near = sample_layout(cfg, manifest, 3, far=False)
    assert any(np.hypot(*far[c["name"]][:2]) > r_max + 1e-6 for c in manifest["cubes"])
    assert all(np.hypot(*near[c["name"]][:2]) <= r_max + 1e-6 for c in manifest["cubes"])
