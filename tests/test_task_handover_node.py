import csv
import time

import numpy as np
import pytest

import task.node as node_mod
from interfaces.config import load_handover_config
from interfaces.messages import (ArmState, GoalStatus, HandoverGoal, HandState, ObjectArray, OperatorCommand,
                                 SafetyState, TaskState, Topic, ToolTarget)
from interfaces.objects import ObjectState
from interfaces.transforms import Pose
from task.objects import Bin, Cube

CUBE = [0.22, 0.06, 0.015]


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


def objects():
    def obj(tag, kind, pos):
        return ObjectState(tag, f"o{tag}", kind, Pose(pos), time.time(), "test")
    return ObjectArray([obj(11, "cube", CUBE), obj(12, "cube", [0.20, -0.10, 0.015]),
                        obj(1, "bin", [0.10, 0.25, 0.0]), obj(2, "bin", [0.10, -0.25, 0.0])], "test")


@pytest.fixture
def node(tmp_path, monkeypatch):
    cubes = {11: Cube(11, "red", "cube", "red", 0.03, 0.05, True, ""),
             12: Cube(12, "heavy", "cube", "blue", 0.03, 0.5, False, "too_heavy")}
    bins = {1: Bin(1, "red bin", "red"), 2: Bin(2, "blue bin", "blue")}
    monkeypatch.setattr(node_mod, "load_objects", lambda: (cubes, bins))
    n = node_mod.TaskManager(scenario="handover", autostart=True, propose_time=0.0, idle_home_delay=60.0, settle_time=0.0,
                             metrics_dir=str(tmp_path / "run"))
    n.pub, n.sub = Pub(), Sub()
    n.setup()
    n.trials.path = tmp_path / "trials.csv"
    return n


def pump(n, *msgs):
    n.sub.queue.extend(msgs)
    n.step()


def last_goal(n):
    return n.pub.of(Topic.ARM_GOAL)[-1]


def reply(n, status="succeeded"):
    g = last_goal(n)
    pump(n, (Topic.ARM_STATUS, GoalStatus(g.goal_id, status)))
    return g


def arm_state(n, gripper):
    joints = dict(n.kin.q_to_robot(n.home_q))
    joints["gripper"] = gripper
    return Topic.ARM_STATE, ArmState(joints=joints, tool=ToolTarget(list(CUBE)))


def safety(mode):
    stop = mode in ("monitored_stop", "release")
    return Topic.SAFETY, SafetyState(speed_scale=0.0 if stop else 1.0, stop=stop, mode=mode)


def test_full_handover_through_the_node(node, tmp_path):
    n = node
    pump(n, (Topic.OBJECTS, objects()))
    assert n.metrics.running and n.metrics.scenario == "handover"
    assert not n.pub.of(Topic.ARM_GOAL)

    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=12)))
    assert "cannot bring tag 12" in n.message
    assert n.handover.queue == []

    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=11)))
    pump(n)
    assert n.job is not None and n.job.tag == 11 and n.job.step == "approach"
    state = n.pub.of(Topic.TASK_STATE)[-1]
    assert isinstance(state, TaskState) and state.scenario == "handover"

    for step in ("approach", "descend", "close"):
        assert n.job.step == step
        reply(n)
    assert n.job.step == "check_grasp"
    pump(n, arm_state(n, 20.0), (Topic.HAND_STATE, HandState("right", True, position=[0.50, 0.0, 0.12],
                                                              velocity=[0.0, 0.0, 0.0])))
    time.sleep(0.2)
    pump(n)
    assert n.job.step == "handover"
    pump(n)
    goals = n.pub.of(Topic.HANDOVER_GOAL)
    assert len(goals) == 1 and goals[0].active and goals[0].locked and goals[0].tag_id == 11
    region = load_handover_config().reachable_region
    assert region.contains(goals[0].target.pos)

    pump(n, safety("handover_approach"))
    g = last_goal(n)
    assert g.kind == "pose" and g.target is goals[0].target
    reply(n)
    assert n.handover.phase.value == "approach"
    pump(n, safety("handover_approach"))
    assert last_goal(n) is g and n.handover.phase.value == "approach"

    pump(n, safety("monitored_stop"))
    assert n.handover.phase.value == "monitored_stop"
    assert n.pub.of(Topic.TASK_STATE)[-1].robot_step == "handover_monitored_stop"
    assert last_goal(n) is g
    pump(n, safety("release"))
    g = last_goal(n)
    assert g.kind == "gripper" and g.gripper == n.handover.gripper_open > 60.0
    reply(n)
    pump(n, safety("retreat"))
    assert n.tracks[11].status == "done" and n.tracks[11].handed
    g = last_goal(n)
    assert g.kind == "retreat"
    reply(n)
    assert n.job is None and not n.at_home
    end = n.pub.of(Topic.HANDOVER_GOAL)[-1]
    assert isinstance(end, HandoverGoal) and not end.active and end.goal_id == goals[0].goal_id
    assert len(n.pub.of(Topic.HANDOVER_GOAL)) == 2

    pump(n, safety("normal"))
    assert not n.metrics.running
    with open(tmp_path / "run" / "trials.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["scenario"] == "handover" and row["completed"] == "1"
    assert row["handovers"] == "1" and row["requests"] == "1" and row["robot_cubes"] == "1"
    assert float(row["handover_mean_s"]) >= 0.0


def test_handover_without_hand_uses_default_spot(node, monkeypatch):
    n = node
    n.hand_wait = 0.0
    pump(n, (Topic.OBJECTS, objects()))
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=11)))
    pump(n)
    for _ in range(3):
        reply(n)
    pump(n, arm_state(n, 20.0))
    time.sleep(0.2)
    pump(n)
    pump(n)
    goal = n.pub.of(Topic.HANDOVER_GOAL)[-1]
    assert goal.active and goal.side is None
    assert "default spot" in " ".join([n.message])


def test_unreachable_handover_falls_back_to_bin(node):
    n = node
    from interfaces.config import Region
    n.handover_cfg = load_handover_config({"reachable_region": {"x": [0.7, 0.8], "y": [-0.05, 0.05],
                                                                "z": [0.1, 0.2]}})
    assert isinstance(n.handover_cfg.reachable_region, Region)
    pump(n, (Topic.OBJECTS, objects()))
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=11)))
    pump(n)
    for _ in range(3):
        reply(n)
    pump(n, arm_state(n, 20.0), (Topic.HAND_STATE, HandState("right", True, position=[0.5, 0.0, 0.12])))
    time.sleep(0.2)
    pump(n)
    pump(n)
    assert n.job.step == "carry"
    assert not n.pub.of(Topic.HANDOVER_GOAL)
    assert n.handover.queue == []
    assert "into its bin" in n.message


def test_scenario_switch(node):
    n = node
    n.scenario = "sorting"
    pump(n, (Topic.OBJECTS, objects()))
    assert n.metrics.scenario == "sorting"
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="set_scenario", mode="bogus")))
    assert n.scenario == "sorting"
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="set_scenario", mode="handover")))
    assert n.scenario == "handover" and n.trial_pending is False
    assert n.metrics.scenario == "handover" and n.metrics.trial == 2
    assert n.plan is None


def to_monitored_stop(n):
    pump(n, (Topic.OBJECTS, objects()))
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=11)))
    pump(n)
    for _ in range(3):
        reply(n)
    pump(n, arm_state(n, 20.0), (Topic.HAND_STATE, HandState("right", True, position=[0.50, 0.0, 0.12],
                                                          velocity=[0.0, 0.0, 0.0])))
    time.sleep(0.2)
    pump(n)
    pump(n)
    pump(n, safety("handover_approach"))
    reply(n)
    pump(n, safety("monitored_stop"))
    assert n.handover.phase.value == "monitored_stop"


def rejected(n, goal, mode):
    pump(n, (Topic.ARM_STATUS, GoalStatus(goal.goal_id, "rejected", reason=mode)))


def test_pause_resume_in_monitored_stop_sends_no_motion(node):
    n = node
    to_monitored_stop(n)
    before = len(n.pub.of(Topic.ARM_GOAL))
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="pause")))
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="start")), safety("monitored_stop"))
    kinds = [g.kind for g in n.pub.of(Topic.ARM_GOAL)[before:]]
    assert kinds == ["stop"]
    assert n.handover.phase.value == "monitored_stop" and n.job is not None


def test_goal_held_in_monitored_stop_is_resent_not_failed(node):
    n = node
    to_monitored_stop(n)
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="reset_scene")), safety("monitored_stop"))
    home = last_goal(n)
    assert home.kind == "home" and n.reset_goal == home.goal_id
    assert not n.pub.of(Topic.HANDOVER_GOAL)[-1].active
    rejected(n, home, "monitored_stop")
    pump(n, safety("monitored_stop"))
    assert n.reset_goal == home.goal_id and n.reset_world_at is None
    assert last_goal(n) is home
    pump(n, safety("normal"))
    assert n.pub.of(Topic.ARM_GOAL)[-1].goal_id == home.goal_id
    pump(n, (Topic.ARM_STATUS, GoalStatus(home.goal_id, "succeeded")))
    assert n.reset_goal is None and n.reset_world_at is not None


def test_retreat_held_in_release_is_resent_and_handover_completes(node):
    n = node
    to_monitored_stop(n)
    pump(n, safety("release"))
    reply(n)
    pump(n, safety("retreat"))
    retreat = last_goal(n)
    assert retreat.kind == "retreat"
    pump(n, safety("release"), (Topic.ARM_STATUS, GoalStatus(retreat.goal_id, "rejected", reason="release")))
    assert n.job is not None and n.handover.phase.value == "retreat"
    pump(n, safety("retreat"))
    assert n.pub.of(Topic.ARM_GOAL)[-1].goal_id == retreat.goal_id
    for _ in range(5):
        pump(n, (Topic.SAFETY, SafetyState(speed_scale=0.0, stop=True, zone="stop", mode="retreat")))
    pump(n, (Topic.SAFETY, SafetyState(speed_scale=0.0, stop=True, zone="stop", mode="fallback", fallback=True)))
    assert n.job is not None and n.handover.phase.value == "retreat"
    reply(n)
    assert n.job is None and not n.pub.of(Topic.HANDOVER_GOAL)[-1].active


def to_point(n):
    pump(n, (Topic.OBJECTS, objects()))
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=11)))
    pump(n)
    for _ in ("approach", "descend", "close"):
        reply(n)
    pump(n, arm_state(n, 20.0), (Topic.HAND_STATE, HandState("right", True, position=[0.50, 0.0, 0.12],
                                                              velocity=[0.0, 0.0, 0.0])))
    time.sleep(0.2)
    pump(n)
    pump(n)
    goal = n.pub.of(Topic.HANDOVER_GOAL)[-1]
    pump(n, safety("handover_approach"))
    return goal


def hand_at(goal, dx):
    p = (np.asarray(goal.target.pos) + [dx, 0.0, 0.0]).tolist()
    return Topic.HAND_STATE, HandState("right", True, position=p, velocity=[0.0, 0.0, 0.0])


def test_cube_pulled_out_of_the_closed_gripper_at_the_point_counts_as_taken(node):
    n = node
    goal = to_point(n)
    reply(n)
    pump(n, safety("monitored_stop"))
    assert n.handover.phase.value == "monitored_stop"
    pump(n, hand_at(goal, 0.10), arm_state(n, 20.0))
    pump(n, hand_at(goal, 0.10), arm_state(n, 2.0))
    assert n.job is not None and n.job.step == "handover"
    g = last_goal(n)
    assert g.kind == "gripper" and g.gripper == n.handover.gripper_open
    assert n.handover.phase.value == "release"
    reply(n)
    pump(n, safety("retreat"))
    assert n.tracks[11].handed and n.tracks[11].status == "done"
    assert n.tracks[11].failures == 0
    assert last_goal(n).kind == "retreat"


def test_vr_case_hand_drags_the_arm_before_the_approach_goal_ends(node):
    n = node
    goal = to_point(n)
    g = last_goal(n)
    pump(n, (Topic.ARM_STATUS, GoalStatus(g.goal_id, "running")))
    pump(n, safety("monitored_stop"), hand_at(goal, 0.05), arm_state(n, 20.0))
    pump(n, hand_at(goal, 0.05), arm_state(n, 5.0))
    assert n.job is not None and n.handover.phase.value == "release"
    assert last_goal(n).kind == "gripper"


def test_cube_gone_without_a_hand_near_is_still_lost(node):
    n = node
    goal = to_point(n)
    reply(n)
    pump(n, safety("monitored_stop"))
    pump(n, hand_at(goal, 0.40), arm_state(n, 2.0))
    assert n.job is None
    assert n.tracks[11].failures == 1 and not n.tracks[11].handed
    assert "lost the cube at the handover point" in n.message


def test_switching_to_handover_while_paused_does_not_crash(tmp_path, monkeypatch):
    cubes = {11: Cube(11, "red", "cube", "red", 0.03, 0.05, True, "")}
    bins = {1: Bin(1, "red bin", "red"), 2: Bin(2, "blue bin", "blue")}
    monkeypatch.setattr(node_mod, "load_objects", lambda: (cubes, bins))
    n = node_mod.TaskManager(autostart=False, metrics_dir=str(tmp_path / "run"))
    n.pub, n.sub = Pub(), Sub()
    n.setup()
    pump(n, (Topic.OBJECTS, objects()))
    assert not n.metrics.running
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="set_scenario", mode="handover")))
    pump(n)
    assert n.scenario == "handover" and n.metrics.waiting_for() == []


@pytest.fixture
def sorting(tmp_path, monkeypatch):
    cubes = {11: Cube(11, "red", "cube", "red", 0.03, 0.05, True, ""),
             12: Cube(12, "blue", "cube", "blue", 0.03, 0.05, True, "")}
    bins = {1: Bin(1, "red bin", "red"), 2: Bin(2, "blue bin", "blue")}
    monkeypatch.setattr(node_mod, "load_objects", lambda: (cubes, bins))
    n = node_mod.TaskManager(scenario="sorting", autostart=True, alpha=0.0, idle_home_delay=60.0, settle_time=0.0,
                             metrics_dir=str(tmp_path / "run"))
    n.pub, n.sub = Pub(), Sub()
    n.setup()
    n.trials.path = tmp_path / "trials.csv"
    return n


def test_cube_selected_for_the_robot_is_not_planned_back_to_the_human(sorting):
    n = sorting
    pump(n, (Topic.OBJECTS, objects()))
    assert n.plan is not None and {a.owner for a in n.plan.assignments.values()} == {"human"}
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=12)))
    pump(n, (Topic.OBJECTS, objects()))
    assert n.tracks[12].lock == "robot"
    owner_12 = n.plan.assignments[12].owner if 12 in n.plan.assignments else "robot"
    assert owner_12 == "robot" and (n.job is None or n.job.tag == 12)
    n.tracks[12].failures = n.max_failures
    if n.job is not None:
        n._abort_job("test")
    n.dirty = "test"
    pump(n, (Topic.OBJECTS, objects()))
    assert n.plan.assignments[12].owner == "human"


def test_after_a_handover_the_arm_goes_home_only_without_a_waiting_request(node):
    n = node
    pump(n, (Topic.OBJECTS, objects()))
    n.at_home, n.idle_home_delay = False, 0.0
    pump(n, (Topic.OPERATOR_COMMAND, OperatorCommand(kind="select_object", tag_id=11)))
    pump(n)
    assert n.home_goal is None and n.job is not None and n.job.tag == 11
    assert last_goal(n).kind == "pose"
    n.handover.abort(drop=True)
    n.job = None
    n.tracks[11].status = "done"
    pump(n)
    time.sleep(0.01)
    pump(n)
    assert n.home_goal is not None and last_goal(n).kind == "home"
