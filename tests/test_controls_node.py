import math
import time

import numpy as np
import pytest

import hardware
from controls.node import ArmController
from interfaces.messages import ArmGoal, ArmState, GoalStatus, SafetyState, Topic, ToolTarget


class FakeRobot:
    def __init__(self, joints):
        self.joints = dict(joints)
        self.is_connected = False

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        return {f"{k}.pos": v for k, v in self.joints.items()}

    def send_action(self, action):
        self.joints.update({k.removesuffix(".pos"): v for k, v in action.items()})


class FakeSub:
    def __init__(self):
        self.queue = []

    def drain(self):
        out, self.queue = self.queue, []
        return out


@pytest.fixture
def make(monkeypatch):
    def build(**params):
        cfg = hardware.load_robot_config()
        from controls.kinematics import SO101Kinematics
        kin = SO101Kinematics(cfg.get("sim", {}).get("joint_map", {}))
        home = dict(kin.q_to_robot(np.array(cfg["home_qpos"][:5], float)), gripper=60.0)
        monkeypatch.setattr(hardware, "make_robot", lambda backend=None, cfg=None: FakeRobot(home))
        c = ArmController(bus_cfg=None, **params)
        c.sub = FakeSub()
        c.out = []
        c.publish = lambda topic, msg: c.out.append((time.perf_counter(), topic, msg))
        c.setup()
        return c
    return build


def safe():
    return Topic.SAFETY, SafetyState(speed_scale=1.0, stop=False, zone="clear")


def statuses(c, gid):
    return [m.status for _, t, m in c.out if t == Topic.ARM_STATUS and isinstance(m, GoalStatus) and m.goal_id == gid]


def slow_planner(c, delay):
    plan = c.planner.plan_pose

    def slow(*a, **k):
        time.sleep(delay)
        return plan(*a, **k)
    c.planner.plan_pose = slow


TARGET = ToolTarget([0.22, 0.05, 0.10], -math.pi / 2, 0.0)


def run_realtime(c, seconds, *first):
    c.sub.queue.extend([safe(), *first])
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        c.step()
        time.sleep(1 / 60)
        c.sub.queue.append(safe())


def test_arm_state_keeps_publishing_while_a_slow_plan_runs(make):
    c = make()
    slow_planner(c, 0.35)
    t0 = time.perf_counter()
    run_realtime(c, 0.8, (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=TARGET, max_speed=0.2)))
    stamps = [t for t, topic, _ in c.out if topic == Topic.ARM_STATE]
    gaps = np.diff([t0] + stamps)
    assert gaps.max() < 0.1, gaps.max()
    accepted = next(t for t, topic, m in c.out if topic == Topic.ARM_STATUS and m.status == "accepted")
    assert accepted - t0 >= 0.3
    assert statuses(c, "g1")[:2] == ["accepted", "running"]
    held = [m for _, topic, m in c.out if topic == Topic.ARM_STATE and isinstance(m, ArmState)
            and m.stamp is not None][:3]
    assert held and all(m.status == "holding" for m in held)


def test_stop_during_planning_drops_the_goal_and_never_moves(make):
    c = make()
    slow_planner(c, 0.2)
    q0 = c.q_cmd.copy()
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=TARGET))]
    c.step()
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("s1", "stop"))]
    c.step()
    time.sleep(0.3)
    for _ in range(10):
        c.sub.queue.append(safe())
        c.step()
    assert statuses(c, "g1") == ["preempted"]
    assert statuses(c, "s1") == ["succeeded"]
    assert c.goal is None and c.pending is None and c.phase == "idle"
    assert np.allclose(c.q_cmd, q0)


def test_new_goal_during_planning_preempts_the_old_one(make):
    c = make()
    slow_planner(c, 0.15)
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=TARGET))]
    c.step()
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("g2", "home"))]
    c.step()
    time.sleep(0.4)
    c.sub.queue.append(safe())
    c.step()
    assert statuses(c, "g1") == ["preempted"]
    assert statuses(c, "g2")[0] == "accepted"


def test_watchdog_stops_while_planning(make):
    c = make()
    slow_planner(c, 0.3)
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=TARGET))]
    c.step()
    time.sleep(0.25)
    c.step()
    assert c.stop_reason == "no safety heartbeat" and c.speed_scale == 0.0 and c.status == "stopped"


def test_safety_stop_holds_after_the_plan_is_ready(make):
    c = make(plan_in_thread=False)
    c.sub.queue += [(Topic.SAFETY, SafetyState(speed_scale=0.0, stop=True, zone="stop")),
                    (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=TARGET))]
    q0 = c.q_cmd.copy()
    for _ in range(20):
        c.step()
        c.sub.queue.append((Topic.SAFETY, SafetyState(speed_scale=0.0, stop=True, zone="stop")))
    assert statuses(c, "g1")[:2] == ["accepted", "running"]
    assert np.allclose(c.q_cmd, q0) and c.status == "stopped"


def test_inline_planning_accepts_in_the_same_step(make):
    c = make(plan_in_thread=False)
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=TARGET))]
    c.step()
    assert statuses(c, "g1")[:2] == ["accepted", "running"] and c.phase == "move"


def run_retreat(c, target=TARGET):
    c.q_cmd = c.planner.plan_pose(c.home_q, (target.pos, target.pitch, target.roll), 0.2)[0][-1].q[-1].copy()
    c.robot.joints.update(c.kin.q_to_robot(c.q_cmd))
    start = c.kin.fk(c.q_cmd)[0]
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("r1", "retreat", max_speed=0.3))]
    for _ in range(600):
        c.step()
        c.last -= 1 / 60
        c.sub.queue.append(safe())
        if "succeeded" in statuses(c, "r1"):
            break
    assert statuses(c, "r1")[0] == "accepted" and statuses(c, "r1")[-1] == "succeeded"
    return start, c.kin.fk(c.q_cmd)[0]


def test_retreat_kind_is_accepted_and_ends_at_home(make):
    c = make(plan_in_thread=False, retreat_home=True)
    run_retreat(c)
    assert np.allclose(c.q_cmd, c.home_q, atol=1e-6)


def test_retreat_without_home_lifts_and_backs_off_only(make):
    c = make(plan_in_thread=False)
    assert not c.retreat_home
    start, end = run_retreat(c, ToolTarget([0.28, 0.06, 0.18], 0.0, 0.0))
    assert not np.allclose(c.q_cmd, c.home_q, atol=1e-3)
    assert end[2] - start[2] == pytest.approx(c.retreat_lift, abs=0.005)
    axis = c.kin.pan_axis[:2]
    assert np.linalg.norm(start[:2] - axis) - np.linalg.norm(end[:2] - axis) == pytest.approx(c.retreat_back, abs=0.005)


def test_unreachable_goal_rejected_from_the_worker(make):
    c = make()
    c.sub.queue += [safe(), (Topic.ARM_COMMAND, ArmGoal("g1", "pose", target=ToolTarget([0.9, 0.0, 0.1])))]
    c.step()
    for _ in range(100):
        time.sleep(0.01)
        c.sub.queue.append(safe())
        c.step()
        if statuses(c, "g1"):
            break
    assert statuses(c, "g1") == ["rejected"] and c.phase == "idle"
