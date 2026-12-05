import numpy as np
import pytest

from interfaces.messages import SupervisorMode, ToolTarget
from task.handover import HandoverMachine, Phase, handover_point, predict_hand

N, AP, MS, RE, RT = (m.value for m in (SupervisorMode.NORMAL, SupervisorMode.HANDOVER_APPROACH,
                                       SupervisorMode.MONITORED_STOP, SupervisorMode.RELEASE,
                                       SupervisorMode.RETREAT))


class Fake:
    def __init__(self):
        self.goals = []
        self.published = []
        self.said = []

    def send_goal(self, kind, target=None, gripper=None, speed=None):
        gid = f"g{len(self.goals)}"
        self.goals.append((gid, kind, target, gripper, speed))
        return gid

    def publish(self, goal):
        self.published.append(goal)

    def say(self, text, level="info"):
        self.said.append(text)


@pytest.fixture
def m():
    f = Fake()
    machine = HandoverMachine(f.send_goal, f.publish, f.say, speed=0.15, propose_time=0.5, release_timeout=10.0)
    machine.fake = f
    return machine


TARGET = ToolTarget([0.25, 0.0, 0.12], 0.0, 0.0)


def to_stopped(m, t=0.0):
    m.request(7)
    assert m.begin_pick(t) == 7
    m.grasped(t + 1)
    assert m.needs_point
    goal = m.locate(TARGET, t + 1, side="right")
    assert goal.active and goal.locked and goal.tag_id == 7 and goal.side == "right"
    assert m.step(t + 1.2, N) is None
    assert not m.fake.goals
    assert m.step(t + 1.6, N) is None
    gid, kind, target, _, speed = m.fake.goals[-1]
    assert kind == "pose" and target is TARGET and speed == 0.15
    m.on_status(gid, "accepted")
    assert m.step(t + 2, AP) is None
    m.on_status(gid, "succeeded")
    n = len(m.fake.goals)
    assert m.step(t + 3.9, AP) is None
    assert m.step(t + 3.95, AP) is None
    assert m.phase == Phase.APPROACH and len(m.fake.goals) == n
    assert m.step(t + 4, MS) == "stopped"
    assert m.phase == Phase.MONITORED_STOP


def test_predict_and_point():
    p = predict_hand([0.5, 0.0, 0.1], [0.2, 0.0, 0.0], 0.05, 0.15)
    assert np.allclose(p, [0.54, 0.0, 0.1])
    assert np.allclose(predict_hand([0.5, 0, 0.1], None, 0.1, 0.1), [0.5, 0, 0.1])
    q = handover_point([0.5, 0.0, 0.1], [0.04, 0.0, 0.06], 0.08)
    assert np.allclose(q, [0.42, 0.0, 0.1])
    assert np.allclose(handover_point([0.05, 0.0, 0.1], [0.04, 0.0], 0.08), [0.04, 0.0, 0.1])


def test_full_sequence(m):
    to_stopped(m)
    assert m.step(5, MS) is None
    assert m.step(6, RE) is None
    gid, kind, _, gripper, _ = m.fake.goals[-1]
    assert kind == "gripper" and gripper == m.gripper_open and m.phase == Phase.RELEASE
    m.on_status(gid, "running")
    assert m.step(6.2, RE) is None
    m.on_status(gid, "succeeded")
    assert m.step(6.5, RE) is None
    assert m.step(6.6, RT) == "released"
    gid, kind, *_ = m.fake.goals[-1]
    assert kind == "retreat" and m.phase == Phase.RETREAT
    assert m.fake.published[-1].active
    m.on_status(gid, "succeeded")
    assert m.step(8, RT) == "done"
    last = m.fake.published[-1]
    assert not last.active and last.target is TARGET
    assert m.phase == Phase.IDLE and m.queue == []


def test_point_is_locked(m):
    to_stopped(m)
    first = m.fake.published[-1]
    assert m.locate(ToolTarget([0.3, 0.1, 0.1]), 5) is first
    assert len(m.fake.published) == 1


def test_no_release_without_supervisor(m):
    to_stopped(m)
    for t in range(5, 14):
        assert m.step(t, MS) is None
    assert all(k != "gripper" for _, k, *_ in m.fake.goals)


def test_release_timeout_cancels(m):
    to_stopped(m)
    ev = m.step(15, MS)
    assert ev[0] == "cancel"
    assert not m.fake.published[-1].active
    assert m.phase == Phase.IDLE and m.queue == []


def test_approach_rejected_cancels(m):
    m.request(3)
    m.begin_pick(0)
    m.grasped(1)
    m.locate(TARGET, 1)
    m.step(2, N)
    m.on_status(m.goal_id, "rejected", "unreachable")
    ev = m.step(2.1, N)
    assert ev[0] == "cancel" and "unreachable" in ev[1]
    assert not m.fake.published[-1].active


def test_stale_status_of_other_goal_ignored(m):
    to_stopped(m)
    m.on_status("someone-else", "failed")
    assert m.step(5, MS) is None
    assert m.phase == Phase.MONITORED_STOP


def test_release_stuck_mode_retreats_after_timeout(m):
    to_stopped(m)
    m.step(5, RE)
    m.on_status(m.goal_id, "succeeded")
    assert m.step(6, RE) is None
    assert m.step(16, RE) == "released"
    assert not m.fake.published[-1].active
    assert m.fake.goals[-1][1] == "retreat"


def test_queue_and_pick_retry(m):
    assert m.request(1) == 0
    assert m.request(2) == 1
    assert m.request(1) == 0
    assert m.phase == Phase.SELECT
    assert m.begin_pick(0) == 1
    assert m.begin_pick(0) is None
    m.pick_failed(give_up=False)
    assert m.phase == Phase.SELECT and m.tag == 1
    m.begin_pick(1)
    m.pick_failed(give_up=True)
    assert m.tag == 2 and m.phase == Phase.SELECT
    m.drop(2)
    assert m.phase == Phase.IDLE


def test_drop_in_progress_refused(m):
    m.request(1)
    m.begin_pick(0)
    with pytest.raises(RuntimeError):
        m.drop(1)


def test_resume_resends_same_point(m):
    to_stopped(m)
    m.step(5, RE)
    n = len(m.fake.goals)
    m.on_status(m.goal_id, "preempted")
    m.resume(20)
    assert len(m.fake.goals) == n + 1 and m.fake.goals[-1][1] == "gripper"

    f = Fake()
    m2 = HandoverMachine(f.send_goal, f.publish, propose_time=0.0)
    m2.request(4)
    m2.begin_pick(0)
    m2.grasped(0)
    m2.locate(TARGET, 0)
    m2.step(0.1, N)
    m2.on_status(m2.goal_id, "preempted")
    m2.resume(1)
    assert [g[1] for g in f.goals] == ["pose", "pose"]
    assert f.goals[-1][2] is TARGET
    assert len(f.published) == 1


def test_resume_restarts_release_timeout(m):
    to_stopped(m)
    m.resume(13)
    assert m.step(14, MS) is None


def test_abort_clears_marker(m):
    to_stopped(m)
    m.abort()
    assert not m.fake.published[-1].active
    assert m.phase == Phase.IDLE and m.queue == []


def test_hold_rejection_of_the_approach_counts_as_arrived(m):
    m.request(5)
    m.begin_pick(0)
    m.grasped(1)
    m.locate(TARGET, 1)
    m.step(2, N)
    m.on_status(m.goal_id, "rejected", MS)
    assert m.goal_status == "succeeded"
    assert m.step(2.1, MS) == "stopped"


def test_hold_rejection_in_later_phases_is_ignored(m):
    to_stopped(m)
    m.step(5, RE)
    gid = m.goal_id
    m.on_status(gid, "rejected", RE)
    assert m.goal_status is None and m.phase == Phase.RELEASE


def test_no_monitored_stop_after_arrival_cancels_after_timeout(m):
    m.request(5)
    m.begin_pick(0)
    m.grasped(1)
    m.locate(TARGET, 1)
    m.step(2, N)
    m.on_status(m.goal_id, "succeeded")
    assert m.step(3, AP) is None
    assert m.step(12, AP) is None
    ev = m.step(13.5, AP)
    assert ev[0] == "cancel" and "monitored stop" in ev[1]


def test_taken_from_the_closed_gripper_opens_it_and_finishes_like_a_release(m):
    to_stopped(m)
    assert m.taken(5.0)
    gid, kind, _, gripper, _ = m.fake.goals[-1]
    assert kind == "gripper" and gripper == m.gripper_open and m.phase == Phase.RELEASE
    assert any("taken" in s for s in m.fake.said)
    m.on_status(gid, "succeeded")
    assert m.step(5.5, RT) == "released"
    rid = m.fake.goals[-1][0]
    assert m.fake.goals[-1][1] == "retreat"
    m.on_status(rid, "succeeded")
    assert m.step(7.0, N) == "done"


def test_taken_during_the_approach_goal_preempts_it(m):
    m.request(7)
    m.begin_pick(0.0)
    m.grasped(1.0)
    m.locate(TARGET, 1.0, side="right")
    m.step(1.6, N)
    m.on_status(m.fake.goals[-1][0], "running")
    assert m.taken(2.0)
    assert m.fake.goals[-1][1] == "gripper" and m.phase == Phase.RELEASE


def test_taken_is_refused_outside_the_handover_point_phases(m):
    assert not m.taken(0.0)
    m.request(7)
    m.begin_pick(0.0)
    assert not m.taken(0.5)
    assert m.phase == Phase.PICK


def test_paused_approach_times_out(m):
    m.request(4)
    m.begin_pick(0)
    m.grasped(1)
    m.locate(TARGET, 1)
    m.step(1.6, N)
    gid = m.fake.goals[-1][0]
    m.on_status(gid, "accepted")
    assert m.step(2, AP) is None
    assert m.step(11, AP) is None
    ev = m.step(12.5, AP)
    assert ev[0] == "cancel" and "approach not finished" in ev[1]
    assert not m.fake.published[-1].active and m.phase == Phase.IDLE


def test_release_held_for_the_hand_is_resent_then_times_out(m):
    to_stopped(m)
    assert m.step(6, RE) is None
    gid = m.fake.goals[-1][0]
    m.on_status(gid, "rejected", "hand not at the handover point")
    n = len(m.fake.goals)
    assert m.step(6.1, RE) is None
    assert len(m.fake.goals) == n + 1 and m.fake.goals[-1][1] == "gripper"
    ev = m.step(16.5, RE)
    assert ev[0] == "cancel" and "gripper not opened" in ev[1]
