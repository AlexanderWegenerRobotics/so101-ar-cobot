"""Static robot to human handover: where to hand the cube over, and the phases after the pick.

The task node runs the pick with its normal step machine (approach, descend, close, check grasp) and hands over to
`HandoverMachine` once the cube is in the gripper. The machine then waits for the node to place the handover point
(computed once, locked), publishes it as a `HandoverGoal`, sends the approach goal, and follows the supervisor's
mode: `MONITORED_STOP` once the arm stands at the point, `RELEASE` when the hand has dwelled there (the machine then
opens the gripper), `RETREAT` after the gripper is open (the machine sends the retreat goal). After the retreat it
publishes the goal with `active: false`, which ends the handover in the supervisor and clears the Quest marker.

Phases: idle, select (a request is queued, the arm is free to pick it), pick, approach, monitored_stop, release,
retreat. The machine never moves the handover point once it is locked.

If the human pulls the cube out of the still closed gripper at the point (the task sees the gripper closed without
the cube while the hand is at the cube), `taken` skips to the release: the gripper opens, the supervisor goes on to
`RETREAT` and the handover counts as done, never as a lost cube.

The phase after the approach is keyed on the supervisor's mode, not on the goal status: the approach goal succeeds
as soon as the trajectory ends, while the supervisor still needs `ssm.standstill_time` of measured standstill at the
point before it reports `monitored_stop`. In that gap the machine stays in `approach` and sends nothing. An arm goal
the supervisor holds in `monitored_stop` / `release` comes back `rejected` with that mode as the reason; for the
approach goal that means the arm already stands at the point, so it counts as arrived.

Every phase that waits ends after `release_timeout`: also an approach goal still running (paused by safety stops,
e.g. a hand inside the supervisor's worst-case distance) and a release whose gripper goal keeps being held because
the hand is no longer at the point. Both cancel (the cube is still in the gripper). The retreat has no timeout: it
waits for the hand to move back.
"""
from enum import Enum

import numpy as np

from interfaces.messages import HandoverGoal, SupervisorMode, ToolTarget

GRIPPER_OPEN = 60.0
HOLD_REASONS = (SupervisorMode.MONITORED_STOP.value, SupervisorMode.RELEASE.value)


class Phase(str, Enum):
    IDLE = "idle"
    SELECT = "select"
    PICK = "pick"
    APPROACH = "approach"
    MONITORED_STOP = "monitored_stop"
    RELEASE = "release"
    RETREAT = "retreat"


def predict_hand(position, velocity, age, horizon):
    """Constant velocity prediction of the palm `age + horizon` seconds ahead of the sample."""
    p = np.asarray(position, float)
    if velocity is None:
        return p.copy()
    return p + np.asarray(velocity, float) * max(age, 0.0) + np.asarray(velocity, float) * horizon


def handover_point(hand, pan_axis, standoff):
    """The point `standoff` meters from the (predicted) palm horizontally toward the robot's pan axis, at palm height,
    so the cube is offered in front of the hand instead of into it."""
    p = np.asarray(hand, float).copy()
    d = np.asarray(pan_axis[:2], float) - p[:2]
    n = float(np.linalg.norm(d))
    if n > 1e-6:
        p[:2] += d / n * min(standoff, n)
    return p


class HandoverMachine:
    """Pure logic, no bus. `send_goal(kind, target=None, gripper=None, speed=None) -> goal_id`,
    `publish_goal(HandoverGoal)` and `say(text, level)` are supplied by the node (or a test)."""

    def __init__(self, send_goal, publish_goal, say=None, speed=0.15, propose_time=0.5, release_timeout=20.0,
                 gripper_open=GRIPPER_OPEN):
        self.send_goal = send_goal
        self.publish_goal = publish_goal
        self.say = say or (lambda text, level="info": None)
        self.speed = speed
        self.propose_time = propose_time
        self.release_timeout = release_timeout
        self.gripper_open = gripper_open
        self.queue = []
        self._ids = 0
        self._reset()

    def _reset(self):
        self.phase = Phase.SELECT if self.queue else Phase.IDLE
        self.goal = None
        self.goal_id = None
        self.goal_status = None
        self.goal_reason = ""
        self.since = None
        self.located_at = None
        self.arrived_at = None
        self.running_since = None

    @property
    def tag(self):
        return self.queue[0] if self.queue else None

    @property
    def target(self):
        return self.goal.target if self.goal is not None else None

    @property
    def holding(self):
        return self.phase in (Phase.PICK, Phase.APPROACH, Phase.MONITORED_STOP)

    def request(self, tag):
        """Queue a 'bring me this one'. Returns its position in the queue (0 = next or in progress)."""
        if tag not in self.queue:
            self.queue.append(tag)
        if self.phase == Phase.IDLE:
            self.phase = Phase.SELECT
        return self.queue.index(tag)

    def drop(self, tag):
        """Forget a request. Only call it for a request that is not being picked or handed over."""
        if tag in self.queue:
            idx = self.queue.index(tag)
            if idx == 0 and self.phase not in (Phase.IDLE, Phase.SELECT):
                raise RuntimeError("cannot drop the request in progress, use abort")
            self.queue.remove(tag)
        if self.phase == Phase.SELECT and not self.queue:
            self.phase = Phase.IDLE

    def begin_pick(self, t):
        if self.phase != Phase.SELECT or not self.queue:
            return None
        self.phase, self.since = Phase.PICK, t
        return self.queue[0]

    def pick_failed(self, give_up):
        """The node's pick failed. Retry the same request later, or give it up."""
        if give_up and self.queue:
            self.queue.pop(0)
        self._reset()

    def grasped(self, t):
        if self.phase != Phase.PICK:
            return
        self.phase, self.since = Phase.APPROACH, t

    @property
    def needs_point(self):
        return self.phase == Phase.APPROACH and self.goal is None

    def locate(self, target, t, side=None, preview=None, ready=None):
        """Lock the handover point (once) and show it. `preview` and `ready` only in stacking (HandoverGoal)."""
        if not self.needs_point:
            return self.goal
        self._ids += 1
        self.goal = HandoverGoal(goal_id=f"handover-{self._ids}", target=target, locked=True, active=True,
                                 tag_id=self.tag, side=side, preview=preview,
                                 ready=None if ready is None else [round(float(v), 4) for v in ready])
        self.located_at = t
        self.publish_goal(self.goal)
        return self.goal

    def on_status(self, goal_id, status, reason=""):
        if goal_id is None or goal_id != self.goal_id:
            return
        if status == "rejected" and reason in HOLD_REASONS:
            if self.phase != Phase.APPROACH:
                return
            status = "succeeded"
        self.goal_status, self.goal_reason = status, reason

    def _send(self, kind, **kw):
        self.goal_status, self.goal_reason = None, ""
        self.arrived_at = None
        self.running_since = None
        self.goal_id = self.send_goal(kind, **kw)

    def _send_phase_goal(self):
        if self.phase == Phase.APPROACH:
            self._send("pose", target=self.goal.target, speed=self.speed)
        elif self.phase == Phase.RELEASE:
            self._send("gripper", gripper=self.gripper_open)
        elif self.phase == Phase.RETREAT:
            self._send("retreat", speed=self.speed)

    def resume(self, t):
        """After a pause (the node sent stop): send the current phase's goal again, to the same locked point, and
        restart the release timeout."""
        if self.phase == Phase.MONITORED_STOP:
            self.since = t
        if self.phase == Phase.APPROACH and self.goal_id is None:
            return
        if self.phase in (Phase.APPROACH, Phase.RELEASE, Phase.RETREAT):
            self._send_phase_goal()

    def step(self, t, mode):
        """Advance with the supervisor mode. Returns an event for the node: None, "stopped" (arm stands at the
        point), "released" (gripper open, the cube belongs to the human), "done" (retreat finished, handover over),
        or ("cancel", reason) while the cube is still in the gripper (the node decides what to do with it)."""
        mode = SupervisorMode(mode) if mode in SupervisorMode._value2member_map_ else SupervisorMode.NORMAL
        st = self.goal_status
        if self.phase == Phase.APPROACH:
            if self.goal is None:
                return None
            if self.goal_id is None:
                if t - self.located_at >= self.propose_time:
                    self._send_phase_goal()
                return None
            if st in ("failed", "rejected"):
                return self.cancel(f"approach {st}: {self.goal_reason}")
            if st != "succeeded":
                self.running_since = t if self.running_since is None else self.running_since
                if t - self.running_since > self.release_timeout:
                    return self.cancel(f"approach not finished within {self.release_timeout:.0f} s")
            if st == "succeeded":
                if mode in (SupervisorMode.MONITORED_STOP, SupervisorMode.RELEASE):
                    self.phase, self.since, self.arrived_at = Phase.MONITORED_STOP, t, None
                    self.say(f"handover: tag {self.tag} ready, reach in")
                    return "stopped"
                if self.arrived_at is None:
                    self.arrived_at = t
                elif t - self.arrived_at > self.release_timeout:
                    return self.cancel(f"arm at the point but no monitored stop within {self.release_timeout:.0f} s")
            return None
        if self.phase == Phase.MONITORED_STOP:
            if mode == SupervisorMode.RELEASE:
                self.phase, self.since = Phase.RELEASE, t
                self._send_phase_goal()
                return None
            if t - self.since > self.release_timeout:
                return self.cancel(f"nobody took tag {self.tag} within {self.release_timeout:.0f} s")
            return None
        if self.phase == Phase.RELEASE:
            if st != "succeeded" and t - self.since > self.release_timeout:
                return self.cancel(f"gripper not opened within {self.release_timeout:.0f} s")
            if st in ("failed", "rejected"):
                self._send_phase_goal()
                return None
            if st != "succeeded":
                return None
            if mode in (SupervisorMode.MONITORED_STOP, SupervisorMode.RELEASE):
                if t - self.since <= self.release_timeout:
                    return None
                self._deactivate()
            self.phase, self.since = Phase.RETREAT, t
            self._send_phase_goal()
            return "released"
        if self.phase == Phase.RETREAT:
            if st in ("succeeded", "failed", "rejected"):
                if st != "succeeded":
                    self.say(f"handover retreat {st}: {self.goal_reason}", "warning")
                self._deactivate()
                self.queue.pop(0)
                self._reset()
                return "done"
        return None

    def taken(self, t):
        """The human took the cube out of the closed gripper at the handover point (arm standing there, hand at the
        cube): open the gripper and go on like after a release. Only from MONITORED_STOP, or APPROACH once the
        supervisor already stopped the arm at the point. Returns True if it switched."""
        if self.phase not in (Phase.APPROACH, Phase.MONITORED_STOP) or self.goal is None:
            return False
        self.phase, self.since = Phase.RELEASE, t
        self.say(f"handover: tag {self.tag} taken from the closed gripper, opening it")
        self._send_phase_goal()
        return True

    def _deactivate(self):
        if self.goal is not None and self.goal.active:
            self.goal = HandoverGoal(goal_id=self.goal.goal_id, target=self.goal.target, locked=True, active=False,
                                     tag_id=self.goal.tag_id, side=self.goal.side, preview=self.goal.preview,
                                     ready=self.goal.ready)
            self.publish_goal(self.goal)

    def cancel(self, reason):
        """End the handover while the cube is still held. The request is dropped."""
        self.say(f"handover cancelled: {reason}", "warning")
        self._deactivate()
        if self.queue:
            self.queue.pop(0)
        self._reset()
        return ("cancel", reason)

    def abort(self, drop=True):
        """Stop everything (reset, scenario switch, the human took the cube). Clears the marker."""
        self._deactivate()
        if drop and self.queue and self.phase not in (Phase.IDLE, Phase.SELECT):
            self.queue.pop(0)
        self._reset()

    def clear(self):
        self.abort()
        self.queue.clear()
        self._reset()


def tool_target(pos, pitch, roll=0.0):
    return ToolTarget([round(float(v), 4) for v in pos], float(pitch), float(roll))
