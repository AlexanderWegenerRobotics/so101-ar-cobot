"""Stand-ins for the task side, so the sim loop runs before Task 5 lands. Replace them in config/sim_handover.yaml
with the real task node once it handles the HANDOVER scenario; nothing else in the harness depends on them.

`HandoverStandIn`: on `select_object` (pointing): pick the cube, place the handover point once from the hand
(Kalman `hand/state` predicted by `predict_horizon` if available, else the newest raw palm), publish it as a locked
`HandoverGoal`, move there with a normal `arm/goal`, open the gripper when the supervisor reports `release`, retreat
(up by `retreat_lift`, then home) and clear the goal. It follows the supervisor modes from docs/interfaces.md and
does not decide anything about safety itself; with a supervisor that has no handover modes it waits at the
handover point until `timeout`.

`GoalLoop`: drives the arm back and forth between poses, for the catch-up and sudden approach cases.
"""
import math
import time

import numpy as np

from interfaces.config import load_handover_config
from interfaces.messages import (ArmGoal, HandoverGoal, HandSample, HandState, OperatorCommand, SafetyState, Topic,
                                 ToolTarget)
from interfaces.node import Node
from task.node import GRIPPER_CLOSED, GRIPPER_OPEN, cube_grasp

DONE = ("succeeded", "failed", "rejected", "preempted")


def handover_point(palm, cfg):
    """Handover point `standoff` from the palm towards the robot base (horizontally), clamped into the reachable
    region."""
    palm = np.asarray(palm, float)
    toward = -palm[:2]
    n = float(np.linalg.norm(toward))
    p = palm.copy()
    if n > 1e-6:
        p[:2] += toward / n * cfg.standoff
    return cfg.reachable_region.clamp(p.tolist())


class HandoverStandIn(Node):
    name = "task"
    rate_hz = 20.0
    subscribe = [Topic.OPERATOR_COMMAND, Topic.OBJECTS, Topic.ARM_STATUS, Topic.ARM_STATE, Topic.SAFETY,
                 Topic.HAND, Topic.HAND_STATE]

    def setup(self):
        from controls.kinematics import SO101Kinematics
        from hardware import load_robot_config
        p = self.params
        self.cfg = load_handover_config(p.get("handover"))
        self.speed = p.get("speed", 0.25)
        self.approach = p.get("approach", 0.06)
        self.lift = p.get("lift", 0.10)
        self.timeout = p.get("timeout", 20.0)
        kin = SO101Kinematics(load_robot_config().get("sim", {}).get("joint_map", {}))
        self.pan_axis = kin.pan_axis[:2].copy()
        self.objects = {}
        self.hand = None
        self.hand_state = None
        self.safety = None
        self.arm_state = None
        self.step_name = "idle"
        self.step_since = time.time()
        self.goal_id = None
        self.goal_status = None
        self.tag = None
        self.handover = None
        self.ids = 0
        self.result = None

    def _goal(self, kind, target=None, gripper=None, speed=None):
        self.ids += 1
        self.goal_id = f"handover-{self.ids}"
        self.goal_status = None
        self.publish(Topic.ARM_GOAL, ArmGoal(self.goal_id, kind, target=target, gripper=gripper,
                                             max_speed=speed or self.speed, source="task"))

    def _to(self, step):
        self.log.info(f"handover: {self.step_name} -> {step}")
        self.step_name, self.step_since = step, time.time()

    def _palm(self):
        hs = self.hand_state
        if hs is not None and hs.valid and hs.position is not None:
            p = np.asarray(hs.position, float)
            if hs.velocity is not None:
                p = p + np.asarray(hs.velocity, float) * self.cfg.predict_horizon
            return p
        h = self.hand
        if h is not None and h.tracked:
            return np.asarray(h.position if h.position is not None else h.joints[0], float)
        return None

    def _publish_handover(self, active):
        self.handover.active = active
        self.handover.stamp = time.time()
        self.publish(Topic.HANDOVER_GOAL, self.handover)

    def _finish(self, result):
        if self.handover is not None and self.handover.active:
            self._publish_handover(False)
        self.result = result
        self.log.info(f"handover {result}")
        self._goal("home")
        self._to("homing")

    def step(self):
        for topic, msg in self.sub.drain():
            if topic == Topic.OBJECTS:
                for o in msg.objects:
                    self.objects[o.tag_id] = o
            elif topic == Topic.ARM_STATUS and msg.goal_id == self.goal_id:
                self.goal_status = msg.status
            elif topic == Topic.ARM_STATE:
                self.arm_state = msg
            elif topic == Topic.SAFETY and isinstance(msg, SafetyState):
                self.safety = msg
            elif topic == Topic.HAND and isinstance(msg, HandSample):
                self.hand = msg
            elif topic == Topic.HAND_STATE and isinstance(msg, HandState):
                self.hand_state = msg
            elif topic == Topic.OPERATOR_COMMAND and isinstance(msg, OperatorCommand):
                if msg.kind == "select_object" and self.step_name == "idle" and msg.tag_id in self.objects:
                    self.tag = msg.tag_id
                    self._start_pick()
                elif msg.kind == "cancel" and self.step_name not in ("idle", "homing"):
                    self._goal("stop")
                    self._finish("cancelled")
        mode = self.safety.mode if self.safety is not None else None
        st = self.goal_status
        s = self.step_name
        if s in ("idle", "done"):
            return
        if st in ("failed", "rejected") and s != "homing":
            self._finish(f"failed in {s}: {st}")
            return
        if s not in ("homing",) and time.time() - self.step_since > self.timeout:
            self._finish(f"timeout in {s}")
            return
        if s == "approach" and st == "succeeded":
            self._goal("pose", ToolTarget(self.grasp_pos.tolist(), -math.pi / 2, self.roll), speed=self.speed / 2)
            self._to("descend")
        elif s == "descend" and st == "succeeded":
            self._goal("gripper", gripper=GRIPPER_CLOSED)
            self._to("close")
        elif s == "close" and st == "succeeded":
            self._goal("pose", ToolTarget((self.grasp_pos + [0, 0, self.lift]).tolist(), -math.pi / 2, self.roll))
            self._to("lift")
        elif s == "lift" and st == "succeeded":
            palm = self._palm()
            if palm is None:
                return
            target = ToolTarget(handover_point(palm, self.cfg), self.cfg.pitch, 0.0)
            self.handover = HandoverGoal(f"handover-{self.tag}-{self.ids}", target, locked=True, active=True,
                                         tag_id=self.tag, side=self.hand.side if self.hand else None)
            self._publish_handover(True)
            self._goal("pose", target)
            self._to("approach_handover")
        elif s == "approach_handover" and st == "succeeded":
            self._to("wait_release")
        elif s == "wait_release" and mode == "release":
            self._goal("gripper", gripper=GRIPPER_OPEN)
            self._to("release")
        elif s == "release" and st == "succeeded" and mode != "release":
            tool = np.asarray(self.arm_state.tool.pos, float)
            self._goal("pose", ToolTarget((tool + [0, 0, self.cfg.retreat_lift]).tolist(), self.cfg.pitch, 0.0))
            self._to("retreat")
        elif s == "retreat" and st in DONE:
            self._finish("completed")
        elif s == "homing" and st in DONE:
            self._to("done")

    def _start_pick(self):
        o = self.objects[self.tag]
        self.grasp_pos = np.asarray(o.pose.pos, float)
        self.roll, _ = cube_grasp(self.grasp_pos, o.pose.quat, self.pan_axis)
        self.result = None
        self._goal("pose", ToolTarget((self.grasp_pos + [0, 0, self.approach]).tolist(), -math.pi / 2, self.roll),
                   GRIPPER_OPEN)
        self._to("approach")


class GoalLoop(Node):
    """Moves the tool between `poses` ([x, y, z] or [x, y, z, pitch]) at `speed`, waiting `dwell` at each."""
    name = "task"
    rate_hz = 20.0
    subscribe = [Topic.ARM_STATUS]

    def setup(self):
        p = self.params
        self.poses = p.get("poses", [[0.22, -0.15, 0.12], [0.22, 0.15, 0.12]])
        self.speed = p.get("speed", 0.2)
        self.dwell = p.get("dwell", 1.0)
        self.start = p.get("start", 1.0)
        self.t0 = time.time()
        self.index = 0
        self.goal_id = None
        self.next_at = self.t0 + self.start
        self.ids = 0

    def step(self):
        for _, msg in self.sub.drain():
            if msg.goal_id == self.goal_id and msg.status in DONE:
                self.goal_id = None
                self.next_at = time.time() + self.dwell
        if self.goal_id is None and time.time() >= self.next_at:
            pose = self.poses[self.index % len(self.poses)]
            self.index += 1
            self.ids += 1
            self.goal_id = f"loop-{self.ids}"
            pitch = pose[3] if len(pose) > 3 else -math.pi / 2
            self.publish(Topic.ARM_GOAL, ArmGoal(self.goal_id, "pose", ToolTarget(list(pose[:3]), pitch, 0.0),
                                                 max_speed=self.speed, source="task"))
            self.next_at = float("inf")
