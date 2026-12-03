"""Test doubles for the sim tests, standing in for nodes other tasks own.

`ModeSupervisor` is NOT the Task 3 supervisor: the fixed S zones of supervisor/node.py measured from the palm sphere
(ssm.hand_radius) instead of the finger joints, plus the bare handover mode table from docs/interfaces.md (release on
a thumb or index tip within handover_radius for release_dwell, no tug), just
enough to drive the static handover end to end in sim until the real one is merged. `ScriptedSafety` publishes a fixed safety decision (full speed, then a stop at `stop_at`).
"""
import time

import numpy as np

from interfaces.config import load_handover_config, load_ssm_config
from interfaces.messages import (HAND_JOINTS, ArmGoal, ArmState, HandoverGoal, HandSample, SafetyState,
                                 SupervisorMode, Topic)
from interfaces.node import Node
from supervisor.node import SafetySupervisor

M = SupervisorMode
TIPS = [HAND_JOINTS.index("thumb_tip"), HAND_JOINTS.index("index_tip")]


class ModeSupervisor(SafetySupervisor):
    subscribe = [Topic.ARM_GOAL, Topic.ARM_STATE, Topic.HAND, Topic.HANDOVER_GOAL]

    def setup(self):
        super().setup()
        self.ssm = load_ssm_config()
        self.ho = load_handover_config()
        self.mode = M.NORMAL
        self.goal = None
        self.palm = None
        self.palm_seen = None
        self.prev = None
        self.joint_speed = None
        self.still_since = None
        self.near_since = None
        self.slow = self.S + self.slow_buffer

    def _set(self, mode):
        if mode != self.mode:
            self.log.info(f"mode {self.mode.value} -> {mode.value}")
            self.mode = mode
            self.still_since = self.near_since = None

    def step(self):
        now = time.time()
        for topic, msg in self.sub.drain():
            if topic == Topic.ARM_GOAL and isinstance(msg, ArmGoal):
                if self.mode in (M.MONITORED_STOP, M.RELEASE) and msg.kind != "gripper":
                    continue
                self.publish(Topic.ARM_COMMAND, msg)
            elif topic == Topic.ARM_STATE and isinstance(msg, ArmState):
                q = np.array([msg.joints[j] for j in self.arm_joints], float)
                if self.prev is not None and now > self.prev[1]:
                    self.joint_speed = float(np.abs(q - self.prev[0]).max() / (now - self.prev[1]))
                self.prev = (q, now)
                self.arm_state, self.arm_time = msg, now
            elif topic == Topic.HAND and isinstance(msg, HandSample):
                if msg.tracked and msg.joints:
                    self.hands[msg.side] = (np.asarray(msg.joints, float), now)
                    self.palm = np.asarray(msg.position if msg.position is not None else msg.joints[0], float)
                    self.tips = np.asarray(msg.joints, float)[TIPS]
                    self.palm_seen = (self.palm, now)
                else:
                    self.palm = None
            elif topic == Topic.HANDOVER_GOAL and isinstance(msg, HandoverGoal):
                self.goal = msg if msg.active else None
                if not msg.active:
                    self._set(M.NORMAL)
        self._modes(now)
        if self.mode in (M.MONITORED_STOP, M.RELEASE):
            self.publish(Topic.SAFETY, SafetyState(speed_scale=1.0, zone="handover", mode=self.mode.value,
                                                   reason="handover"))
            return
        self.publish_distance_decision(now)

    def _modes(self, now):
        g, arm = self.goal, self.arm_state
        if self.mode == M.NORMAL and g is not None:
            self._set(M.HANDOVER_APPROACH)
        elif self.mode == M.HANDOVER_APPROACH and arm is not None and arm.tool is not None:
            at = np.linalg.norm(np.asarray(arm.tool.pos) - np.asarray(g.target.pos)) < self.ssm.handover_position_tolerance
            still = self.joint_speed is not None and self.joint_speed < self.ssm.standstill_joint_speed
            self.still_since = (self.still_since or now) if at and still else None
            if self.still_since is not None and now - self.still_since >= self.ssm.standstill_time:
                self._set(M.MONITORED_STOP)
        elif self.mode == M.MONITORED_STOP:
            near = self.palm is not None and float(np.linalg.norm(
                self.tips - np.asarray(g.target.pos), axis=1).min()) < self.ho.handover_radius
            self.near_since = (self.near_since or now) if near else None
            if self.near_since is not None and now - self.near_since >= self.ho.release_dwell:
                self._set(M.RELEASE)
        elif self.mode == M.RELEASE and arm is not None and arm.joints.get("gripper", 0) > self.ssm.gripper_open_threshold:
            self._set(M.RETREAT)

    def publish_distance_decision(self, now):
        dist, raw = None, None
        if self.arm_state is None or now - self.arm_time > self.arm_max_age:
            scale, zone = 0.0, "stop"
        elif self.palm_seen is None:
            scale, zone = 1.0, "clear"
        else:
            palm, seen = self.palm_seen
            arm = self.arm_points(self.arm_state.joints)
            raw = float(np.linalg.norm(arm - palm, axis=1).min()) - self.ssm.hand_radius - self.cfg["link_radius"]
            dist = raw - self.hand_speed * (now - seen)
            if dist < self.S or (self.stopped and dist < self.S + self.hysteresis):
                scale, zone = 0.0, "stop"
            elif dist < self.slow:
                scale, zone = (dist - self.S) / (self.slow - self.S), "slow"
            else:
                scale, zone = 1.0, "clear"
        self.stopped = zone == "stop"
        self.publish(Topic.SAFETY, SafetyState(speed_scale=float(np.clip(scale, 0, 1)), stop=zone == "stop",
                                               zone=zone, mode=self.mode.value, min_distance=dist,
                                               raw_distance=raw))


class ScriptedSafety(Node):
    """Forwards goals, publishes full speed, and a stop from `stop_at` (sim seconds after setup) on."""
    name = "supervisor"
    rate_hz = 30.0
    subscribe = [Topic.ARM_GOAL]

    def setup(self):
        self.t0 = time.time()
        self.stop_at = self.params.get("stop_at", float("inf"))

    def step(self):
        for _, msg in self.sub.drain():
            self.publish(Topic.ARM_COMMAND, msg)
        stop = time.time() - self.t0 >= self.stop_at
        self.publish(Topic.SAFETY, SafetyState(speed_scale=0.0 if stop else 1.0, stop=stop,
                                               zone="stop" if stop else "clear"))
