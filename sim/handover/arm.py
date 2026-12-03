"""Simulated stopping behavior of the arm, on top of the real controller.

`SimArmController` is `controls.node.ArmController` unchanged except for two things the MuJoCo servos alone don't
give:

- command latency: joint commands reach the motors `command_latency` seconds after the controller sends them
  (`LatentRobot`, a delay line pumped every physics step);
- stopping time: the speed scale the controller applies follows the supervisor's scale with a rate limit, falling
  from 1 to 0 in `stopping_time` and rising from 0 to 1 in `resume_time`. The controller time-warps the planned
  path by that scale, so a stop from full speed is a constant deceleration along the path and covers
  v * stopping_time / 2, the S_s term of the ISO formula.

Planning runs inline here (`plan_in_thread` false): the lockstep harness freezes the sim clock while a node steps,
so a plan costs no sim time and the runs stay deterministic. The real controller plans in a worker thread.

Defaults come from the `ssm:` placeholders in config/supervisor.yaml, so the sim follows them when Beatrice's
measurements replace them.
"""
import time
from collections import deque

from controls.node import ArmController
from interfaces.config import load_ssm_config


class LatentRobot:
    """Wraps a robot and delays `send_action` by `latency` seconds. `pump()` applies every command that is due."""

    def __init__(self, robot, latency):
        self.robot = robot
        self.latency = float(latency)
        self.pending = deque()

    def send_action(self, action):
        if self.latency <= 0:
            return self.robot.send_action(action)
        self.pending.append((time.time() + self.latency, dict(action)))
        return action

    def pump(self):
        now = time.time()
        due = None
        while self.pending and self.pending[0][0] <= now + 1e-9:
            due = self.pending.popleft()[1]
        if due is not None:
            self.robot.send_action(due)

    def __getattr__(self, name):
        return getattr(self.robot, name)


class SimArmController(ArmController):
    name = "controls"

    def setup(self):
        self.params.setdefault("plan_in_thread", False)
        super().setup()
        p = self.params
        ssm = load_ssm_config()
        self.command_latency = float(p.get("command_latency") if p.get("command_latency") is not None
                                     else ssm.command_latency)
        self.stopping_time = float(p.get("stopping_time") if p.get("stopping_time") is not None else ssm.stopping_time)
        self.resume_time = float(p.get("resume_time") if p.get("resume_time") is not None else self.stopping_time)
        self.robot = LatentRobot(self.robot, self.command_latency)
        self.applied_scale = 0.0
        self.ramp_time = time.perf_counter()
        self.log.info(f"sim arm: command latency {self.command_latency * 1000:.0f} ms, stopping time "
                      f"{self.stopping_time * 1000:.0f} ms, resume time {self.resume_time * 1000:.0f} ms")

    def _update_safety(self, now):
        super()._update_safety(now)
        dt = max(now - self.ramp_time, 0.0)
        self.ramp_time = now
        target = self.speed_scale
        down = dt / self.stopping_time if self.stopping_time > 0 else float("inf")
        up = dt / self.resume_time if self.resume_time > 0 else float("inf")
        self.applied_scale = min(max(target, self.applied_scale - down), self.applied_scale + up)
        self.speed_scale = self.applied_scale
