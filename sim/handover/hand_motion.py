"""The sim operator hand: scripted or recorded palm motions, tracking loss, and the driver that moves the MuJoCo
hand (26 joint spheres plus the palm safety sphere) and gives the simulated Quest stream the true pose.

Motions return the true palm position in the base frame for a sim time t. They see the system only through the bus
(`safety`, `handover/goal`, `arm/state`, `arm/goal`, `task/state`, `objects`, `operator/command`) plus the true tool
position, like a person who watches the arm and the AR marker. They mark events (`request`, `reach_start`,
`reach_end`, `released`, ...) that tracking loss windows and the metrics refer to.
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from interfaces.config import load_handover_config, load_ssm_config
from interfaces.messages import (HAND_JOINTS, ArmGoal, ArmState, HandoverGoal, OperatorCommand, SafetyState, TaskState,
                                 Topic, decode)
from interfaces.transforms import Pose
from sim.hand import Grasper, HumanAgent, flat_hand, hand_state, min_jerk

TOOL_SITE = "gripperframe"


def yaw_quat(yaw):
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


class MinJerkMove:
    def __init__(self, t0, a, b, peak_speed=None, duration=None, min_duration=0.3):
        self.t0 = t0
        self.a = np.asarray(a, float)
        self.b = np.asarray(b, float)
        dist = float(np.linalg.norm(self.b - self.a))
        self.duration = max(duration if duration is not None else 1.875 * dist / peak_speed, min_duration)

    def at(self, t):
        return self.a + min_jerk((t - self.t0) / self.duration) * (self.b - self.a)

    def done(self, t):
        return t >= self.t0 + self.duration


class HandMotion:
    """Base: palm position over time. `waiting` is true while the person is idle because of the robot."""
    quat = None
    pinch = 0.0
    waiting = False

    def setup(self, driver):
        self.driver = driver

    def update(self, t, ctx):
        raise NotImplementedError

    def tracked(self, t):
        return True


class Still(HandMotion):
    def __init__(self, pos):
        self.pos = np.asarray(pos, float)

    def update(self, t, ctx):
        return self.pos


class HandoverReach(HandMotion):
    """Static handover from the human side: rest until the cube is ready, reach to the marker, hold, take the cube
    when the supervisor says release (or the gripper opens), pull back `hold_after_release` after the gripper opened.

    trigger: `monitored_stop` (the Quest shows "safe to reach in"), `arm_at_goal` (the arm stands at the marker,
    for supervisors without handover modes) or `proposed` (reach as soon as the marker appears, i.e. the person
    does not wait for the arm). The reach starts `reaction_time` after the trigger and ends `reach_offset` from
    the marker. reach_with `fingers` (default) puts the pinch point (between thumb and index tip) there, like a
    person grabbing the cube, so the fingertips are inside handover_radius and the palm stays back; `palm` puts the
    palm there (the hand passes through the cube, only for old comparisons)."""

    def __init__(self, rest, reaction_time=0.3, peak_speed=0.8, reach_offset=(0.02, 0.0, -0.01),
                 trigger="monitored_stop", hold_after_release=0.4, withdraw_speed=0.6, take_cube=True,
                 at_goal_tolerance=0.02, reach_with="fingers"):
        self.rest = np.asarray(rest, float)
        self.reaction_time = reaction_time
        self.peak_speed = peak_speed
        self.reach_offset = np.asarray(reach_offset, float)
        self.trigger = trigger
        self.hold_after_release = hold_after_release
        self.withdraw_speed = withdraw_speed
        self.take_cube = take_cube
        self.at_goal_tolerance = at_goal_tolerance
        if reach_with not in ("fingers", "palm"):
            raise ValueError(f"reach_with must be fingers or palm, not {reach_with!r}")
        self.reach_with = reach_with
        self.ssm = load_ssm_config()
        self.radius = load_handover_config().handover_radius
        self.state = "rest"
        self.pos = self.rest.copy()
        self.move = None
        self.go_at = None
        self.release_t = None
        self.cube = None

    def _triggered(self, ctx):
        goal = ctx.handover
        if goal is None or not goal.active:
            return False
        if self.trigger == "proposed":
            return True
        mode = ctx.safety.mode if ctx.safety is not None else None
        if self.trigger == "monitored_stop":
            return mode in ("monitored_stop", "release")
        arm = ctx.arm_state
        return (arm is not None and arm.status in ("idle", "stopped") and
                np.linalg.norm(ctx.tool_pos() - np.asarray(goal.target.pos)) < self.at_goal_tolerance)

    def _released(self, ctx):
        mode = ctx.safety.mode if ctx.safety is not None else None
        grip = ctx.arm_state.joints.get("gripper") if ctx.arm_state is not None else None
        return mode in ("retreat",) or (grip is not None and grip > self.ssm.gripper_open_threshold)

    def update(self, t, ctx):
        goal = ctx.handover
        self.waiting = self.state == "rest" and "request" in ctx.events and "released" not in ctx.events
        if self.state == "rest":
            if self._triggered(ctx):
                ctx.mark("trigger")
                self.state, self.go_at = "react", t + self.reaction_time
        elif self.state == "react" and t >= self.go_at:
            target = np.asarray(goal.target.pos, float) + self.reach_offset if goal is not None else self.rest
            if goal is not None and self.reach_with == "fingers":
                target = target - ctx.pinch_offset()
            self.move = MinJerkMove(t, self.pos, target, self.peak_speed)
            self.state = "reach"
            ctx.mark("reach_start")
        if self.state in ("reach", "hold"):
            if goal is not None and "fingers_in" not in ctx.events and np.linalg.norm(
                    self.pos + ctx.pinch_offset() - np.asarray(goal.target.pos, float)) <= self.radius:
                ctx.mark("fingers_in")
            if self.state == "reach" and self.move.done(t):
                self.state = "hold"
                ctx.mark("reach_end")
            mode = ctx.safety.mode if ctx.safety is not None else None
            if self.take_cube and self.cube is None and (mode == "release" or self._released(ctx)):
                self.cube = ctx.take_cube(self.pos)
            if self.release_t is None and self._released(ctx):
                self.release_t = t
                ctx.mark("released")
            cancelled = goal is None or not goal.active
            if (self.release_t is not None and t >= self.release_t + self.hold_after_release) or \
                    (cancelled and self.release_t is None):
                self.move = MinJerkMove(t, self.pos, self.rest, self.withdraw_speed)
                self.state = "withdraw"
                ctx.mark("withdraw_start")
        if self.move is not None and self.state in ("reach", "withdraw"):
            self.pos = self.move.at(t)
            if self.state == "withdraw" and self.move.done(t):
                self.state = "done"
                ctx.mark("withdraw_end")
        return self.pos


class ParallelPass(HandMotion):
    """Catch-up case: every time the arm starts a move (after the first `skip`), the hand passes alongside it,
    `offset` to the side, in the same direction and `speed_factor` times faster, from `behind` behind the arm's start
    to `behind` past its end, then waits `linger` and goes back to rest. It comes in from rest to the start of the
    pass in `lead_in` and catches up from there. Never on a collision course, so a velocity based supervisor should not stop
    the arm; a pure distance one does."""

    def __init__(self, rest, offset=(0.22, 0.0, 0.02), speed_factor=1.2, behind=0.06, skip=1, linger=0.5,
                 withdraw_speed=0.5, lead_in=0.5):
        self.rest = np.asarray(rest, float)
        self.offset = np.asarray(offset, float)
        self.speed_factor = speed_factor
        self.behind = behind
        self.skip = skip
        self.linger = linger
        self.withdraw_speed = withdraw_speed
        self.lead_in = lead_in
        self.pos = self.rest.copy()
        self.move = None
        self.pass_move = None
        self.goal_id = None
        self.seen = 0
        self.phase = "rest"
        self.linger_until = None

    def update(self, t, ctx):
        goal = ctx.arm_goal
        if goal is not None and goal.goal_id != self.goal_id and goal.target is not None and ctx.arm_moving():
            self.goal_id = goal.goal_id
            self.seen += 1
            start = ctx.tool_pos()
            end = np.asarray(goal.target.pos, float)
            length = float(np.linalg.norm(end - start))
            if self.seen > self.skip and length > 0.02:
                direction = (end - start) / length
                arm_time = 1.875 * length / max(goal.max_speed, 1e-3)
                a = start + self.offset - direction * self.behind
                b = end + self.offset + direction * self.behind
                duration = arm_time * float(np.linalg.norm(b - a)) / length / self.speed_factor
                self.move = MinJerkMove(t, self.pos, a, duration=self.lead_in)
                self.pass_move = MinJerkMove(t + self.lead_in, a, b, duration=max(duration - self.lead_in, 0.5))
                self.phase = "lead_in"
                ctx.mark("pass_start")
        if self.phase == "lead_in" and self.move.done(t):
            self.move, self.phase = self.pass_move, "pass"
        if self.phase == "pass" and self.move.done(t):
            self.phase, self.linger_until = "linger", t + self.linger
        elif self.phase == "linger" and t >= self.linger_until:
            self.move = MinJerkMove(t, self.pos, self.rest, self.withdraw_speed)
            self.phase = "withdraw"
        elif self.phase == "withdraw" and self.move.done(t):
            self.phase = "rest"
        if self.move is not None and self.phase in ("lead_in", "pass", "withdraw"):
            self.pos = self.move.at(t)
        return self.pos


class FollowArm(HandMotion):
    """Catch-up case with any task: the palm stays `offset` (base frame) from the true tool position and follows it
    `lag` seconds late, so it moves in parallel with every arm motion, trails while the arm accelerates and catches
    up when it slows down. It starts at that spot (no approach from a rest position), so the hand never heads at the
    arm: a velocity based supervisor should not stop the arm, a pure distance one does when the offset is inside S."""

    def __init__(self, offset=(0.36, 0.0, 0.02), lag=0.25, min_z=0.03):
        self.offset = np.asarray(offset, float)
        self.lag = float(lag)
        self.min_z = float(min_z)
        self.history = deque()
        self.pos = None

    def update(self, t, ctx):
        self.history.append((t, ctx.tool_pos().copy()))
        while len(self.history) > 1 and self.history[1][0] <= t - self.lag:
            self.history.popleft()
        p = self.history[0][1] + self.offset
        p[2] = max(p[2], self.min_z)
        self.pos = p
        return self.pos


class SuddenApproach(HandMotion):
    """At each time in `times`, the hand lunges from where it is towards the tool at `peak_speed`, stops
    `stop_short` before where the tool was when it started, holds, and pulls back to rest."""

    def __init__(self, rest, times=(5.0,), peak_speed=1.6, stop_short=0.05, hold=0.8, withdraw_speed=0.6):
        self.rest = np.asarray(rest, float)
        self.times = sorted(times)
        self.peak_speed = peak_speed
        self.stop_short = stop_short
        self.hold = hold
        self.withdraw_speed = withdraw_speed
        self.pos = self.rest.copy()
        self.move = None
        self.phase = "rest"
        self.next = 0
        self.hold_until = None

    def update(self, t, ctx):
        if self.phase == "rest" and self.next < len(self.times) and t >= self.times[self.next]:
            self.next += 1
            tool = ctx.tool_pos()
            d = tool - self.pos
            n = float(np.linalg.norm(d))
            target = tool - d / max(n, 1e-9) * self.stop_short
            self.move = MinJerkMove(t, self.pos, target, self.peak_speed)
            self.phase = "lunge"
            ctx.mark("lunge_start")
        elif self.phase == "lunge" and self.move.done(t):
            self.phase, self.hold_until = "hold", t + self.hold
            ctx.mark("lunge_end")
        elif self.phase == "hold" and t >= self.hold_until:
            self.move = MinJerkMove(t, self.pos, self.rest, self.withdraw_speed)
            self.phase = "withdraw"
        elif self.phase == "withdraw" and self.move.done(t):
            self.phase = "rest"
        if self.move is not None and self.phase in ("lunge", "withdraw"):
            self.pos = self.move.at(t)
        return self.pos


class AgentMotion(HandMotion):
    """The existing sim operator for sorting (sim.hand.HumanAgent): follows the human part of the plan and grasps
    cubes through the pinch Grasper."""

    def __init__(self, rest=(0.55, 0.12, 0.12), **agent):
        self.rest = rest
        self.agent_params = agent

    def setup(self, driver):
        super().setup(driver)
        self.agent = HumanAgent(driver.world, driver.side, driver.yaw, self.rest, **self.agent_params)
        self.grasper = Grasper(driver.world, driver.side)
        self.offset = flat_hand(driver.side)[0]
        self.quat = self.agent.rot.quat

    def update(self, t, ctx):
        bins = {tag: pos for tag, pos in ctx.object_pos.items() if tag in ctx.bin_tags}
        self.agent.step(t, ctx.task, ctx.object_pos, bins)
        self.pinch = self.agent.pinch
        wrist = self.agent.wrist()
        self.grasper.update(hand_state(self.driver.side, wrist, source="sim_truth", pinch=self.pinch))
        task = ctx.task
        pending = task is not None and any(o.owner == "human" and o.status == "pending" for o in task.objects)
        self.waiting = getattr(self.agent, "phase", "idle") == "idle" and not self.agent.path and pending
        return wrist * self.offset


class Replay(HandMotion):
    """A recorded Quest hand stream (sim.handover.recorder JSONL). Uses `position` (palm), or the palm joint for
    old recordings, on the recording's own timeline (`quest_stamp`, else `recv_stamp`). Recorded tracking loss
    is kept. `offset` shifts the whole path, `start` is the sim time the recording starts at."""

    def __init__(self, path, side="right", offset=(0.0, 0.0, 0.0), start=0.0, loop=False, rest=None):
        self.times, self.points, self.valid = load_recording(path, side)
        self.points = self.points + np.asarray(offset, float)
        self.start = start
        self.loop = loop
        self.rest = np.asarray(rest, float) if rest is not None else self.points[self.valid][0]

    def _index(self, t):
        rel = t - self.start
        span = self.times[-1]
        if self.loop and span > 0:
            rel = rel % span
        return rel

    def update(self, t, ctx):
        rel = self._index(t)
        if rel < 0:
            return self.rest
        ok = self.valid
        return np.array([np.interp(rel, self.times[ok], self.points[ok][:, k]) for k in range(3)])

    def tracked(self, t):
        rel = self._index(t)
        if rel < 0 or rel > self.times[-1]:
            return rel < 0
        i = int(np.searchsorted(self.times, rel, side="right")) - 1
        return bool(self.valid[max(i, 0)])


def load_recording(path, side="right"):
    times, points, valid = [], [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("topic", "hand") != "hand":
            continue
        msg = decode(rec["msg"])
        if msg.side != side:
            continue
        stamp = msg.quest_stamp if msg.quest_stamp is not None else (msg.recv_stamp or rec.get("t"))
        p = msg.position if msg.position is not None else (msg.joints[0] if msg.joints else None)
        ok = bool(msg.tracked and p is not None)
        times.append(float(stamp))
        points.append(p if ok else [np.nan] * 3)
        valid.append(ok)
    if not any(valid):
        raise ValueError(f"{path}: no tracked {side} hand samples")
    t = np.asarray(times) - times[0]
    order = np.argsort(t, kind="stable")
    return t[order], np.asarray(points, float)[order], np.asarray(valid)[order]


MOTIONS = {"still": Still, "handover_reach": HandoverReach, "parallel_pass": ParallelPass, "follow_arm": FollowArm,
           "sudden_approach": SuddenApproach, "agent": AgentMotion, "replay": Replay}


def make_motion(cfg):
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    return MOTIONS[kind](**cfg)


class TrackingModel:
    """When the Quest loses the hand or reports low confidence. Windows are absolute ([t0, t1] sim seconds),
    relative to a motion event ({after: reach_start, delay: 0.1, duration: 0.5}), or random ({rate: per second,
    duration: [min, max]})."""

    def __init__(self, cfg=None, seed=0):
        cfg = cfg or {}
        self.lost_cfg = cfg.get("lost", {}) or {}
        self.low_cfg = cfg.get("low_confidence", {}) or {}
        self.rng = np.random.default_rng(seed)
        self.random_windows = {}

    def _random(self, key, spec, t):
        windows = self.random_windows.setdefault(key, [])
        horizon = windows[-1][1] if windows else 0.0
        lo, hi = spec.get("duration", [0.2, 0.6])
        while horizon < t + 1.0:
            start = horizon + self.rng.exponential(1.0 / spec["rate"])
            windows.append((start, start + self.rng.uniform(lo, hi)))
            horizon = windows[-1][1]
        return any(a <= t < b for a, b in windows)

    def _active(self, key, spec, t, events):
        for a, b in spec.get("windows", []) or []:
            if a <= t < b:
                return True
        for e in spec.get("events", []) or []:
            t0 = events.get(e["after"])
            if t0 is not None and t0 + e.get("delay", 0.0) <= t < t0 + e.get("delay", 0.0) + e["duration"]:
                return True
        rnd = spec.get("random")
        return bool(rnd and rnd.get("rate", 0) > 0 and self._random(key, rnd, t))

    def lost(self, t, events):
        return self._active("lost", self.lost_cfg, t, events)

    def low_confidence(self, t, events):
        return self._active("low", self.low_cfg, t, events)


class SimHandDriver:
    """Moves the MuJoCo hand to the motion's palm each tick and keeps a short history of the true pose for the
    Quest stream and the metrics."""

    def __init__(self, harness, motion, side="right", yaw_deg=180.0, tracking=None, rate_hz=200.0, seed=0):
        self.h = harness
        self.world = harness.world
        self.motion = motion
        self.side = side
        self.yaw = np.radians(yaw_deg)
        self.quat = yaw_quat(self.yaw)
        self.tracking = TrackingModel(tracking, seed)
        self.offset = flat_hand(side)
        self.events = {}
        self.wait_log = []
        self.history = deque(maxlen=int(rate_hz * 5))
        self.sub = harness.subscriber([Topic.SAFETY, Topic.HANDOVER_GOAL, Topic.ARM_STATE, Topic.ARM_GOAL,
                                       Topic.TASK_STATE, Topic.OBJECTS, Topic.OPERATOR_COMMAND])
        self.safety = None
        self.handover = None
        self.arm_state = None
        self.arm_goal = None
        self.task = None
        self.object_pos = {}
        self.bin_tags = {b["tag_id"] for b in self.world.manifest["bins"]}
        self.held = None
        with harness.patched():
            motion.setup(self)
        self.palm = np.asarray(motion.update(harness.now, self), float)
        self._apply(harness.now)
        harness.every(rate_hz, self.tick, priority=1)

    def mark(self, name):
        self.events.setdefault(name, self.h.now)

    def tool_pos(self):
        return self.world.base_from_mujoco().transform_point(self.world.site_pose(TOOL_SITE).pos)

    def arm_moving(self):
        return self.arm_state is not None and self.arm_state.status in ("moving", "stopped")

    def _drain(self):
        for topic, msg in self.sub.drain():
            if topic == Topic.SAFETY and isinstance(msg, SafetyState):
                self.safety = msg
            elif topic == Topic.HANDOVER_GOAL and isinstance(msg, HandoverGoal):
                self.handover = msg
                if msg.active:
                    self.mark("proposed")
            elif topic == Topic.ARM_STATE and isinstance(msg, ArmState):
                self.arm_state = msg
            elif topic == Topic.ARM_GOAL and isinstance(msg, ArmGoal):
                self.arm_goal = msg
            elif topic == Topic.TASK_STATE and isinstance(msg, TaskState):
                self.task = msg
            elif topic == Topic.OBJECTS:
                for o in msg.objects:
                    self.object_pos[o.tag_id] = list(o.pose.pos)
            elif topic == Topic.OPERATOR_COMMAND and isinstance(msg, OperatorCommand):
                if msg.kind == "select_object":
                    self.mark("request")

    def take_cube(self, palm):
        """The person takes the cube out of the opened gripper (sim weld to the hand). Not while the jaws still pinch
        it; the motion retries every tick."""
        best, best_d = None, 0.08
        for c in self.world.manifest["cubes"]:
            d = float(np.linalg.norm(self.world.body_pose_base(c["name"]).pos - self.tool_pos()))
            if d < best_d:
                best, best_d = c["name"], d
        if best is None or self.world.gripper_holds(best):
            return None
        pose = self.world.body_pose_base(best)
        self.held = (best, pose.pos - np.asarray(palm, float), pose.quat)
        self.world.grasp(self.side, best, pose)
        return best

    def pinch_offset(self, quat=None):
        """Pinch point (middle of thumb and index tip) minus palm, in base, for the hand's orientation."""
        q = quat if quat is not None else (self.motion.quat if self.motion.quat is not None else self.quat)
        local = (self.offset[HAND_JOINTS.index("thumb_tip")] + self.offset[HAND_JOINTS.index("index_tip")]) / 2 \
            - self.offset[HAND_JOINTS.index("palm")]
        return Pose([0, 0, 0], q).rotation @ local

    def joints_for(self, palm, quat=None):
        q = quat if quat is not None else (self.motion.quat if self.motion.quat is not None else self.quat)
        rot = Pose([0, 0, 0], q)
        wrist = Pose(np.asarray(palm, float) - rot.rotation @ self.offset[0], q)
        return wrist * self.offset

    def _apply(self, t):
        joints = self.joints_for(self.palm)
        self.world.set_hand(self.side, joints)
        self.world.set_ssm_sphere(self.side, self.palm)
        if self.held is not None:
            name, off, quat = self.held
            self.world.move_grasp(self.side, Pose(self.palm + off, quat))
        self.history.append((t, self.palm.copy(), np.asarray(self.motion.quat if self.motion.quat is not None
                                                             else self.quat, float)))

    def tick(self):
        self._drain()
        t = self.h.now
        self.palm = np.asarray(self.motion.update(t, self), float)
        self._apply(t)
        self.wait_log.append((t, bool(self.motion.waiting)))

    def wait_time(self, start, end):
        total = 0.0
        for (t0, w), (t1, _) in zip(self.wait_log, self.wait_log[1:]):
            if w and t0 >= start and t1 <= end:
                total += t1 - t0
        return total

    def palm_at(self, t):
        hist = self.history
        if not hist or t >= hist[-1][0]:
            return hist[-1][1].copy()
        if t <= hist[0][0]:
            return hist[0][1].copy()
        times = [h[0] for h in hist]
        i = int(np.searchsorted(times, t))
        (t0, p0, _), (t1, p1, _) = hist[i - 1], hist[i]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return p0 + a * (p1 - p0)

    def joints_at(self, t):
        quat = self.history[-1][2] if self.history else None
        return self.joints_for(self.palm_at(t), quat)

    def tracked(self, t):
        return self.motion.tracked(t) and not self.tracking.lost(t, self.events)

    def confidence(self, t):
        return 0.0 if self.tracking.low_confidence(t, self.events) else 1.0

    @property
    def pinch(self):
        return self.motion.pinch
