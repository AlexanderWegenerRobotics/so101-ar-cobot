"""Task node: shares the sorting between robot and human, runs the robot's part, tells the headset the plan.

- Tracks every cube from `objects`: pending, robot_active, human_active (lifted by the human), done (in its bin).
- Plans with task/allocator.py (who does which cube, in which order) and replans on every event: a cube done, the
  human taking a cube, a cube moved, a robot failure, an operator command, a mode or alpha change.
- Executes the robot's next cube as a step machine over arm/goal (approach, descend, close, check grasp, carry to a
  free spot in the bin, release, check). Grasp is monitored while carrying; failures retry up to max_failures,
  then the cube goes to the human with reason robot_failed.
- Publishes task/state at 5 Hz and on change: owner, order, why, robot feasibility, status per cube.

Scenarios: `sorting` (above) and `handover`. In handover the robot does nothing on its own: pointing at a cube
(select_object) means "bring me this one". The robot picks it with the same steps, then task/handover.py takes over:
handover point computed once from the predicted hand and locked, published as handover/goal, approach, monitored
stop, release, retreat, all following the supervisor's mode. task/metrics.py logs both scenarios the same way.

Scenario `stacking` (task/stacking.py): the cubes lie in the robot's workspace, the human builds a pyramid in the
stacking zone out of the robot's reach, so the robot hands over every cube. Nobody points: the node keeps one request
queued at a time, the next cube chosen by an exact search over the order of the remaining cubes (robot time), and
runs it through the same handover flow. The next pick starts right after the retreat. A handed over cube counts as
placed once it is in the stacking zone, out of the workspace or unseen for `gone_time`; a cube that leaves the
workspace without a handover counts as human_took, a cancelled handover puts the cube into its bin (dropped). The
handover goal carries `preview` and the get-ready spot `ready` (config/stacking.yaml).

Operator commands (operator/command): start, pause, set_mode (auto, paused, teleop), set_scenario (mode sorting /
handover / stacking), assign (tag_id, owner robot / human / null to clear), select_object (tag_id: robot does it next, or in
handover brings it; in sorting the cube is also locked to the robot, so the planner never gives it back to the human,
unless the robot can't do it, e.g. after max_failures), cancel (clear all operator assignments and waiting requests),
set_alpha (value), replan.
See task/README.md.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from interfaces.config import load_handover_config, load_stacking_config
from interfaces.messages import (ArmGoal, ObjectTask, OperatorCommand, TaskState, TeleopTarget, Topic, ToolTarget)
from interfaces.node import Node
from interfaces.transforms import quat_to_matrix
from task.allocator import HUMAN, ROBOT, Agent, Allocator, AllocatorConfig, Job
from task.handover import HOLD_REASONS, HandoverMachine, Phase, handover_point, predict_hand, tool_target
from task.metrics import RunMetrics
from task.trials import TrialLog
from task.objects import DEFAULT_MANIFEST, ROOT, load_objects, target_bin
from task.stacking import ExitWatch, Pyramid, best_order, pyramid_slots, ready_point, retreat_end

GRIPPER_OPEN = 60.0
GRIPPER_CLOSED = 0.0
SORTING = "sorting"
HANDOVER = "handover"
STACKING = "stacking"
SCENARIOS = (SORTING, HANDOVER, STACKING)
HANDOVER_FLOW = (HANDOVER, STACKING)
MOVING_TOWARD = 0.2


def cube_grasp(pos, quat, pan_axis):
    """Roll that lines the jaws up with the cube faces, and how far the cube is tilted (deg)."""
    R = quat_to_matrix(quat)
    up = int(np.argmax(np.abs(R[2])))
    tilt = math.degrees(math.acos(min(1.0, abs(R[2, up]))))
    side = R[:, (up + 1) % 3]
    r = math.atan2(pos[1] - pan_axis[1], pos[0] - pan_axis[0]) - math.atan2(side[1], side[0])
    return (r + math.pi / 4) % (math.pi / 2) - math.pi / 4, tilt


def jaw_direction(pos, roll, pan_axis):
    """Unit vector (x, y) the moving jaw opens toward at grasp roll `roll` (from cube_grasp): sideways to the arm at
    roll 0, turned by the roll. Taken from the commanded roll, so it is the same cube face the jaws line up with."""
    angle = math.atan2(pos[1] - pan_axis[1], pos[0] - pan_axis[0]) + math.pi / 2 - roll
    return np.array([math.cos(angle), math.sin(angle)])


class CubeTrack:
    def __init__(self, cube, bin_):
        self.cube = cube
        self.bin = bin_
        self.status = "pending"
        self.pos = None
        self.quat = None
        self.planned_pos = None
        self.failures = 0
        self.lock = None
        self.robot_first = False
        self.reach = None
        self.reach_pos = None
        self.in_bin_raw = False
        self.in_bin_since = 0.0
        self.last_move = 0.0
        self.handed = False
        self.last_seen = None
        self.far_since = None
        self.outcome = None
        self.exit = None


class RobotJob:
    STEPS = ["approach", "descend", "close", "check_grasp", "carry", "release", "leave", "check_place"]

    def __init__(self, tag, start_time, estimate):
        self.tag = tag
        self.step = "approach"
        self.goal_id = None
        self.goal_status = None
        self.step_started = time.time()
        self.started = start_time
        self.estimate = estimate
        self.roll = 0.0
        self.grasp_pos = None
        self.drop_pos = None
        self.released = None   # when the gripper started opening over the bin
        self.goal_reason = ""
        self.handed = False
        self.asked_hand = False

    @property
    def holding(self):
        return self.step in ("check_grasp", "carry", "release") or (self.step == "handover" and not self.handed)


class TaskManager(Node):
    name = "task"
    rate_hz = 20.0
    subscribe = [Topic.OBJECTS, Topic.ARM_STATUS, Topic.ARM_STATE, Topic.OPERATOR_COMMAND, Topic.OPERATOR_TELEOP,
                 Topic.HAND, Topic.HAND_STATE, Topic.SAFETY]

    def setup(self):
        from controls.kinematics import SO101Kinematics
        from controls.planner import Planner
        from hardware import load_robot_config
        p = self.params
        cfg = load_robot_config()
        self.kin = SO101Kinematics(cfg.get("sim", {}).get("joint_map", {}))
        self.planner = Planner(self.kin)
        self.home_q = np.array(cfg["home_qpos"][:5], float)
        self.pan_axis = self.kin.pan_axis[:2].copy()
        self.speed = p.get("speed", 0.25)
        self.approach = p.get("approach", 0.06)
        self.grasp_shift = p.get("grasp_shift", 0.0)   # m, grasp point toward the opening jaw (negative: fixed jaw)
        self.grasp_offset = p.get("grasp_offset", 0.0)   # m, tool z relative to the cube center (negative = lower)
        self.grasp_open = p.get("grasp_open", GRIPPER_OPEN)   # gripper opening (0 closed, 100 open) on the way down
        self.allocator = Allocator(AllocatorConfig(alpha=p.get("alpha", 0.5),
                                                   w_interference=p.get("w_interference", 1.0),
                                                   robot_speed=self.speed,
                                                   robot_pick_time=1.875 * self.approach / (self.speed / 2) + 0.9,
                                                   robot_place_time=0.9,
                                                   robot_pan_axis=tuple(self.pan_axis)))
        self.drop_z = p.get("drop_z", 0.09)
        self.slot = p.get("bin_slot", 0.025)
        self.bin_half_size = p.get("bin_half_size", 0.055)   # m, a cube this close to the bin tag in x and y is in it
        self.max_failures = p.get("max_failures", 3)
        self.max_tilt = p.get("max_tilt_deg", 15.0)
        self.gripper_empty = p.get("gripper_empty", 6.0)
        self.lost_distance = p.get("lost_distance", 0.05)
        self.moved_threshold = p.get("moved_threshold", 0.02)
        self.settle_time = p.get("settle_time", 0.3)
        self.place_timeout = p.get("place_timeout", 3.0)   # s, wait this long for a sighting after the release
        # real overhead camera: after the release the arm goes home before the bin check, it hides the bin from above
        self.leave_after_release = p.get("leave_after_release", False)
        # real arm: home before the first cube, as a joint move (it may start limp, folded on the table, where the
        # straight lift that starts every pose goal is out of reach); later jobs wait while it is on its way home
        self.home_first = p.get("home_first", False)
        self.went_home = False
        self.human_rest = np.array(p.get("human_rest", [0.55, 0.0, 0.12]))
        self.mode = "auto" if p.get("autostart", False) else "paused"
        self.min_reach, self.max_reach = self._grasp_ring()
        # manifest: object list (path from the repo root), e.g. config/real_objects.json; default the sim's
        manifest = ROOT / p["manifest"] if "manifest" in p else DEFAULT_MANIFEST
        cubes, bins = load_objects(manifest) if "manifest" in p else load_objects()
        self.bins = bins
        self.tracks = {t: CubeTrack(c, target_bin(c, bins)) for t, c in cubes.items()}
        self.bin_pos = {}
        if p.get("nominal_bins", False):
            # real table without bins (or bin tags out of view): the task needs bin positions to plan at all, so
            # take them from the scene manifest; a bin tag the camera does see still overrides its entry
            for b in json.loads(Path(manifest).read_text())["bins"]:
                self.bin_pos[b["tag_id"]] = np.asarray(b["pos"], float)
        self.objects = {}
        self.arm_state = None
        self.hand = {}
        self.plan = None
        self.job = None
        self.dirty = "start"
        self.message = "press Start" if self.mode == "paused" else ""
        self.last_publish = 0.0
        self.changed = True
        self._ids = 0
        self.teleop_id = None
        self.reset_goal = None
        self.reset_world_at = None
        self.human_next = None
        self.at_home = True
        self.home_goal = None
        self.layout_seed = None
        self.idle_since = None
        self.idle_home_delay = p.get("idle_home_delay", 1.0)
        self.trials = TrialLog(self.log, self.allocator.cfg.alpha)
        self.trial_pending = True
        self.scenario = p.get("scenario", SORTING)
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.scenario!r}, use one of {SCENARIOS}")
        self.handover_cfg = load_handover_config(p.get("handover"))
        self.hand_wait = p.get("hand_wait", 3.0)
        self.hand_max_age = p.get("hand_max_age", 0.5)
        self.hand_state = {}
        self.hand_near_at = None
        self.safety_mode = "normal"
        self.sent = {}
        self.held = {}
        self.handover = HandoverMachine(self._goal, lambda g: self.publish(Topic.HANDOVER_GOAL, g), self._say,
                                        speed=p.get("handover_speed", 0.15), propose_time=p.get("propose_time", 0.0),
                                        release_timeout=p.get("release_timeout", 20.0),
                                        gripper_open=p.get("handover_gripper_open", 90.0))
        self.metrics = RunMetrics(self.log, p.get("metrics_dir"))
        self._setup_stacking(p)
        self.log.info(f"task manager up, scenario {self.scenario}, mode {self.mode}, alpha {self.allocator.cfg.alpha}")

    def _setup_stacking(self, p):
        cfg = self.stacking_cfg = load_stacking_config(p.get("stacking"))
        sizes = [tr.cube.size for tr in self.tracks.values()]
        self.cube_size = max(sizes) if sizes else 0.03
        self.pyramid = Pyramid(pyramid_slots(cfg.layers, self.cube_size, cfg.slot_gap, cfg.origin, cfg.yaw_deg))
        self.workspace_reach = self._reach_radius()
        self.stack_order = ()
        self.stack_override = None
        self.last_handover_point = None
        self.stack_finished = False
        for tr in self.tracks.values():
            tr.exit = ExitWatch(cfg.gone_time)

    @staticmethod
    def _reach_radius():
        """Outer radius of the arm's reach low over the table (config/workspace.json, zone reach)."""
        try:
            from hardware.workspace import load_or_compute
            return next(z for z in load_or_compute()["zones"] if z["name"] == "reach")["max_reach"]
        except Exception:
            return 0.44

    @property
    def handover_flow(self):
        return self.scenario in HANDOVER_FLOW

    @staticmethod
    def _grasp_ring():
        """Quick radial bounds (from the pan axis) before the exact IK check, from config/workspace.json."""
        try:
            from hardware.workspace import load_or_compute
            z = next(z for z in load_or_compute()["zones"] if z["name"] == "grasp")
            return z["min_reach"] - 0.02, z["max_reach"] + 0.03
        except Exception:
            return 0.05, 0.40

    # ----- bus helpers

    def _goal(self, kind, target=None, gripper=None, speed=None):
        self._ids += 1
        gid = f"task-{self._ids}"
        goal = ArmGoal(gid, kind, target=target, gripper=gripper, max_speed=speed or self.speed, source="task")
        self.sent[gid] = goal
        while len(self.sent) > 32:
            self.sent.pop(next(iter(self.sent)))
        if kind == "stop":
            self.held.clear()
        self.publish(Topic.ARM_GOAL, goal)
        return gid

    def _on_hold(self, msg):
        """The supervisor held an arm goal because it is in monitored_stop / release (only stop and opening the
        gripper pass there). Not a failure: the approach goal counts as arrived (the machine handles that), any other
        goal is sent again, with the same id, once the supervisor has left those modes. A later stop drops it."""
        if msg.goal_id == self.handover.goal_id and self.handover.phase == Phase.APPROACH:
            self.handover.on_status(msg.goal_id, msg.status, msg.reason)
            return
        goal = self.sent.get(msg.goal_id)
        if goal is not None:
            self.held[msg.goal_id] = goal
            self.log.info(f"goal {msg.goal_id} ({goal.kind}) held by the supervisor in {msg.reason}, resending later")

    def _resend_held(self):
        if not self.held or self.safety_mode in HOLD_REASONS:
            return
        held, self.held = self.held, {}
        for goal in held.values():
            self.publish(Topic.ARM_GOAL, goal)

    def _say(self, text, level="info"):
        self.message = text
        getattr(self.log, level)(text)
        self.changed = True

    # ----- perception

    def _update_objects(self, msg):
        now = time.time()
        for o in msg.objects:
            self.objects[o.tag_id] = o
            if o.tag_id in self.tracks:
                self.tracks[o.tag_id].last_seen = o.stamp
            if o.tag_id in self.bins:
                self.bin_pos[o.tag_id] = np.asarray(o.pose.pos, float)
        for tag, tr in self.tracks.items():
            o = self.objects.get(tag)
            if o is None or tr.handed:
                continue
            new_pos = np.asarray(o.pose.pos, float)
            first_sighting = tr.pos is None
            if first_sighting or np.linalg.norm(new_pos - tr.pos) > 0.002:
                tr.last_move = time.time()
            tr.pos, tr.quat = new_pos, o.pose.quat
            if first_sighting:
                self._event(f"tag {tag} seen")   # a plan made before the camera saw it must include it
            robot_has_it = self.job is not None and self.job.tag == tag and self.job.holding
            now = time.time()
            raw = self._in_bin(tag, tr.bin.tag_id) and tr.pos[2] < 0.06 and not robot_has_it
            if raw != tr.in_bin_raw:
                tr.in_bin_raw, tr.in_bin_since = raw, now
            settled = now - tr.in_bin_since >= self.settle_time
            in_bin = raw if settled else tr.status == "done"
            if in_bin and not robot_has_it:
                if tr.status != "done":
                    who = "human" if tr.status == "human_active" else "robot" if \
                        (self.job is not None and self.job.tag == tag) or getattr(self, "last_robot_tag", None) == tag \
                        else "human"
                    tr.status = "done"
                    self.trials.done(tag, who)
                    self.metrics.cube_done(who)
                    self._event(f"tag {tag} in {tr.bin.name} ({who})")
                    if self.scenario == STACKING:
                        self._stack_outcome(tag, "dropped")
                continue
            if tr.status == "done":
                tr.status = "pending"
                self._event(f"tag {tag} left its bin")
            lifted = tr.pos[2] > 0.035
            over_bin = self._in_bin(tag, tr.bin.tag_id)
            still = now - tr.last_move >= self.settle_time
            if lifted and not robot_has_it and tr.status != "human_active" and not over_bin:
                if self.job is not None and self.job.tag == tag:
                    self._abort_job(f"the human took tag {tag}")
                tr.status = "human_active"
                suggested = self.human_next
                self.trials.human_pick(tag, suggested)
                self._event(f"human picked up tag {tag}" + ("" if suggested in (None, tag) else
                                                             f" (suggested was {suggested})"))
            elif not lifted and tr.status == "human_active" and not over_bin and still:
                tr.status = "pending"
                self._event(f"human put tag {tag} down outside its bin")
            if tr.planned_pos is not None and tr.status == "pending" and not robot_has_it \
                    and np.linalg.norm(tr.pos[:2] - tr.planned_pos[:2]) > self.moved_threshold:
                tr.planned_pos = tr.pos.copy()
                if tr.failures >= self.max_failures:
                    tr.failures = 0   # the robot gave up on it where it was: a cube in a new place is a new try
                    self._event(f"tag {tag} moved, the robot tries it again")
                else:
                    self._event(f"tag {tag} moved")

    def _in_bin(self, tag, bin_tag):
        o, b = self.objects.get(tag), self.bin_pos.get(bin_tag)
        if o is None or b is None:
            return False
        return np.max(np.abs(np.asarray(o.pose.pos[:2]) - b[:2])) < self.bin_half_size

    def _event(self, why):
        self.log.info(why)
        self.dirty = why
        self.changed = True

    def _hand_pos(self):
        best = None
        for side, (msg, t) in self.hand.items():
            if time.time() - t < 0.5 and msg.tracked and msg.joints:
                p = np.asarray(msg.joints[0], float)
                if best is None or side == "right":
                    best = p
        return best

    # ----- robot feasibility

    def _robot_ok(self, tr):
        c = tr.cube
        if not c.robot_feasible:
            return False, c.reason
        if tr.failures >= self.max_failures:
            return False, "robot_failed"
        if tr.pos is None:
            return False, "not_visible"
        roll, tilt = cube_grasp(tr.pos, tr.quat, self.pan_axis)
        if tilt > self.max_tilt:
            return False, "tilted"
        if tr.status != "pending" and tr.reach is not None:
            return (True, "") if tr.reach else (False, "out_of_reach")
        if tr.reach_pos is None or np.linalg.norm(tr.reach_pos - tr.pos) > 0.005:
            tr.reach_pos = tr.pos.copy()
            rho = float(np.linalg.norm(tr.pos[:2] - self.pan_axis))
            if not self.min_reach <= rho <= self.max_reach:
                tr.reach = False
                return False, "out_of_reach"
            ok = self.planner.feasible_pitch(tr.pos, -math.pi / 2, roll, self.home_q) is not None and \
                self.planner.feasible_pitch(tr.pos + [0, 0, self.approach], -math.pi / 2, roll, self.home_q) is not None
            tr.reach = ok
        return (True, "") if tr.reach else (False, "out_of_reach")

    # ----- planning

    def _replan(self, why):
        jobs = []
        reasons = {}
        for tag, tr in self.tracks.items():
            ok, reason = self._robot_ok(tr)
            reasons[tag] = (ok, reason)
            if tr.status in ("done", "human_active") or tr.pos is None:
                continue
            if self.job is not None and self.job.tag == tag:
                continue
            b = self.bin_pos.get(tr.bin.tag_id)
            if b is None:
                continue
            jobs.append(Job(tag, tuple(tr.pos), tuple(b), robot_ok=ok, robot_reason=reason,
                            lock=None if tr.lock == ROBOT and not ok else tr.lock, robot_first=tr.robot_first))
            tr.planned_pos = tr.pos.copy()
        for tag, (ok, reason) in reasons.items():
            if not ok and getattr(self, "reasons", {}).get(tag, (True, ""))[1] != reason:
                pos = self.tracks[tag].pos
                at = f" at {np.round(pos, 3).tolist()}" if pos is not None else ""
                self.log.info(f"tag {tag}: not for the robot ({reason}){at}")
        self.reasons = reasons
        if self.handover_flow:
            self.plan = None
            if self.scenario == STACKING:
                self._plan_stack(why)
            self.changed = True
            return
        robot = self._robot_agent()
        human = self._human_agent()
        if not jobs and robot.busy_tag is None and human.busy_tag is None:
            self.plan = None
            unseen = sorted(t for t, tr in self.tracks.items() if tr.pos is None)
            if unseen:
                # a cube on the list the camera has not seen yet (starting up, or hidden by the arm) is not sorted
                if self.mode == "auto" and self.message != f"waiting to see tags {unseen}":
                    self._say(f"waiting to see tags {unseen}")
                return
            if self.mode == "auto" and self.message != "all cubes sorted":
                self._say("all cubes sorted")
                self._finish_trial(True)
            return
        try:
            self.plan_time = time.time()
            self.plan = self.allocator.plan(jobs, robot, human)
        except ValueError as e:
            self._say(f"no plan: {e}", "warning")
            self.plan = None
            return
        p = self.plan
        waits = "".join(f" wait {b - a:.0f}s@{a:.0f}" for a, b in p.waits)
        self.log.info(f"plan ({why}): robot {p.sequence(ROBOT)} human {p.sequence(HUMAN)}{waits} "
                      f"makespan {p.makespan:.1f} s human {p.human_time:.1f} s interference {p.interference:.1f} "
                      f"alpha {self.allocator.cfg.alpha} cap {p.weight} [{p.solve_ms:.0f} ms, {p.states} states]")
        self.changed = True

    def _robot_agent(self):
        tool = self.arm_state.tool.pos if self.arm_state is not None and self.arm_state.tool else [0.1, 0, 0.3]
        a = Agent(pos=tuple(tool))
        if self.job is not None:
            tr = self.tracks[self.job.tag]
            b = self.bin_pos[tr.bin.tag_id]
            al = self.allocator
            if self.job.holding:
                rem = al.robot_travel(tool, b) + al.cfg.robot_place_time
            else:
                rem = al.robot_job_time(tool, Job(tr.cube.tag_id, tuple(tr.pos), tuple(b)))
            a.busy_tag, a.busy_bin, a.busy_remaining, a.available = self.job.tag, tuple(b), rem, True
        return a

    def _human_agent(self):
        hand = self._hand_pos()
        pos = hand if hand is not None else self.human_rest
        a = Agent(pos=tuple(pos))
        for tag, tr in self.tracks.items():
            if tr.status == "human_active" and tr.bin.tag_id in self.bin_pos:
                b = self.bin_pos[tr.bin.tag_id]
                a.busy_tag, a.busy_bin = tag, tuple(b)
                a.busy_remaining = float(np.linalg.norm(b - tr.pos)) / self.allocator.cfg.human_speed + \
                    self.allocator.cfg.human_place_time
                a.pos = tuple(tr.pos)
                break
        return a

    # ----- robot execution

    def _go_home_when_idle(self):
        """Nothing left for the robot (all its cubes done, or the plan gives it none): drive home once, so it is
        out of the way and starts the next cube from the same pose."""
        if self.scenario == HANDOVER:
            robot_left = bool(self.handover.queue)
        elif self.scenario == STACKING:
            robot_left = bool(self.handover.queue) or bool(self._stack_candidates())
        else:
            robot_left = self.plan is not None and any(
                self.tracks[t].status == "pending" for t in self.plan.sequence(ROBOT))
        now = time.time()
        if robot_left or self.at_home or self.home_goal is not None:
            self.idle_since = None
            return
        if self.idle_since is None:
            self.idle_since = now
        elif now - self.idle_since > self.idle_home_delay:
            self.home_goal = self._goal("home", gripper=GRIPPER_OPEN, speed=0.10)
            self.log.info("robot has nothing to do, going home")
            self.idle_since = None

    def _start_next_job(self):
        if self.scenario == STACKING:
            self._request_next_stack_cube()
        if self.handover_flow:
            self._start_handover_job()
            return
        if self.plan is None:
            return
        now = time.time()
        seq = [t for t in self.plan.sequence(ROBOT) if self.tracks[t].status == "pending"
               and now - self.tracks[t].last_move >= self.settle_time
               and not self._in_bin(t, self.tracks[t].bin.tag_id)]
        if not seq:
            return
        tag = seq[0]
        tr = self.tracks[tag]
        a = self.plan.assignments[tag]
        self.job = RobotJob(tag, time.time(), a.end - a.start)
        self.at_home = False
        self.home_goal = None
        tr.status = "robot_active"
        tr.robot_first = False
        self.metrics.job_started(time.time(), tag)
        self.log.info(f"robot starts tag {tag} (estimate {self.job.estimate:.1f} s)")
        self._begin_step("approach")
        self.changed = True

    def _begin_step(self, step):
        j = self.job
        tr = self.tracks[j.tag]
        j.step, j.step_started, j.goal_status = step, time.time(), None
        if step == "approach":
            j.roll, _ = cube_grasp(tr.pos, tr.quat, self.pan_axis)
            # the robot only picks cubes lying on the table: their height is known, the camera's depth is not exact
            j.grasp_pos = np.array([tr.pos[0], tr.pos[1], tr.cube.size / 2 + self.grasp_offset])
            # cube between the jaws; after a failed try the next one shifts the other way (the same try misses again)
            shift = self.grasp_shift if tr.failures % 2 == 0 else -self.grasp_shift
            j.grasp_pos[:2] += shift * jaw_direction(tr.pos, j.roll, self.pan_axis)
            self.log.info(f"tag {j.tag}: cube at {np.round(tr.pos, 3).tolist()}, grasp at "
                          f"{np.round(j.grasp_pos, 3).tolist()}, roll {math.degrees(j.roll):.0f} deg")
            j.goal_id = self._goal("pose", ToolTarget((j.grasp_pos + [0, 0, self.approach]).tolist(), -math.pi / 2,
                                                      j.roll), self.grasp_open)
        elif step == "descend":
            j.goal_id = self._goal("pose", ToolTarget(j.grasp_pos.tolist(), -math.pi / 2, j.roll),
                                   speed=self.speed / 2)
        elif step == "close":
            j.goal_id = self._goal("gripper", gripper=GRIPPER_CLOSED)
        elif step == "check_grasp":
            j.goal_id = None
        elif step == "carry":
            j.drop_pos = self._drop_spot(tr.bin.tag_id)
            j.goal_id = self._goal("pose", ToolTarget(j.drop_pos.tolist(), -math.pi / 2, 0.0))
        elif step == "release":
            j.released = time.time()   # the cube is over the bin from here on
            j.goal_id = self._goal("gripper", gripper=GRIPPER_OPEN)
        elif step == "leave":
            j.goal_id = self._goal("home", gripper=GRIPPER_OPEN, speed=self.speed)
        elif step == "check_place":
            j.goal_id = None
        elif step == "handover":
            j.goal_id = None
            if self.handover.phase == Phase.PICK:
                self.handover.grasped(j.step_started)
                self._say(f"tag {j.tag} grasped, computing the handover point")
            else:
                self.handover.resume(j.step_started)
        self.changed = True

    def _drop_spot(self, bin_tag):
        b = self.bin_pos[bin_tag]
        s = self.slot
        spots = [b + [dx, dy, 0] for dx in (-s, s) for dy in (-s, s)]
        inside = [tr.pos for t, tr in self.tracks.items() if tr.pos is not None and self._in_bin(t, bin_tag)]

        def clearance(p):
            return min([np.linalg.norm(p[:2] - q[:2]) for q in inside] + [1.0])
        spot = max(spots, key=lambda p: (clearance(p), -np.linalg.norm(p[:2] - self.pan_axis)))
        return np.array([spot[0], spot[1], self.drop_z])

    def _step_job(self):
        j = self.job
        tr = self.tracks[j.tag]
        if j.step == "handover":
            self._step_handover()
            return
        st = j.goal_status
        if st in ("failed", "rejected"):
            self._fail_job(f"{j.step} {st}: {j.goal_reason}", count="blocked" not in (j.goal_reason or ""))
            return
        if j.step in ("approach", "descend") and tr.pos is not None \
                and np.linalg.norm(tr.pos[:2] - j.grasp_pos[:2]) > self.moved_threshold:
            self._abort_job(f"tag {j.tag} moved while the robot reached for it")
            return
        if j.step == "carry":
            reason = self._holding_problem(tr)
            if reason:
                self._goal("stop")
                self._fail_job(f"lost the cube while carrying: {reason}")
                return
        if j.step == "check_grasp":
            if time.time() - j.step_started < 0.15:
                return
            g = self._gripper()
            if g is None or g < self.gripper_empty:
                self._fail_job(f"missed the grasp (gripper at {g:.0f})" if g is not None else "no gripper reading")
                return
            self._begin_step("handover" if self.handover_flow and self.handover.phase == Phase.PICK
                             else "carry")
            return
        if j.step == "check_place":
            if time.time() - j.step_started < 0.5:
                return
            o = self.objects.get(j.tag)
            # a sighting since the release counts: the arm going home can hide the bin during the check itself
            seen = o is not None and o.stamp >= (j.released or j.step_started)
            if not seen and time.time() - j.step_started < self.place_timeout:
                return
            if seen and self._in_bin(j.tag, tr.bin.tag_id):
                tr.status = "done"
                if self.scenario == STACKING:
                    self._stack_outcome(j.tag, "dropped")
                took = time.time() - j.started
                self.log.info(f"robot finished tag {j.tag} in {took:.1f} s"
                              + (f" (estimate {j.estimate:.1f} s)" if j.estimate else ""))
                self.metrics.job_ended(time.time(), j.tag, "placed")
                self.last_robot_tag = j.tag
                self.job = None
                self._event(f"robot placed tag {tr.cube.tag_id}")
            else:
                self._fail_job("released but the cube is not in the bin" if seen
                               else "cube not seen after the release")
            return
        if st == "succeeded":
            nxt = RobotJob.STEPS[RobotJob.STEPS.index(j.step) + 1]
            if nxt == "leave" and not self.leave_after_release:
                nxt = "check_place"
            self._begin_step(nxt)

    def _holding_problem(self, tr):
        g = self._gripper()
        if g is not None and g < self.gripper_empty:
            return f"gripper closed to {g:.0f}"
        tool = self.arm_state.tool if self.arm_state is not None else None
        if tool is None or tr.pos is None:
            return None
        # The camera check only counts with a fresh sighting while the gripper is clearly lifted: right after the
        # grasp the tag is covered by the jaws (its last position stays on the table) or still read as lying on the
        # table, and the cube would look centimeters away from a gripper that holds it. It must also persist.
        obj = self.objects.get(tr.cube.tag_id)
        fresh = obj is not None and time.time() - obj.stamp < 0.3   # the tracker keeps sending unseen tags
        lifted = tool.pos[2] > 0.06
        d = float(np.linalg.norm(tr.pos - np.asarray(tool.pos)))
        if self.lost_distance and fresh and lifted and d > self.lost_distance:   # lost_distance 0: gripper only
            since = tr.far_since or time.time()
            tr.far_since = since
            if time.time() - since > 0.5:
                return f"cube {d * 100:.0f} cm from the gripper"
        else:
            tr.far_since = None
        return None

    def _gripper(self):
        return self.arm_state.joints.get("gripper") if self.arm_state is not None else None

    def _fail_job(self, reason, count=True):
        j = self.job
        self.last_robot_tag = j.tag
        tr = self.tracks[j.tag]
        tr.failures += 1 if count else 0
        self.trials.count("robot_failures")
        self.metrics.count("robot_failures")
        self.metrics.job_ended(time.time(), j.tag, f"failed: {reason}")
        self._release_request(j.tag, give_up=tr.failures >= self.max_failures, reason=reason)
        tr.status = "pending"
        self._goal("gripper", gripper=GRIPPER_OPEN)
        self.job = None
        self.retry_after = time.time() + 1.0
        left = self.max_failures - tr.failures
        self._say(f"robot failed tag {j.tag}: {reason}" + (f", {left} tries left" if left > 0 else
                                                            ", handing it to the human"), "warning")
        self.dirty = f"robot failed tag {j.tag}"

    def _abort_job(self, reason):
        j = self.job
        if j is None:
            return
        self._goal("stop")
        tr = self.tracks[j.tag]
        self.metrics.job_ended(time.time(), j.tag, f"aborted: {reason}")
        self._release_request(j.tag, give_up=True, reason=reason)
        if tr.status == "robot_active":
            tr.status = "pending"
        if j.holding:
            self._goal("gripper", gripper=GRIPPER_OPEN)
        self.job = None
        self._say(f"robot stopped tag {j.tag}: {reason}")
        self.dirty = reason

    # ----- handover

    def _arm_q(self):
        if self.arm_state is None:
            return self.home_q.copy()
        try:
            return self.kin.robot_to_q(self.arm_state.joints)
        except KeyError:
            return self.home_q.copy()

    def _handover_hand(self, now):
        """(palm position, velocity, age, side) of the hand to hand over to: the filtered hand/state if valid and
        fresh, else the raw Quest sample. Right hand first."""
        for source in (self.hand_state, self.hand):
            best = None
            for side, (msg, t) in source.items():
                if now - t > self.hand_max_age:
                    continue
                if source is self.hand_state:
                    if not msg.valid or msg.position is None:
                        continue
                    cand = (np.asarray(msg.position, float), msg.velocity, max(now - msg.stamp, 0.0), side)
                else:
                    p = msg.position if msg.position is not None else (msg.joints[0] if msg.joints else None)
                    if not msg.tracked or p is None:
                        continue
                    cand = (np.asarray(p, float), msg.velocity, now - t, side)
                if best is None or side == "right":
                    best = cand
            if best is not None:
                return best
        return None

    def _place_handover(self, now):
        """Compute the handover point once (predicted palm, standoff toward the robot, clamped into the reachable
        region, IK checked) and lock it. False while waiting for a hand. The path itself is planned by controls; if
        it rejects the goal, the machine cancels and the cube goes into its bin."""
        from controls.planner import Unreachable
        j, h, cfg = self.job, self.handover, self.handover_cfg
        fixed = self.scenario == STACKING and self.stacking_cfg.handover_from == "fixed"
        hand = None if fixed else self._handover_hand(now)
        if fixed:
            pos, vel, age, side = np.asarray(self.stacking_cfg.fixed_point, float), None, 0.0, None
        elif hand is None:
            if now - h.since < self.hand_wait:
                if not j.asked_hand:
                    j.asked_hand = True
                    self._say(f"holding tag {j.tag}, show me your hand")
                return False
            pos, vel, age, side = self.human_rest, None, 0.0, None
            self._say("no hand seen, offering the cube at the default spot", "warning")
        else:
            pos, vel, age, side = hand
        predicted = predict_hand(pos, vel, age, cfg.predict_horizon)
        point = pos.copy() if fixed else handover_point(predicted, self.pan_axis, cfg.standoff)
        q = self._arm_q()
        try:
            p, pitch = self.planner.handover_pose(point, cfg.pitch, 0.0, q, cfg.reachable_region)
        except Unreachable as e:
            self._handover_cancelled(h.cancel(f"no reachable handover point ({e})")[1])
            return False
        preview = ready = None
        if self.scenario == STACKING:
            preview = bool(self.stacking_cfg.preview)
            ready = ready_point(p, self.pan_axis, self.stacking_cfg.ready_standoff)
            self.last_handover_point = np.asarray(p, float).copy()
        goal = h.locate(tool_target(p, pitch, 0.0), now, side, preview=preview, ready=ready)
        if self.scenario == STACKING:
            self.metrics.stack_located(now, j.tag)
        self.hand_near_at = None
        self.log.info(f"handover point for tag {j.tag}: palm {np.round(pos, 3).tolist()} predicted "
                      f"{np.round(predicted, 3).tolist()} -> {goal.target.pos} pitch {math.degrees(pitch):.0f} deg"
                      + ("" if side else " (default spot)"))
        if self.scenario != STACKING:
            self._say(f"tag {j.tag}: handover point set, planning the path to you"
                      + ("" if side else " (no hand seen, default spot)"))
        self.changed = True
        return True

    def _step_handover(self):
        j, h = self.job, self.handover
        tr = self.tracks[j.tag]
        now = time.time()
        if h.needs_point and not self._place_handover(now):
            return
        near = self._hand_near_target(now)
        if self.scenario == STACKING:
            self._track_reach(now)
        approaching = h.phase == Phase.APPROACH and h.goal_id is not None and h.goal_status in (None, "accepted",
                                                                                              "running")
        if approaching or h.phase == Phase.MONITORED_STOP:
            reason = self._holding_problem(tr)
            if reason:
                at_point = h.phase == Phase.MONITORED_STOP or self.safety_mode in HOLD_REASONS
                if at_point and near:
                    self.log.info(f"handover: tag {j.tag} taken out of the closed gripper ({reason}, hand at the cube)")
                    h.taken(now)
                    self.changed = True
                    return
                self._goal("stop")
                h.abort(drop=False)
                where = "at the handover point" if at_point else "on the way to the handover"
                self._fail_job(f"lost the cube {where}: {reason}")
                return
        ev = h.step(now, self.safety_mode)
        if ev == "stopped":
            self.metrics.handover_stopped(now, j.tag)
            self.changed = True
        elif ev == "released":
            j.handed = tr.handed = True
            tr.status = "done"
            self.trials.done(j.tag, "robot")
            self.metrics.cube_done("robot")
            self.metrics.released(now, j.tag)
            self._event(f"handed tag {j.tag} over")
        elif ev == "done":
            self.log.info(f"handover of tag {j.tag} done in {now - j.started:.1f} s")
            self.metrics.job_ended(now, j.tag, "handed over")
            self.last_robot_tag = j.tag
            self.job = None
            self.at_home = self.handover_cfg.retreat_home
            self.changed = True
        elif isinstance(ev, tuple):
            self._handover_cancelled(ev[1])

    def _hand_near_target(self, now):
        """True if a hand is at the cube now or was within handover.taken_memory: a filtered or raw palm within
        near_radius of the handover target, or a raw thumb / index tip within handover_radius."""
        h, cfg = self.handover, self.handover_cfg
        if h.target is None:
            return False
        target = np.asarray(h.target.pos, float)
        for side, (msg, t) in self.hand_state.items():
            if now - t <= self.hand_max_age and msg.valid and msg.position is not None \
                    and np.linalg.norm(np.asarray(msg.position, float) - target) <= cfg.near_radius:
                self.hand_near_at = now
        for side, (msg, t) in self.hand.items():
            if now - t > self.hand_max_age or not getattr(msg, "tracked", False):
                continue
            palm = msg.position if msg.position is not None else (msg.joints[0] if msg.joints else None)
            tips = [p for p in (msg.joint("thumb_tip"), msg.joint("index_tip")) if p is not None]
            if (palm is not None and np.linalg.norm(np.asarray(palm, float) - target) <= cfg.near_radius) or \
                    any(np.linalg.norm(p - target) <= cfg.handover_radius for p in tips):
                self.hand_near_at = now
        return self.hand_near_at is not None and now - self.hand_near_at <= cfg.taken_memory

    def _handover_cancelled(self, reason):
        """The cube is still in the gripper: put it into its bin like in sorting instead."""
        j = self.job
        self.metrics.handover_cancelled(time.time(), j.tag, reason)
        if self.tracks[j.tag].bin.tag_id in self.bin_pos:
            self._say(f"putting tag {j.tag} into its bin instead")
            self._begin_step("carry")
        else:
            self._fail_job(f"handover cancelled: {reason}")

    def _release_request(self, tag, give_up, reason):
        """A handover job failed or was aborted: retry the request later, or give it up."""
        h = self.handover
        if not self.handover_flow or h.tag != tag:
            return
        if h.phase == Phase.PICK:
            h.pick_failed(give_up)
        elif h.phase in (Phase.APPROACH, Phase.MONITORED_STOP, Phase.RELEASE, Phase.RETREAT):
            h.abort(drop=True)
            give_up = True
        else:
            return
        if give_up:
            self.metrics.request_dropped(time.time(), tag, reason)

    def _start_handover_job(self):
        h = self.handover
        if h.phase != Phase.SELECT:
            return
        now = time.time()
        tag = h.tag
        tr = self.tracks[tag]
        ok, reason = self._robot_ok(tr)
        if tr.status != "pending" or not ok:
            why = reason.replace("_", " ") if not ok else tr.status.replace("_", " ")
            h.drop(tag)
            self.metrics.request_dropped(now, tag, why)
            self._say(f"cannot bring tag {tag} any more: {why}", "warning")
            return
        if now - tr.last_move < self.settle_time:
            return
        h.begin_pick(now)
        self.job = RobotJob(tag, now, 0.0)
        self.at_home = False
        self.home_goal = None
        tr.status = "robot_active"
        self.metrics.job_started(now, tag)
        self.log.info(f"robot fetches tag {tag} for the human")
        self._begin_step("approach")

    def _request_handover(self, tag):
        tr = self.tracks.get(tag)
        if tr is None:
            self._say(f"unknown tag {tag}", "warning")
            return
        ok, reason = self._robot_ok(tr)
        if not ok:
            self._say(f"the robot cannot bring tag {tag}: {reason.replace('_', ' ')}")
            return
        if tr.status != "pending":
            self._say(f"tag {tag} is {tr.status.replace('_', ' ')}, nothing to bring")
            return
        if tag in self.handover.queue:
            self._say(f"tag {tag} is already requested")
            return
        idx = self.handover.request(tag)
        self.metrics.requested(time.time(), tag)
        self._say(f"bringing tag {tag}" + ("" if idx == 0 else f" after {idx} other request(s)"))

    def _drop_waiting_requests(self, reason):
        h = self.handover
        waiting = h.queue[1:] if h.phase not in (Phase.IDLE, Phase.SELECT) else list(h.queue)
        for tag in waiting:
            h.drop(tag)
            self.metrics.request_dropped(time.time(), tag, reason)

    def _set_scenario(self, name):
        if name not in SCENARIOS:
            self._say(f"unknown scenario {name!r}", "warning")
            return
        if name == self.scenario:
            return
        if self.job is not None and self.job.holding:
            self._say(f"the robot holds tag {self.job.tag}, reset or let it finish before switching", "warning")
            return
        if self.job is not None:
            self._abort_job("scenario switch")
        self.handover.clear()
        self._finish_trial(False)
        self.trials.next_trial()
        relayout = STACKING in (name, self.scenario)
        self.scenario = name
        if name == STACKING:
            self._reset_stack()
        self.trial_pending = True
        self._say(f"scenario {name}")
        self.dirty = f"scenario {name}"
        if relayout:
            self._start_reset()

    def _finish_trial(self, completed):
        if completed:
            self.trials.finish()
        else:
            self.trials.abort()
        self.metrics.finish(time.time(), completed)

    def _human_waiting(self):
        if self.scenario == STACKING:
            return False
        if self.scenario == HANDOVER:
            return bool(self.metrics.waiting_for())
        open_cubes = any(tr.status != "done" for tr in self.tracks.values())
        busy = any(tr.status == "human_active" for tr in self.tracks.values())
        return open_cubes and not busy and self.human_next is None

    def _check_handover_trial_done(self):
        if not self.metrics.running or self.job is not None or self.handover.queue or not hasattr(self, "reasons"):
            return
        left = [t for t, tr in self.tracks.items() if tr.status == "pending" and self.reasons.get(t, (False,))[0]]
        if not left:
            self._say("all cubes handed over")
            self._finish_trial(True)

    # ----- stacking

    def _reset_stack(self):
        self.pyramid.reset()
        self.stack_order = ()
        self.stack_override = None
        self.last_handover_point = None
        self.stack_finished = False
        for tr in self.tracks.values():
            tr.outcome = None
            tr.exit = ExitWatch(self.stacking_cfg.gone_time)

    def _stack_state(self):
        zone = self.stacking_cfg.zone
        return {**self.pyramid.state(self.cube_size, self.stacking_cfg.yaw_deg, self.stack_finished),
                "zone": [float(zone.x[0]), float(zone.x[1]), float(zone.y[0]), float(zone.y[1])],
                "pick": {"axis": [round(float(v), 4) for v in self.pan_axis],
                         "r_min": round(float(self.min_reach), 3), "r_max": round(float(self.max_reach), 3)}}

    def _stack_outcome(self, tag, outcome):
        tr = self.tracks[tag]
        if tr.outcome is not None:
            return
        tr.outcome = outcome
        self.metrics.stack_outcome(tag, outcome)
        self.log.info(f"stacking: tag {tag} {outcome}")
        self.dirty = f"tag {tag} {outcome}"

    def _stack_candidates(self):
        """Cubes the robot can still fetch: pending, no outcome yet, reachable, not in the gripper or handed over."""
        if self.pyramid.complete:
            return {}
        out = {}
        for tag, tr in self.tracks.items():
            if tr.outcome is not None or tr.handed or tr.status != "pending" or tr.pos is None:
                continue
            if self.job is not None and self.job.tag == tag:
                continue
            if self._robot_ok(tr)[0] and not self._in_bin(tag, tr.bin.tag_id):
                out[tag] = tr.pos.copy()
        return out

    def _expected_handover_point(self):
        if self.stacking_cfg.handover_from == "fixed":
            return np.asarray(self.stacking_cfg.fixed_point, float)
        if self.last_handover_point is not None:
            return self.last_handover_point
        return self.handover_cfg.reachable_region.clamp(
            handover_point(self.human_rest, self.pan_axis, self.handover_cfg.standoff))

    def _plan_stack(self, why=""):
        """Exact search over the order of the cubes still to fetch (allocator time model). The robot starts where it
        is, or after its current handover (from the end of the retreat at the expected handover point)."""
        cubes = self._stack_candidates()
        al, cfg = self.allocator, self.handover_cfg
        point = np.asarray(self._expected_handover_point(), float)
        after = retreat_end(point, self.pan_axis, cfg.retreat_lift, cfg.retreat_back)
        if self.job is not None or self.handover.queue:
            start = after
        elif self.arm_state is not None and self.arm_state.tool is not None:
            start = np.asarray(self.arm_state.tool.pos, float)
        else:
            start = np.array([0.1, 0.0, 0.3])
        t0 = time.perf_counter()
        order, total = best_order(start, cubes, point, after, al.robot_travel, al.cfg.robot_pick_time)
        self.stack_order = tuple(order)
        if order:
            self.log.info(f"stacking order ({why}): {list(order)} robot {total:.1f} s "
                          f"[{(time.perf_counter() - t0) * 1000:.0f} ms]")

    def _stack_select(self, tag):
        tr = self.tracks.get(tag)
        if tr is None or tag not in self._stack_candidates():
            self._say(f"tag {tag} can't be fetched now", "warning")
            return
        self.stack_override = tag
        self._say(f"fetching tag {tag} next")

    def _request_next_stack_cube(self):
        if self.job is not None or self.handover.queue or self.stack_finished:
            return
        cubes = self._stack_candidates()
        if not cubes:
            return
        now = time.time()
        settled = [t for t in cubes if now - self.tracks[t].last_move >= self.settle_time]
        if not settled:
            return
        self._plan_stack("next cube")
        if self.stack_override in settled:
            tag = self.stack_override
        else:
            tag = next((t for t in self.stack_order if t in settled), None)
        if tag is None:
            return
        self.stack_override = None
        self.handover.request(tag)
        self.metrics.requested(now, tag)
        fetched = sum(1 for tr in self.tracks.values() if tr.handed or tr.outcome is not None)
        self._say(f"fetching cube {fetched + 1} of {len(self.pyramid.slots)}")

    def _track_reach(self, now):
        """Palm near the target / moving toward it, for the reach lead metrics (from the filtered hand)."""
        h = self.handover
        if h.target is None or not h.goal.active:
            return
        hand = self._handover_hand(now)
        if hand is None:
            return
        pos, vel = hand[0], hand[1]
        d = np.asarray(h.target.pos, float) - pos
        dist = float(np.linalg.norm(d))
        toward = float(np.dot(np.asarray(vel, float), d) / dist) if vel is not None and dist > 1e-6 else 0.0
        self.metrics.stack_hand(now, h.tag, dist <= self.handover_cfg.near_radius, toward > MOVING_TOWARD)

    def _stack_exit(self, tr, now):
        """In the stacking zone, out of the workspace (seen), or not seen."""
        unseen = tr.last_seen is None or now - tr.last_seen > self.stacking_cfg.unseen_time
        o = self.objects.get(tr.cube.tag_id)
        if unseen or o is None:
            return True, False
        p = np.asarray(o.pose.pos, float)
        rho = float(np.linalg.norm(p[:2] - self.pan_axis))
        return self.stacking_cfg.zone.contains(p) or rho > self.workspace_reach, True

    def _check_stack_exits(self, now):
        robot_holds = self.job.tag if self.job is not None and self.job.holding else None
        for tag, tr in self.tracks.items():
            if tr.outcome is not None or tag == robot_holds:
                continue
            gone, seen = self._stack_exit(tr, now)
            if tr.handed:
                if tr.exit.update(now, gone):
                    slot = self.pyramid.fill()
                    tr.outcome = "placed"
                    self.metrics.stack_placed(tr.exit.since, tag, "" if slot is None else slot)
                    left = len(self.pyramid.slots) - self.pyramid.count
                    self.dirty = f"tag {tag} placed"
                    if self.pyramid.complete:
                        self.metrics.stack_done(tr.exit.since)
                        self._say("pyramid done")
                    else:
                        self._say(f"cube placed, {left} left")
            elif tr.status != "done" and tr.exit.update(now, gone and seen):
                if self.job is not None and self.job.tag == tag:
                    self._abort_job(f"tag {tag} left the workspace")
                tr.status = "done"
                self._stack_outcome(tag, "human_took")
                self._say(f"tag {tag} taken from the workspace without a handover", "warning")

    def _check_stack_done(self):
        if not self.metrics.running or self.job is not None or self.handover.queue or self.stack_finished:
            return
        if not self.pyramid.complete:
            if any(tr.handed and tr.outcome is None for tr in self.tracks.values()):
                return
            if self._stack_candidates() or any(tr.status in ("robot_active", "human_active")
                                               for tr in self.tracks.values() if tr.outcome is None):
                return
            for tag, tr in self.tracks.items():
                if tr.outcome is None and not tr.handed:
                    self._stack_outcome(tag, "dropped")
        self.stack_finished = True
        self.changed = True
        if not self.pyramid.complete:
            self._say(f"stacking over, {self.pyramid.count} of {len(self.pyramid.slots)} placed")
        self._finish_trial(True)

    # ----- operator

    def _command(self, cmd):
        k = cmd.kind
        if k in ("start", "pause") or (k == "set_mode" and cmd.mode):
            mode = {"start": "auto", "pause": "paused"}.get(k, cmd.mode)
            self._set_mode(mode)
        elif k == "set_scenario":
            self._set_scenario(cmd.mode)
        elif k == "select_object" and self.scenario == HANDOVER:
            self._request_handover(cmd.tag_id)
        elif k == "select_object" and self.scenario == STACKING:
            self._stack_select(cmd.tag_id)
        elif k in ("assign", "select_object"):
            tr = self.tracks.get(cmd.tag_id)
            if tr is None:
                self._say(f"unknown tag {cmd.tag_id}", "warning")
                return
            owner = ROBOT if k == "select_object" else cmd.owner
            if owner == ROBOT:
                ok, reason = self._robot_ok(tr)
                if not ok:
                    self._say(f"the robot cannot do tag {cmd.tag_id}: {reason.replace('_', ' ')}")
                    return
            if tr.status not in ("pending", "robot_active"):
                self._say(f"tag {cmd.tag_id} is {tr.status.replace('_', ' ')}, nothing to assign")
                return
            tr.lock = owner if owner in (ROBOT, HUMAN) else None
            if k == "select_object":
                for other in self.tracks.values():
                    other.robot_first = False
            tr.robot_first = k == "select_object"
            self.trials.count("operator_assignments")
            job = self.job
            if owner == HUMAN and job is not None and job.tag == cmd.tag_id and not job.holding:
                self._abort_job(f"operator gave tag {cmd.tag_id} to the human")
            if k == "select_object" and job is not None and job.tag != cmd.tag_id and not job.holding:
                self._abort_job(f"operator wants tag {cmd.tag_id} first")
            if k == "select_object":
                when = "after the cube in its gripper" if job is not None and job.holding and job.tag != cmd.tag_id \
                    else "now"
                self._say(f"robot does tag {cmd.tag_id} next ({when})")
            else:
                self._say(f"operator: tag {cmd.tag_id} -> {owner or 'planner'}")
            self.dirty = "operator assignment"
        elif k == "cancel":
            for tr in self.tracks.values():
                tr.lock, tr.robot_first = None, False
            if self.scenario == HANDOVER:
                self._drop_waiting_requests("operator cancel")
            self.stack_override = None
            self._say("operator assignments cleared")
            self.dirty = "operator cancel"
        elif k == "set_alpha" and cmd.value is not None:
            self.allocator.cfg.alpha = float(np.clip(cmd.value, 0.0, 1.0))
            self._say(f"alpha {self.allocator.cfg.alpha:.2f}")
            self.dirty = "alpha changed"
            self._log_front()
        elif k == "replan":
            self.dirty = "operator replan"
        elif k == "reset_scene":
            new_layout = cmd.mode == "new_layout"
            if new_layout:
                self.layout_seed = int(np.random.default_rng().integers(1, 10000))
            self._start_reset(new_layout)

    def _start_reset(self, new_layout=False):
        """Next trial: stop, drive the arm home smoothly (gripper opens there), then let the sim put the cubes back,
        then wait paused for Go. The arm is never teleported, and every trial starts from the same state."""
        if self.mode == "resetting":
            return
        if self.job is not None:
            self.metrics.job_ended(time.time(), self.job.tag, "reset")
        self._finish_trial(False)
        self.handover.clear()
        if self.job is not None:
            self._goal("stop")
            self.job = None
        self.mode = "resetting"
        self.reset_goal = self._goal("home", gripper=GRIPPER_OPEN, speed=0.15)
        self._say("resetting: arm going home" + (", then a new layout" if new_layout else ""))

    def _reset_arm_done(self, status, reason):
        if status != "succeeded":
            self.log.warning(f"arm did not reach home ({status} {reason}), resetting anyway")
        self.reset_goal = None
        self.publish(Topic.OPERATOR_COMMAND, OperatorCommand(kind="reset_world", value=self.layout_seed,
                                                            mode="near" if self.scenario == STACKING else None))
        self.trials.layout = self.layout_seed
        self.reset_world_at = time.time()

    def _finish_reset(self):
        self.reset_world_at = None
        for tr in self.tracks.values():
            tr.status, tr.failures, tr.lock, tr.robot_first = "pending", 0, None, False
            tr.reach, tr.reach_pos, tr.planned_pos = None, None, None
            tr.in_bin_raw, tr.in_bin_since = False, 0.0
            tr.handed = False
        self._reset_stack()
        self.last_robot_tag = None
        self.mode = "paused"
        self.trials.next_trial()
        self.trial_pending = True
        layout = f"layout {self.layout_seed}" if self.layout_seed is not None else "default layout"
        self._say(f"trial {self.trials.trial} ready ({layout}), press Go")
        self.dirty = "scene reset"

    def _set_mode(self, mode):
        if mode == self.mode or self.mode == "resetting":
            return
        old, self.mode = self.mode, mode
        if mode != "auto" and self.job is not None:
            self._goal("stop")
        if old == "teleop" and self.job is not None:
            self.job = None
        if mode == "auto" and self.job is not None:
            self._begin_step(self._resume_step())
        self.teleop_id = None
        self._say(f"mode {mode}")
        self.dirty = f"mode {mode}"
        if mode == "auto":
            self._log_front()

    def _resume_step(self):
        j = self.job
        if j.step in ("approach", "descend"):
            return "approach"
        if j.step in ("close", "check_grasp"):
            return "close"
        if j.step == "carry":
            return "carry"
        return j.step

    def _log_front(self):
        if not hasattr(self, "reasons"):
            return
        try:
            jobs = [Job(t, tuple(tr.pos), tuple(self.bin_pos[tr.bin.tag_id]), *self.reasons.get(t, (True, "")),
                        lock=tr.lock) for t, tr in self.tracks.items()
                    if tr.status == "pending" and tr.pos is not None and tr.bin.tag_id in self.bin_pos]
            if not jobs:
                return
            p = self.allocator.plan(jobs, self._robot_agent(), self._human_agent(), front=True)
            seen = set()
            for f in p.front:
                key = (f["human_jobs"], f["robot_jobs"], f["makespan"])
                if key in seen:
                    continue
                seen.add(key)
                self.log.info(f"  front: human does <= {f['human_cap']}: {f['human_jobs']} human / "
                              f"{f['robot_jobs']} robot cubes, done in {f['makespan']:.1f} s, human {f['human_time']:.1f} s"
                              f", interference {f['interference']:.1f}" + ("  <- chosen" if f["chosen"] else ""))
        except Exception as e:
            self.log.warning(f"front: {e}")

    def _teleop(self, msg):
        if self.mode != "teleop" or not msg.active:
            return
        if self.teleop_id is None:
            self._ids += 1
            self.teleop_id = f"teleop-{self._ids}"
        self.publish(Topic.ARM_GOAL, ArmGoal(self.teleop_id, "stream", target=msg.target, gripper=msg.gripper,
                                             max_speed=0.15, source="operator"))

    # ----- loop

    def step(self):
        for topic, msg in self.sub.drain():
            if topic == Topic.OBJECTS:
                self._update_objects(msg)
            elif topic == Topic.ARM_STATE:
                self.arm_state = msg
            elif topic == Topic.SAFETY:
                self.trials.safety(msg, robot_busy=self.job is not None)
                self.metrics.safety(time.time(), msg, arm_busy=self.job is not None)
                self.safety_mode = msg.mode
            elif topic == Topic.ARM_STATUS:
                if msg.status == "rejected" and msg.reason in HOLD_REASONS:
                    self._on_hold(msg)
                    continue
                if msg.goal_id == self.reset_goal and msg.status in ("succeeded", "failed", "rejected", "preempted"):
                    self._reset_arm_done(msg.status, msg.reason)
                    self.at_home = msg.status == "succeeded"
                self.handover.on_status(msg.goal_id, msg.status, msg.reason)
                if msg.goal_id == self.home_goal and msg.status in ("succeeded", "failed", "rejected", "preempted"):
                    self.home_goal = None
                    self.at_home = msg.status == "succeeded"
                if self.job is not None and msg.goal_id == self.job.goal_id:
                    self.job.goal_status = msg.status
                    self.job.goal_reason = msg.reason
                    if msg.status in ("failed", "rejected"):
                        self.log.warning(f"goal {msg.goal_id} {msg.status}: {msg.reason}")
            elif topic == Topic.OPERATOR_COMMAND and isinstance(msg, OperatorCommand):
                self._command(msg)
            elif topic == Topic.OPERATOR_TELEOP and isinstance(msg, TeleopTarget):
                self._teleop(msg)
            elif topic == Topic.HAND_STATE:
                self.hand_state[msg.side] = (msg, time.time())
            elif topic == Topic.HAND:
                first = msg.side not in self.hand
                self.hand[msg.side] = (msg, time.time())
                if first and msg.tracked:
                    self.dirty = f"{msg.side} hand appeared"
        self._resend_held()
        if not self.bin_pos:
            return
        if self.reset_world_at is not None and time.time() - self.reset_world_at > 1.0:
            self._finish_reset()
        if self.dirty:
            why, self.dirty = self.dirty, None
            self._replan(why)
        if self.mode == "auto" and self.trial_pending and (self.plan is not None or self.handover_flow):
            self.trial_pending = False
            self.trials.start(self.allocator.cfg.alpha, self.plan.makespan if self.plan is not None else None)
            self.metrics.start(time.time(), self.scenario, self.allocator.cfg.alpha, self.trials.layout)
        self.metrics.tick(time.time(), self.job is not None, self._human_waiting())
        if self.scenario == STACKING:
            self._check_stack_exits(time.time())
        if self.mode == "auto" and self.scenario == HANDOVER:
            self._check_handover_trial_done()
        if self.mode == "auto" and self.scenario == STACKING:
            self._check_stack_done()
        if self.mode == "auto":
            if self.home_first and not self.went_home:
                self.went_home = True
                self.home_goal = self._goal("home", gripper=GRIPPER_OPEN, speed=0.10)
            homing = self.home_first and self.home_goal is not None
            if self.job is not None:
                self._step_job()
            elif not homing and time.time() >= getattr(self, "retry_after", 0.0):
                self._start_next_job()
            if self.job is None:
                self._go_home_when_idle()
        now = time.time()
        if self.changed or now - self.last_publish > 0.2:
            self._publish_state()
            self.changed = False
            self.last_publish = now

    def _publish_state(self):
        objs = []
        human_next = None
        reasons = getattr(self, "reasons", {})
        for tag, tr in sorted(self.tracks.items()):
            ok, rreason = reasons.get(tag, (tr.cube.robot_feasible, tr.cube.reason))
            a = self.plan.assignments.get(tag) if self.plan is not None else None
            if self.job is not None and self.job.tag == tag:
                owner, order, why = ROBOT, 0, "in progress"
            elif tr.status == "human_active":
                owner, order, why = HUMAN, 0, "in progress"
            elif tr.status == "done":
                owner, order, why = "", 0, ""
            elif self.handover_flow and tag in self.handover.queue:
                owner, order, why = ROBOT, self.handover.queue.index(tag), "requested"
            elif self.scenario == STACKING and tag in self.stack_order:
                owner, order, why = ROBOT, self.stack_order.index(tag) + len(self.handover.queue), "planner"
            elif a is not None:
                busy = self.job is not None if a.owner == ROBOT else \
                    any(t.status == "human_active" for t in self.tracks.values())
                owner, order, why = a.owner, max(a.order - (1 if busy else 0), 0), a.why
            else:
                owner, order, why = "", 0, ""
            age = time.time() - getattr(self, "plan_time", time.time())
            objs.append(ObjectTask(tag, owner, tr.bin.tag_id, tr.status, why, order, ok, rreason, tr.lock,
                                   round(max(a.start - age, 0.0), 1) if a else 0.0,
                                   round(max(a.end - age, 0.0), 1) if a else 0.0))
            if owner == HUMAN and tr.status == "pending" and (human_next is None or order < human_next[1]):
                human_next = (tag, order)
        route = []
        active = next((t for t, tr in self.tracks.items() if tr.status == "human_active"), None)
        if active is not None:
            human_next = None
            tr = self.tracks[active]
            if tr.bin.tag_id in self.bin_pos:
                _, carry = self.allocator.human_route(tr.pos, Job(active, tuple(tr.pos), tuple(self.bin_pos[tr.bin.tag_id])))
                route = carry
        elif human_next is not None:
            tr = self.tracks[human_next[0]]
            hand = self._hand_pos()
            start = hand if hand is not None else self.human_rest
            if tr.pos is not None and tr.bin.tag_id in self.bin_pos:
                reach, carry = self.allocator.human_route(
                    start, Job(human_next[0], tuple(tr.pos), tuple(self.bin_pos[tr.bin.tag_id])))
                route = list(reach) + list(carry[1:])
        self.human_next = human_next[0] if human_next else None
        plan = {}
        if self.plan is not None:
            p = self.plan
            plan = {"makespan": round(p.makespan, 1), "human_time": round(p.human_time, 1),
                    "robot_time": round(p.robot_time, 1), "interference": round(float(p.interference), 2),
                    "alpha": self.allocator.cfg.alpha, "human_cap": p.weight, "solve_ms": round(p.solve_ms),
                    "human_waits": len(p.waits)}
        self.publish(Topic.TASK_STATE, TaskState(
            mode=self.mode, objects=objs, active_tag_id=self.job.tag if self.job else None,
            human_next_tag_id=human_next[0] if human_next else None,
            robot_step=(f"handover_{self.handover.phase.value}" if self.job and self.job.step == "handover" else
                        self.job.step) if self.job else
            "homing" if (self.home_goal is not None or self.reset_goal is not None) else "",
            plan=plan, message=self.message,
            human_route=[[round(float(p[0]), 3), round(float(p[1]), 3)] for p in route], trial=self.trials.trial,
            trial_stats=self.trials.snapshot(), scenario=self.scenario,
            stack=self._stack_state() if self.scenario == STACKING else {}))
