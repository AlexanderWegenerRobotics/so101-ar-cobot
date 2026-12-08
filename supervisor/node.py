"""Safety supervisor: speed and separation monitoring between the operator's hands and the arm.

Two rules, picked by the mode (supervisor/modes.py, table in docs/interfaces.md):

SSM (NORMAL, HANDOVER_APPROACH, RETREAT), velocity based, ISO 10218-2:2025 (supervisor/ssm.py). Each hand is the
filtered palm from hand/state, predicted to now, with the tracked joints and the forearm as spheres around it
(ssm.hand_model, see hand_spheres); the arm is a capsule of link_radius per moving link. For every hand sphere and
capsule: closest points, the arm point velocity from the Jacobian and the joint velocities (differenced
arm/state), the closing speed along the line between the closest points and the protective distance S_p, with the
sample's own age since capture, T_r = tracking latency + one tick + command latency (see reaction_time) and Z_d
from the Kalman covariance along that line. The pair with the smallest margin d - S_p decides:

    margin < 0 (or < hysteresis while stopped)   stop
    margin < ssm.slow_buffer                     speed_scale = margin / ssm.slow_buffer
    otherwise                                    full speed

Lost hand (ssm.lost_hand_model reachable_set, the default): a hand whose HandState turns invalid (tracking lost,
stale, low confidence, covariance) keeps its last valid palm, and the sphere it could be in grows at the ISO 13855
approach speed (ssm.human_speed_fallback, 2.0 m/s) from that sample's capture time. In SSM it counts as the nearest
point of that sphere approaching at that speed (S_p with v_h = 2.0 m/s, arm speed = its full point speed), so the
arm slows as the grace runs out, and FALLBACK starts once the sphere could be inside its S_p. A hand last seen far
away thus gets a grace of about (distance - S_p) / 2.0 m/s instead of an instant stop. This keeps the human speed
bound of ISO 13855; it is not an ignore rule. A hand that was never valid since startup still means FALLBACK, and
so does a missing or stale hand/state stream (the estimator, not the tracking, failed). ssm.active_hand left /
right (default both) is an operating assumption for the study: the other hand's tracking loss is ignored.

FALLBACK (a lost hand that could be inside S_p, or with lost_hand_model fallback any invalid hand, hand/state
missing or stale, latency budget exceeded, no latency report): the fixed rule the UPPAAL model verifies, unchanged except that S is raised to the ISO 13855 worst
case (ssm.fallback_distance, never below the fixed S). Every hand is the 26 raw joints at its last real detection
and the worst-case clearance is

    d = distance(arm now, hand when last seen) - link_radius - finger_radius - hand_speed * age

    d < S_fb (or < S_fb + hysteresis while stopped)   stop
    d < S_fb + slow_buffer                            speed_scale falls linearly to 0 at S_fb
    no hand seen yet                                  clear

With ssm.enabled false the fixed rule runs with the fixed S all the time (the old supervisor).

MONITORED_STOP and RELEASE (arm confirmed standing still at the handover point): no distance rule, the hand may be
inside S. Arm goals other than opening the gripper or stop are held and reported as rejected on arm/status.
RELEASE comes from a thumb or index tip within handover.handover_radius of the target for handover.release_dwell,
or from a tug: a valid palm within handover.near_radius of the target while the arm (any joint above the standstill
speed) or the gripper (above handover.tug_gripper_speed) is measured moving, i.e. the human pulls the cube. Measured
arm motion with no hand near stops the arm; with the hand near it does not (the stop would also keep the gripper
from opening), the arm keeps holding its commanded pose. SafetyState.release_progress is the fingertip dwell (0..1).

Every mode: arm/state older than arm_max_age, or none yet, means stop. min_distance is the distance the active rule
used; raw_distance is always the raw joint distance without the age term (what the trial log records).
"""
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

from interfaces.config import load_hand_tracking_config, load_handover_config, load_ssm_config
from interfaces.messages import (HAND_JOINTS, ArmGoal, ArmState, GoalStatus, HandoverGoal, HandSample, HandState,
                                 LatencyReport, SafetyState, SupervisorMode, Topic)
from interfaces.node import Node
from supervisor import ssm as ssm_math
from supervisor.modes import STOPPED_MODES, ModeMachine

CONFIG = Path(__file__).resolve().parents[1] / "config" / "supervisor.yaml"
ARM_BODIES = ["upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
PASS_IN_STOP = ("gripper", "stop")
FINGERTIPS = [HAND_JOINTS.index("thumb_tip"), HAND_JOINTS.index("index_tip")]
PALM = HAND_JOINTS.index("palm")
PRUNE = 0.15


def load_config(params=None):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(params or {})
    return cfg


def safe_distance(c):
    t_react = c["latency"] + 1.0 / c["rate_hz"]
    t_stop = c["stop_time"]
    return (c["hand_speed"] * (t_react + t_stop)
            + c["arm_speed"] * t_react
            + c["arm_speed"] * t_stop / 2
            + c["margin"])


def fallback_distance(c, ssm, tracking):
    return ssm_math.fallback_distance(safe_distance(c), c["arm_speed"], ssm, tracking.latency.budget, c["rate_hz"])


class SafetySupervisor(Node):
    name = "supervisor"
    rate_hz = 30.0
    subscribe = [Topic.ARM_GOAL, Topic.ARM_STATE, Topic.HAND, Topic.HAND_STATE, Topic.LATENCY, Topic.HANDOVER_GOAL]

    def setup(self):
        from controls.kinematics import ARM_JOINTS, SO101Kinematics
        from hardware import load_robot_config
        cfg = load_robot_config()
        self.kin = SO101Kinematics(cfg.get("sim", {}).get("joint_map", {}))
        self.arm_joints = ARM_JOINTS
        self.dofs = np.array([self.kin.model.jnt_dofadr[self.kin.model.joint(j).id] for j in ARM_JOINTS])
        self.bodies = [self.kin.model.body(b).id for b in ARM_BODIES]
        self.parents = [self.kin.model.body_parentid[b] for b in self.bodies]
        self.gripper_body = self.kin.model.body("gripper").id
        self.cfg = c = load_config(self.params)
        self.ssm = load_ssm_config(self.params.get("ssm"))
        self.tracking = load_hand_tracking_config(self.params.get("hand_tracking"))
        self.handover = load_handover_config(self.params.get("handover"))
        self.rate_hz = float(c["rate_hz"])
        self.S = safe_distance(c)
        self.S_fallback = fallback_distance(c, self.ssm, self.tracking)
        self.slow_buffer = c["slow_buffer"]
        self.hysteresis = c["hysteresis"]
        self.radii = c["link_radius"] + c["finger_radius"]
        self.ssm_radii = c["link_radius"] + self.ssm.hand_radius
        self.link_radius = c["link_radius"]
        self.hand_speed = c["hand_speed"]
        self.arm_max_age = c["arm_max_age"]
        self.enabled = c["enabled"]
        self.modes = ModeMachine(self.ssm, self.handover)
        self.arm_state = None
        self.arm_time = None
        self.dq = None
        self.joint_speed = None
        self.gripper_speed = None
        self.hands = {}
        self.hand_states = {}
        self.last_valid = {}
        self.lost = {}
        self.fallback_since = None
        self.fallback_cause = ""
        self.seen = set()
        self.raw_recv = None
        self.latency = None
        self.latency_time = None
        self.zone = "clear"
        self.mode = SupervisorMode.NORMAL
        self.stopped = False
        self.zone_since = time.time()
        self.log.info(f"safety supervisor: fixed S = {self.S:.3f} m, fallback S = {self.S_fallback:.3f} m, "
                      f"SSM {'on' if self.ssm.enabled else 'off'}, lost hand model {self.ssm.lost_hand_model}"
                      + ("" if self.ssm.active_hand == "both" else
                         f", active hand {self.ssm.active_hand} (other hand's tracking loss ignored)")
                      + ("" if self.enabled else " (DISABLED, monitoring only)"))

    def _fk(self, joints):
        d = self.kin.data
        d.qpos[self.kin.qadr] = self.kin.robot_to_q(joints)
        mujoco.mj_kinematics(self.kin.model, d)
        return d

    def arm_points(self, joints):
        d = self._fk(joints)
        pts = []
        for b, parent in zip(self.bodies, self.parents):
            a, c = d.xpos[parent], d.xpos[b]
            pts += [a + s * (c - a) for s in np.linspace(0, 1, 5)]
        g, tip = d.xpos[self.gripper_body], d.site_xpos[self.kin.site]
        pts += [g + s * (tip - g) for s in np.linspace(0, 1, 4)]
        return np.array(pts)

    def capsules(self, joints):
        """Link capsule axes (a, b) and the body each is fixed to, in the current pose."""
        d = self._fk(joints)
        caps = [(d.xpos[p].copy(), d.xpos[b].copy(), p) for b, p in zip(self.bodies, self.parents)]
        caps.append((d.xpos[self.gripper_body].copy(), d.site_xpos[self.kin.site].copy(), self.gripper_body))
        return caps

    def point_velocity(self, point, body):
        """Velocity of a point fixed to body, from the Jacobian and the estimated joint velocities (after _fk)."""
        if self.dq is None:
            return np.zeros(3)
        mujoco.mj_comPos(self.kin.model, self.kin.data)
        jacp = np.zeros((3, self.kin.model.nv))
        mujoco.mj_jac(self.kin.model, self.kin.data, jacp, None, np.asarray(point, float), body)
        return jacp[:, self.dofs] @ self.dq

    def tool_position(self, joints):
        return self._fk(joints).site_xpos[self.kin.site].copy()

    def worst_case(self, now):
        arm = self.arm_points(self.arm_state.joints)
        best, raw = None, None
        for joints, seen in self.hands.values():
            gap = float(np.linalg.norm(arm[:, None, :] - joints[None, :, :], axis=2).min()) - self.radii
            d = gap - self.hand_speed * (now - seen)
            if best is None or d < best[0]:
                best = (d, now - seen)
            raw = gap if raw is None else min(raw, gap)
        return best[0], best[1], raw

    def hand_now(self, state, now):
        dt = max(now - state.stamp, 0.0)
        return np.asarray(state.position, float) + np.asarray(state.velocity, float) * dt

    def fresh(self, state, now):
        return now - state.stamp <= self.tracking.validity.max_sample_age + 1.0 / self.rate_hz

    def invalid_reason(self, state):
        """Why a (fresh) HandState can't be used, or '' if it can."""
        if not state.valid or state.position is None or state.velocity is None:
            return state.reason or "no position"
        std = state.position_std()
        if std is None or std > self.tracking.validity.max_position_std:
            return "covariance"
        return ""

    def latency_problem(self, now):
        lat = self.latency
        if lat is None or now - self.latency_time > 3.0 / self.tracking.latency.publish_hz:
            return "no latency report"
        if lat.budget_exceeded or lat.total_mean is None:
            return "latency budget exceeded" + (f" (mean {lat.total_mean * 1000:.0f} ms)" if lat.total_mean else "")
        return ""

    def degraded(self, now):
        """Why SSM can't be trusted right now, or '' if it can. Also fills self.lost with the hands covered by the
        reachable set: side -> (reason, last valid HandState, capture time of its newest sample)."""
        self.lost = {}
        why = self.latency_problem(now)
        if why:
            return why
        for side in sorted(self.seen):
            if side not in self.hand_states:
                return f"no hand state ({side})"
            state, _ = self.hand_states[side]
            if not self.fresh(state, now):
                return f"hand state stale ({side})"
            reason = self.invalid_reason(state)
            if not reason:
                continue
            if self.ssm.active_hand != "both" and side != self.ssm.active_hand:
                continue
            if self.ssm.lost_hand_model == "reachable_set" and side in self.last_valid:
                last = self.last_valid[side]
                self.lost[side] = (reason, last, last.stamp - (last.sample_age or 0.0))
                continue
            if reason == "covariance":
                return f"hand covariance too large ({side})"
            return f"hand invalid ({side}: {reason})"
        if self.lost:
            t_r = self.reaction_time()
            caps = self.capsules(self.arm_state.joints) if self.arm_state is not None else []
            for side, (reason, last, captured) in sorted(self.lost.items()):
                best = self.lost_hand_margin(last, captured, now, caps, t_r)
                if best is not None and best[0] < 0.0:
                    return (f"hand invalid ({side}: {reason}), lost {now - captured:.2f} s, could be "
                            f"{max(best[1], 0.0):.2f} m from the arm, inside S_p {best[2]:.2f} m")
        return ""

    def lost_hand_margin(self, last, captured, now, caps, t_r):
        """Reachable set of a lost hand against the arm: (margin, distance, S_p, closing speed) of the worst capsule.
        The sphere around the last valid palm grows at human_speed_fallback since the sample's capture time; its
        nearest point approaches at that speed, the arm point at its full speed (any direction)."""
        k = self.ssm.human_speed_fallback
        p = np.asarray(last.position, float)
        z_d = max(self.ssm.sigma_factor * (last.position_std() or 0.0), 0.0)
        best = None
        for a, b, body in caps:
            q = ssm_math.closest_point_on_segment(a, b, p)
            arm_speed = float(np.linalg.norm(self.point_velocity(q, body)))
            dist = float(np.linalg.norm(q - p)) - self.ssm_radii - k * max(now - captured, 0.0)
            s_p = ssm_math.protective_distance(k, arm_speed, t_r, self.ssm, z_d)
            margin = dist - s_p
            if best is None or margin < best[0]:
                best = (margin, dist, s_p, k + arm_speed)
        return best

    def ssm_check(self, now):
        """Most critical hand / capsule pair: (margin, distance, S_p, closing speed, hand_stamp, note), None without
        hands. Valid hands with their Kalman state, lost hands with their reachable set (see lost_hand_margin)."""
        t_r = self.reaction_time()
        caps = self.capsules(self.arm_state.joints)
        best = None
        for side in sorted(self.seen):
            if side in self.lost:
                reason, last, captured = self.lost[side]
                m = self.lost_hand_margin(last, captured, now, caps, t_r)
                if m is not None and (best is None or m[0] < best[0]):
                    best = (*m, last.recv_stamp, f"{side} hand lost {now - captured:.2f} s ({reason}), reachable set")
                continue
            state, _ = self.hand_states[side]
            if self.invalid_reason(state):
                continue
            v = np.asarray(state.velocity, float)
            centers, radii, intrusion = self.hand_spheres(side, state, now)
            for a, b, body in caps:
                d = ssm_math.segment_distances(a, b, centers) - radii
                for i in np.flatnonzero(d <= d.min() + PRUNE):
                    p = centers[i]
                    q = ssm_math.closest_point_on_segment(a, b, p)
                    sep = ssm_math.separation(p, v, q, self.point_velocity(q, body), self.link_radius + radii[i])
                    z_d = self.ssm.sigma_factor * (state.position_std(sep.direction) if sep.direction.any()
                                                   else state.position_std())
                    if self.ssm.hand_accel_max > 0:
                        s_p = ssm_math.protective_distance_accel(
                            sep.hand_speed, sep.arm_speed, t_r, self.sample_age(state, now), self.ssm, z_d,
                            self.cfg["arm_speed"], max(now - self.arm_time, 0.0), intrusion)
                    else:
                        s_p = ssm_math.protective_distance(sep.hand_speed, sep.arm_speed, t_r, self.ssm, z_d,
                                                           intrusion)
                    margin = sep.distance - s_p
                    if best is None or margin < best[0]:
                        best = (margin, sep.distance, s_p, sep.closing_speed, state.recv_stamp, "")
        return best

    def reaction_time(self):
        """T_r after the hand position: the Quest tracking delay (not visible in the stamps), one supervisor tick and
        the command latency. Comm and processing are not in it: the hand is predicted to now from each sample's own
        capture time (sample_age), so they are already accounted for per sample."""
        return ssm_math.reaction_time(self.latency.tracking_latency, self.rate_hz, self.ssm.command_latency)

    @staticmethod
    def sample_age(state, now):
        """Time since the capture of the newest sample in state (estimator age plus the time since its output)."""
        return max(now - state.stamp, 0.0) + max(state.sample_age or 0.0, 0.0)

    def hand_spheres(self, side, state, now):
        """(centers, radii, intrusion distance C) of a valid hand: with ssm.hand_model joints the newest raw joints
        moved along with the filtered palm (latency compensated like the palm) plus the forearm, see
        ssm.hand_geometry; the palm sphere of ssm.hand_radius with ssm.intrusion_distance otherwise, or when no recent
        raw sample with all joints is there."""
        palm = self.hand_now(state, now)
        raw = self.hands.get(side)
        if (self.ssm.hand_model == "joints" and raw is not None and len(raw[0]) == len(HAND_JOINTS)
                and now - raw[1] <= self.tracking.validity.max_sample_age + 1.0 / self.rate_hz):
            centers, radii = ssm_math.hand_geometry(raw[0] + (palm - raw[0][PALM]), self.ssm)
            return centers, radii, self.ssm.joint_intrusion_distance
        return palm[None, :], np.array([self.ssm.hand_radius]), self.ssm.intrusion_distance

    def hand_arm_distance(self, now):
        """Smallest hand (hand_spheres) to arm capsule surface distance over the valid hands (for the log in the stopped
        modes, where no S_p is used), None without a valid hand."""
        if self.arm_state is None:
            return None
        caps = self.capsules(self.arm_state.joints)
        best = None
        for side, (state, _) in self.hand_states.items():
            if not self.fresh(state, now) or self.invalid_reason(state):
                continue
            centers, radii, _ = self.hand_spheres(side, state, now)
            d = ssm_math.clearance(centers, radii, [(a, b) for a, b, _ in caps], self.link_radius)
            best = d if best is None else min(best, d)
        return best

    def handover_hands(self, now):
        """(side, HandState) of the valid, fresh hands that may take the cube (the goal's side, or any), only while
        the latency is fine."""
        if self.modes.goal is None or self.latency_problem(now):
            return []
        side = self.modes.goal.side
        return [(s, st) for s, (st, _) in sorted(self.hand_states.items())
                if not (side and s != side) and self.fresh(st, now) and not self.invalid_reason(st)]

    def fingertips(self, side, state, now):
        """Thumb and index tip of the newest raw sample, moved along with the filtered palm (latency compensated
        like the palm), or None without a recent raw sample with joints."""
        raw = self.hands.get(side)
        if raw is None or now - raw[1] > self.tracking.validity.max_sample_age + 1.0 / self.rate_hz:
            return None
        joints = raw[0]
        if len(joints) <= max(FINGERTIPS):
            return None
        shift = self.hand_now(state, now) - joints[PALM]
        return joints[FINGERTIPS] + shift

    def fingertip_distance(self, now):
        """Smallest thumb / index tip distance to the handover target over the handover hands, or None."""
        target = np.asarray(self.modes.goal.target.pos, float) if self.modes.goal is not None else None
        best = None
        for side, state in self.handover_hands(now):
            tips = self.fingertips(side, state, now)
            if tips is None:
                continue
            d = float(np.linalg.norm(tips - target, axis=1).min())
            best = d if best is None else min(best, d)
        return best

    def hand_at_target(self, now):
        """A valid hand still at the handover point on this tick: a fingertip within handover_radius or the palm
        within near_radius (a tug)."""
        if self.modes.goal is None:
            return False
        tips = self.fingertip_distance(now)
        palm = self.palm_distance(now)
        return ((tips is not None and tips <= self.handover.handover_radius)
                or (palm is not None and palm <= self.handover.near_radius))

    def palm_distance(self, now):
        """Smallest filtered palm distance to the handover target over the handover hands, or None."""
        target = np.asarray(self.modes.goal.target.pos, float) if self.modes.goal is not None else None
        ds = [float(np.linalg.norm(self.hand_now(st, now) - target)) for _, st in self.handover_hands(now)]
        return min(ds) if ds else None

    def on_arm_state(self, msg, now):
        if self.arm_state is not None:
            dt = msg.stamp - self.arm_state.stamp
            if dt > 1e-4:
                q_old = self.kin.robot_to_q(self.arm_state.joints)
                self.dq = (self.kin.robot_to_q(msg.joints) - q_old) / dt
                self.joint_speed = max(abs(msg.joints[j] - self.arm_state.joints[j]) for j in self.arm_joints) / dt
                g_new, g_old = msg.joints.get("gripper"), self.arm_state.joints.get("gripper")
                self.gripper_speed = None if g_new is None or g_old is None else (g_new - g_old) / dt
        self.arm_state, self.arm_time = msg, now

    def step(self):
        now = time.time()
        goals = []
        for topic, msg in self.sub.drain():
            if topic == Topic.ARM_GOAL and isinstance(msg, ArmGoal):
                goals.append(msg)
            elif topic == Topic.ARM_STATE and isinstance(msg, ArmState):
                self.on_arm_state(msg, now)
            elif topic == Topic.HAND and isinstance(msg, HandSample):
                if msg.recv_stamp is not None:
                    self.raw_recv = msg.recv_stamp if self.raw_recv is None else max(self.raw_recv, msg.recv_stamp)
                if msg.tracked and msg.joints:
                    self.hands[msg.side] = (np.asarray(msg.joints, float), now)
                    self.seen.add(msg.side)
            elif topic == Topic.HAND_STATE and isinstance(msg, HandState):
                self.hand_states[msg.side] = (msg, now)
                if msg.valid:
                    self.seen.add(msg.side)
                    if not self.invalid_reason(msg):
                        self.last_valid[msg.side] = msg
            elif topic == Topic.LATENCY and isinstance(msg, LatencyReport):
                self.latency, self.latency_time = msg, now
            elif topic == Topic.HANDOVER_GOAL and isinstance(msg, HandoverGoal):
                note = self.modes.on_goal(msg)
                if note:
                    self.log.info(note)

        arm_ok = self.arm_state is not None and now - self.arm_time <= self.arm_max_age
        why = self.degraded(now) if self.ssm.enabled else ""
        moving = arm_ok and self.joint_speed is not None and self.joint_speed >= self.ssm.standstill_joint_speed
        still = arm_ok and self.joint_speed is not None and not moving
        idle = arm_ok and self.arm_state.goal_id is None
        at_target = (arm_ok and idle and self.modes.goal is not None and np.linalg.norm(
            self.tool_position(self.arm_state.joints) - np.asarray(self.modes.goal.target.pos, float))
            <= self.ssm.handover_position_tolerance)
        gripper = self.arm_state.joints.get("gripper") if arm_ok else None
        tips = self.fingertip_distance(now) if self.modes.goal is not None else None
        palm = self.palm_distance(now) if self.modes.goal is not None else None
        near = palm is not None and palm <= self.handover.near_radius
        gripper_moving = (arm_ok and self.gripper_speed is not None
                          and abs(self.gripper_speed) >= self.handover.tug_gripper_speed)
        tug = near and (moving or gripper_moving)
        before = self.modes.base
        mode = self.modes.step(now, bool(why), at_target, still,
                               tips is not None and tips <= self.handover.handover_radius,
                               gripper is not None and gripper > self.ssm.gripper_open_threshold, tug)
        if before == SupervisorMode.MONITORED_STOP and self.modes.base == SupervisorMode.RELEASE:
            cause = self.modes.release_cause
            detail = {"fingertips": f"fingertip {tips:.3f} m from the target for {self.handover.release_dwell:.1f} s"
                      if tips is not None else "fingertips",
                      "tug": (f"tug: palm {palm:.3f} m from the target, arm {self.joint_speed or 0.0:.1f} deg/s, "
                              f"gripper {self.gripper_speed or 0.0:+.0f}/s") if palm is not None else "tug",
                      "gripper open": f"gripper opened to {gripper:.0f}" if gripper is not None else "gripper open"}
            self.log.info(f"release triggered by {cause}: {detail.get(cause, cause)}")
        if mode != self.mode:
            if mode == SupervisorMode.FALLBACK:
                self.fallback_since, self.fallback_cause = now, why
            elif self.mode == SupervisorMode.FALLBACK and self.fallback_since is not None:
                self.log.info(f"fallback ended after {now - self.fallback_since:.2f} s (cause: {self.fallback_cause})")
                self.fallback_since = None
            self.log.info(f"mode {self.mode.value} -> {mode.value}" + (f" ({why})" if why else ""))
            self.mode = mode

        for goal in goals:
            held = self.held_reason(goal, mode, now) if self.enabled and mode in STOPPED_MODES else ""
            if held:
                self.log.info(f"holding {goal.kind} goal {goal.goal_id} in {mode.value} ({held})")
                self.publish(Topic.ARM_STATUS, GoalStatus(goal.goal_id, "rejected", reason=held))
            else:
                self.publish(Topic.ARM_COMMAND, goal)

        dist, raw, s_p, closing, hand_stamp = None, None, None, None, None
        fallback = self.ssm.enabled and mode == SupervisorMode.FALLBACK
        progress = None
        if arm_ok and self.hands:
            d_floor, age, raw = self.worst_case(now)
        if not arm_ok:
            scale, zone, reason = 0.0, "stop", "no arm state"
        elif mode in STOPPED_MODES:
            dist = self.hand_arm_distance(now)
            progress = round(self.modes.dwell_progress(now), 3) if mode == SupervisorMode.MONITORED_STOP else 1.0
            hold_stop = moving and not near
            scale, zone = (0.0, "stop") if hold_stop else (1.0, "clear")
            where = (f", fingertip {tips:.3f} m" if tips is not None else "") + (
                f", palm {palm:.3f} m from the target" if palm is not None else ", no hand at the target")
            if hold_stop:
                reason = f"{mode.value}: arm moving {self.joint_speed:.1f} deg/s" + where
            elif moving:
                reason = f"{mode.value}: arm pulled {self.joint_speed:.1f} deg/s with the hand at the cube" + where
            else:
                reason = f"{mode.value}: arm holding" + where
        elif self.ssm.enabled and not fallback:
            best = self.ssm_check(now)
            if best is None:
                scale, zone, reason = 1.0, "clear", ""
            else:
                margin, dist, s_p, closing, hand_stamp, note = best
                scale, zone = ssm_math.speed_from_margin(margin, self.ssm.slow_buffer, self.ssm.hysteresis,
                                                         self.stopped)
                reason = (f"hand {dist:.2f} m from the arm, S_p {s_p:.2f} m, closing {closing:+.2f} m/s"
                          + (f", {note}" if note else ""))
        else:
            S = self.S_fallback if fallback else self.S
            s_p = S if fallback else None
            if not self.hands:
                scale, zone, reason = 1.0, "clear", why
            else:
                dist = d_floor
                reason = (f"hand {dist:.2f} m from the arm"
                          + (f", not seen for {age:.1f} s" if age > 2.0 / self.rate_hz else "")
                          + (f", fallback: {why}" if fallback else ""))
                if dist < S or (self.stopped and dist < S + self.hysteresis):
                    scale, zone = 0.0, "stop"
                elif dist < S + self.slow_buffer:
                    scale, zone = (dist - S) / self.slow_buffer, "slow"
                else:
                    scale, zone = 1.0, "clear"
        if dist is None and raw is not None:
            dist_log = raw
        else:
            dist_log = dist
        if hand_stamp is None:
            hand_stamp = self.newest_input()
        self.stopped = zone == "stop"
        if zone != self.zone:
            held = now - self.zone_since
            self.log.info(f"zone {self.zone} -> {zone} (hand-arm {dist_log if dist_log is not None else float('nan'):.3f} m, "
                          f"{held:.1f} s in {self.zone}, {mode.value})" + (f": {reason}" if zone != "clear" else ""))
            self.zone, self.zone_since = zone, now
        stop = zone == "stop"
        if not self.enabled:
            scale, stop = 1.0, False
        self.publish(Topic.SAFETY, SafetyState(
            speed_scale=round(float(np.clip(scale, 0.0, 1.0)), 3), stop=stop, zone=zone, reason=reason,
            min_distance=None if dist is None else round(float(dist), 4),
            raw_distance=None if raw is None else round(float(raw), 4),
            mode=mode.value, protective_distance=None if s_p is None else round(float(s_p), 4),
            closing_speed=None if closing is None else round(float(closing), 4),
            fallback=fallback, hand_stamp=hand_stamp, release_progress=progress, stamp=now))

    def newest_input(self):
        """Bridge receive time of the newest hand data this output accounts for, in any mode (raw samples included, so
        processing latency is measured in FALLBACK and while tracking is lost too)."""
        stamps = [s.recv_stamp for s, _ in self.hand_states.values() if s.recv_stamp is not None]
        if self.raw_recv is not None:
            stamps.append(self.raw_recv)
        return max(stamps) if stamps else None

    def held_reason(self, goal, mode, now):
        """Why a goal is held in monitored_stop / release, or '' if it goes through. Only stop and opening the gripper
        pass, and opening the gripper only in release with the hand still at the handover point on this tick (the
        dwell is not enough: the hand may have left since). The task resends a goal held for the hand."""
        if not self.passes_stop(goal):
            return mode.value
        if goal.kind == "gripper" and (mode != SupervisorMode.RELEASE or not self.hand_at_target(now)):
            return "hand not at the handover point"
        return ""

    def passes_stop(self, goal):
        if goal.kind == "stop":
            return True
        if goal.kind != "gripper" or goal.gripper is None:
            return False
        current = self.arm_state.joints.get("gripper") if self.arm_state is not None else None
        return current is None or goal.gripper >= current
