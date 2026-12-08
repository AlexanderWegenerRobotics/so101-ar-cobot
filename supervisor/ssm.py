"""Velocity based speed and separation monitoring (ISO 10218-2:2025, formerly ISO/TS 15066), as pure functions.

Protective separation distance between the palm sphere and one arm capsule, along the line between their closest
points (unit vector u from the hand to the arm point):

    v_h = v_hand . u              hand speed toward the arm (Kalman)
    v_r = -v_arm . u              arm speed toward the hand (Jacobian at the closest point)
    v_c = v_h + v_r               closing speed

    S_p = max(v_c, v_min) * T_r + max(v_h, v_min) * T_s + S_s + C + Z_d + Z_r

During the reaction time both keep their velocity, so the gap closes by v_c * T_r (a receding arm is credited, which
is what lets a hand follow a moving arm). During the stopping time the hand keeps v_h and the arm's own travel is the
stopping distance S_s (a receding arm is not credited there). Z_d = sigma_factor * hand position std along u.

With ssm.hand_accel_max > 0 (protective_distance_accel) the hand doesn't keep its measured speed: it may speed up
at hand_accel_max up to hand_speed_max until the arm stands still, and the arm may speed up at arm_accel during T_r.

The fallback is the ISO 13855 worst case with fixed approach speeds and never less than the fixed S the UPPAAL model
verifies, see fallback_distance.
"""
from dataclasses import dataclass

import numpy as np

from interfaces.messages import HAND_JOINTS

PALM = HAND_JOINTS.index("palm")
WRIST = HAND_JOINTS.index("wrist")
MIDDLE_METACARPAL = HAND_JOINTS.index("middle_metacarpal")


def closest_point_on_segment(a, b, p):
    a, b, p = (np.asarray(x, float) for x in (a, b, p))
    ab = b - a
    n = float(ab @ ab)
    t = 0.0 if n < 1e-12 else float(np.clip((p - a) @ ab / n, 0.0, 1.0))
    return a + t * ab


def hand_geometry(joints, ssm):
    """Spheres (centers, radii) for one tracked hand (ssm.hand_model joints): every joint with joint_radius, the
    palm joint with palm_radius, and the forearm as spheres of forearm_radius from the wrist back along
    middle_metacarpal -> wrist for forearm_length (the Quest tracks no forearm, so it is extrapolated)."""
    joints = np.asarray(joints, float)
    radii = np.full(len(joints), ssm.joint_radius)
    radii[PALM] = ssm.palm_radius
    back = joints[WRIST] - joints[MIDDLE_METACARPAL]
    n = float(np.linalg.norm(back))
    if n < 1e-6 or ssm.forearm_length <= 0:
        return joints, radii
    count = int(np.ceil(ssm.forearm_length / ssm.forearm_radius)) + 1
    s = np.linspace(0.0, ssm.forearm_length, count)
    forearm = joints[WRIST] + s[:, None] * (back / n)
    return np.vstack([joints, forearm]), np.concatenate([radii, np.full(count, ssm.forearm_radius)])


def segment_distances(a, b, points):
    """Distance of each point to the segment a-b."""
    a, b, points = (np.asarray(x, float) for x in (a, b, points))
    ab = b - a
    n = float(ab @ ab)
    t = np.zeros(len(points)) if n < 1e-12 else np.clip((points - a) @ ab / n, 0.0, 1.0)
    return np.linalg.norm(a + t[:, None] * ab - points, axis=1)


def clearance(centers, radii, segments, link_radius):
    """Smallest sphere surface to link capsule surface distance."""
    return float(min((segment_distances(a, b, centers) - radii).min() for a, b in segments)) - link_radius


def reaction_time(latency, rate_hz, command_latency):
    return latency + 1.0 / rate_hz + command_latency


@dataclass
class Separation:
    distance: float
    direction: np.ndarray
    arm_point: np.ndarray
    hand_speed: float
    arm_speed: float

    @property
    def closing_speed(self):
        return self.hand_speed + self.arm_speed


def separation(hand_pos, hand_vel, arm_point, arm_vel, radii):
    """Surface distance and speeds toward each other for a hand sphere and an arm point (on the capsule axis)."""
    hand_pos, hand_vel, arm_point, arm_vel = (np.asarray(x, float) for x in (hand_pos, hand_vel, arm_point, arm_vel))
    diff = arm_point - hand_pos
    n = float(np.linalg.norm(diff))
    if n < 1e-9:
        return Separation(-radii, np.zeros(3), arm_point, float(np.linalg.norm(hand_vel)),
                          float(np.linalg.norm(arm_vel)))
    u = diff / n
    return Separation(n - radii, u, arm_point, float(hand_vel @ u), float(-arm_vel @ u))


def protective_distance(hand_speed, arm_speed, t_react, ssm, z_d, intrusion=None):
    v_c = max(hand_speed + arm_speed, ssm.human_speed_min)
    v_h = max(hand_speed, ssm.human_speed_min)
    c = ssm.intrusion_distance if intrusion is None else intrusion
    return (v_c * t_react + v_h * ssm.stopping_time + ssm.stopping_distance + c
            + z_d + ssm.robot_position_uncertainty)


def reach(v, t, a_max, v_max):
    """Farthest a point with speed v (toward the other side) gets in time t with |acceleration| <= a_max and
    |speed| <= v_max: v * t + a_max * t^2 / 2 until the speed reaches v_max, then v_max. Never below 0."""
    v = min(v, v_max)
    t1 = max((v_max - v) / a_max, 0.0)
    d = v * t + 0.5 * a_max * t * t if t <= t1 else v * t1 + 0.5 * a_max * t1 * t1 + v_max * (t - t1)
    return max(d, 0.0)


def protective_distance_accel(hand_speed, arm_speed, t_react, age, ssm, z_d, arm_speed_max, arm_age=0.0,
                              intrusion=None):
    """S_p with the hand's acceleration bounded instead of its measured speed held (ssm.hand_accel_max > 0).

    tau = age + T_r + T_s is the time from the hand measurement to the arm standing still. The hand's reach over tau
    is reach(v_h + hand_speed_error, tau, hand_accel_max, v_cap) with v_cap = max(hand_speed_max, that speed): a hand
    measured faster than hand_speed_max keeps its measured speed instead of being clamped down to the cap; the hand
    position is already extrapolated by v_h * age, so that part is taken off. The arm speed is measured arm_age ago
    and the arm pose is that state's: its reach over arm_age + T_r at ssm.arm_accel up to arm_speed_max, then S_s."""
    tau = age + t_react + ssm.stopping_time
    v_h = hand_speed + ssm.hand_speed_error
    human = max(reach(v_h, tau, ssm.hand_accel_max, max(ssm.hand_speed_max, v_h)) - hand_speed * age, 0.0)
    robot = reach(arm_speed, arm_age + t_react, ssm.arm_accel, arm_speed_max)
    c = ssm.intrusion_distance if intrusion is None else intrusion
    return human + robot + ssm.stopping_distance + c + z_d + ssm.robot_position_uncertainty


def fallback_distance(fixed_s, arm_speed, ssm, budget, rate_hz):
    """ISO 13855 approach speed (K = human_speed_fallback, or human_speed_fallback_far with at least far_distance
    when the near value exceeds far_distance), the arm at its full speed toward the hand, the reaction time at the
    latency budget and the fallback position uncertainty. Never below the fixed S."""
    t_r = reaction_time(budget, rate_hz, ssm.command_latency)

    def s(k):
        return (k * (t_r + ssm.stopping_time) + arm_speed * t_r + ssm.stopping_distance + ssm.intrusion_distance
                + ssm.human_position_uncertainty + ssm.robot_position_uncertainty)

    near = s(ssm.human_speed_fallback)
    iso = near if near <= ssm.far_distance else max(s(ssm.human_speed_fallback_far), ssm.far_distance)
    return max(fixed_s, iso)


def speed_from_margin(margin, slow_buffer, hysteresis, stopped):
    """Zone and speed scale from margin = separation - protective distance."""
    if margin < 0.0 or (stopped and margin < hysteresis):
        return 0.0, "stop"
    if margin < slow_buffer:
        return margin / slow_buffer, "slow"
    return 1.0, "clear"
