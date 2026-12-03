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

The fallback is the ISO 13855 worst case with fixed approach speeds and never less than the fixed S the UPPAAL model
verifies, see fallback_distance.
"""
from dataclasses import dataclass

import numpy as np


def closest_point_on_segment(a, b, p):
    a, b, p = (np.asarray(x, float) for x in (a, b, p))
    ab = b - a
    n = float(ab @ ab)
    t = 0.0 if n < 1e-12 else float(np.clip((p - a) @ ab / n, 0.0, 1.0))
    return a + t * ab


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


def protective_distance(hand_speed, arm_speed, t_react, ssm, z_d):
    v_c = max(hand_speed + arm_speed, ssm.human_speed_min)
    v_h = max(hand_speed, ssm.human_speed_min)
    return (v_c * t_react + v_h * ssm.stopping_time + ssm.stopping_distance + ssm.intrusion_distance
            + z_d + ssm.robot_position_uncertainty)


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
