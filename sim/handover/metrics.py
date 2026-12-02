"""Metrics for one sim run: the Task 5 numbers (arm idle time, human wait time, task completion time, supervisor
slowdowns and stops, handover duration) computed from the bus traffic, plus ground truth safety numbers only the sim
has (true hand-arm clearance while the arm moves) and how good the hand estimate and latency numbers were.

Everything is measured over the task window [start, end]: start = first operator command (or 0), end = task
completion (or the end of the run).

Definitions (seconds unless named otherwise):
  task_time_s        start to completion (sorting: every cube done; handover: handover goal cleared after release)
  arm_idle_s         arm/state status idle inside the window
  arm_stopped_s      arm/state status stopped (safety stop) inside the window
  human_wait_s       the sim person is idle because of the robot (handover: request until the reach is allowed;
                     sorting: nothing to do while human cubes are still pending)
  slowdowns, slow_s  episodes with 0 < speed_scale < 1 and no stop, and their total time
  stops, stop_s      episodes with stop = true, and their total time
  fallback_s         SafetyState.fallback true
  mode_<m>_s         time per supervisor mode
  handover_wait_s    request to MONITORED_STOP (cube ready to take)
  handover_duration_s  handover goal published to gripper open (release)
  handover_total_s   request to handover goal cleared
  reach_to_release_s hand at the handover point to gripper open (dwell + gripper)
  min_clearance_m    true palm sphere to arm link capsules, minus hand_radius and link_radius
  min_clearance_moving_m  the same, only while the arm moves (any joint above standstill_joint_speed)
  contact_moving_s   time with clearance < 0 while the arm moves (should be 0)
"""
import csv
import math
from collections import defaultdict

import numpy as np

from controls.kinematics import ARM_JOINTS
from interfaces.messages import ArmState, HandState, LatencyReport, Topic

ARM_BODIES = ["upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
TOOL_SITE = "gripperframe"
RECORDED = {Topic.SAFETY, Topic.ARM_STATE, Topic.TASK_STATE, Topic.HANDOVER_GOAL, Topic.OPERATOR_COMMAND,
            Topic.HAND_STATE, Topic.LATENCY, Topic.ARM_STATUS}
TIMESERIES = ["t", "palm_x", "palm_y", "palm_z", "tracked", "clearance", "tool_speed", "arm_moving", "speed_scale",
              "stop", "mode", "zone", "min_distance", "protective_distance", "closing_speed", "fallback"]


def segment_distance(p, a, b):
    ab = b - a
    s = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + s * ab)))


def episodes(series, start, end, active, gap=0.5):
    """series: [(t, msg)]. Number of episodes where active(msg) and their total time inside [start, end]."""
    count, total, was = 0, 0.0, False
    for i, (t, msg) in enumerate(series):
        t_next = series[i + 1][0] if i + 1 < len(series) else end
        a, b = max(t, start), min(t_next, t + gap, end)
        on = active(msg)
        if on and not was and start <= t <= end:
            count += 1
        if on and b > a:
            total += b - a
        was = on
    return count, total


class MetricsCollector:
    def __init__(self, harness, driver, stream, ssm, link_radius, rate_hz=100.0):
        self.h = harness
        self.world = harness.world
        self.driver = driver
        self.stream = stream
        self.ssm = ssm
        self.link_radius = link_radius
        self.msgs = defaultdict(list)
        self.est_err = []
        self.est_valid = []
        self.offset_err = []
        self.rows = []
        self.min_clearance = math.inf
        self.min_clearance_moving = math.inf
        self.contact_moving = 0.0
        self.max_speed_near = 0.0
        self.last_tool = None
        m = self.world.model
        self.bodies = [m.body(b).id for b in ARM_BODIES]
        self.parents = [int(m.body_parentid[b]) for b in self.bodies]
        self.dofs = [int(m.jnt_dofadr[m.joint(j).id]) for j in ARM_JOINTS]
        self.site = m.site(TOOL_SITE).id
        self.dt = 1.0 / rate_hz
        harness.bus.tap(self._tap)
        harness.every(rate_hz, self._sample, priority=3)

    def _tap(self, topic, msg):
        t = self.h.now
        if topic in RECORDED:
            self.msgs[topic].append((t, msg))
        if topic == Topic.HAND_STATE and isinstance(msg, HandState) and msg.side == self.driver.side:
            self.est_valid.append(bool(msg.valid))
            if msg.valid and msg.position is not None:
                truth = self.driver.palm_at(self.h.clock.to_sim(msg.stamp))
                self.est_err.append(float(np.linalg.norm(np.asarray(msg.position) - truth)))
        elif topic == Topic.LATENCY and isinstance(msg, LatencyReport) and msg.synced and msg.clock_offset is not None:
            self.offset_err.append(abs(msg.clock_offset - self.stream.true_offset(t)))

    def arm_geometry(self):
        T = self.world.base_from_mujoco()
        d = self.world.data
        segs = [(T * d.xpos[p], T * d.xpos[b]) for b, p in zip(self.bodies, self.parents)]
        segs.append((T * d.xpos[self.bodies[3]], T * d.site_xpos[self.site]))
        return segs, T * d.site_xpos[self.site]

    def _sample(self):
        t = self.h.now
        segs, tool = self.arm_geometry()
        palm = self.driver.palm
        tracked = self.driver.tracked(t)
        clearance = min(segment_distance(palm, a, b) for a, b in segs) - self.ssm.hand_radius - self.link_radius
        speed = 0.0 if self.last_tool is None else float(np.linalg.norm(tool - self.last_tool)) / self.dt
        self.last_tool = tool
        qvel = np.degrees(np.abs(self.world.data.qvel[self.dofs]))
        moving = bool(qvel.max() > self.ssm.standstill_joint_speed)
        self.min_clearance = min(self.min_clearance, clearance)
        if moving:
            self.min_clearance_moving = min(self.min_clearance_moving, clearance)
            if clearance < 0:
                self.contact_moving += self.dt
        if clearance < 0.10:
            self.max_speed_near = max(self.max_speed_near, speed)
        s = self.msgs[Topic.SAFETY][-1][1] if self.msgs[Topic.SAFETY] else None
        self.rows.append([round(t, 4), *np.round(palm, 4).tolist(), int(tracked), round(clearance, 4),
                          round(speed, 4), int(moving),
                          s.speed_scale if s else "", int(s.stop) if s else "", s.mode if s else "",
                          s.zone if s else "", s.min_distance if s else "", s.protective_distance if s else "",
                          s.closing_speed if s else "", int(s.fallback) if s else ""])

    def first(self, topic, pred, after=0.0):
        return next((t for t, m in self.msgs[topic] if t >= after and pred(m)), None)

    def window(self, end_t):
        cmds = self.msgs[Topic.OPERATOR_COMMAND]
        return (cmds[0][0] if cmds else 0.0), end_t

    def summary(self, end_t, completed, end_reason):
        start, end = self.window(end_t)
        ev = self.driver.events
        safety = self.msgs[Topic.SAFETY]
        arm = self.msgs[Topic.ARM_STATE]
        out = {"completed": int(bool(completed)), "end_reason": end_reason, "sim_time_s": round(self.h.now, 2),
               "task_time_s": round(end - start, 2)}
        for status in ("idle", "stopped", "moving"):
            _, s = episodes(arm, start, end, lambda m, st=status: isinstance(m, ArmState) and m.status == st)
            out[f"arm_{status}_s"] = round(s, 2)
        out["human_wait_s"] = round(self.driver.wait_time(start, end), 2)
        n, s = episodes(safety, start, end, lambda m: (not m.stop) and m.speed_scale < 0.999)
        out["slowdowns"], out["slow_s"] = n, round(s, 2)
        n, s = episodes(safety, start, end, lambda m: m.stop)
        out["stops"], out["stop_s"] = n, round(s, 2)
        _, s = episodes(safety, start, end, lambda m: m.fallback)
        out["fallback_s"] = round(s, 2)
        for mode in ("normal", "handover_approach", "monitored_stop", "release", "retreat", "fallback"):
            _, s = episodes(safety, start, end, lambda m, md=mode: m.mode == md)
            out[f"mode_{mode}_s"] = round(s, 2)
        request = ev.get("request")
        goal_t = self.first(Topic.HANDOVER_GOAL, lambda m: m.active)
        ms_t = self.first(Topic.SAFETY, lambda m: m.mode == "monitored_stop", after=goal_t or 0.0) \
            if goal_t is not None else None
        released = ev.get("released")
        cleared = self.first(Topic.HANDOVER_GOAL, lambda m: not m.active, after=goal_t or 0.0) \
            if goal_t is not None else None

        def span(a, b):
            return round(b - a, 2) if a is not None and b is not None else ""
        out["handover_wait_s"] = span(request, ms_t)
        out["handover_duration_s"] = span(goal_t, released)
        out["handover_total_s"] = span(request, cleared)
        out["reach_to_release_s"] = span(ev.get("reach_end"), released)
        out["min_clearance_m"] = round(self.min_clearance, 4) if math.isfinite(self.min_clearance) else ""
        out["min_clearance_moving_m"] = round(self.min_clearance_moving, 4) \
            if math.isfinite(self.min_clearance_moving) else ""
        out["contact_moving_s"] = round(self.contact_moving, 3)
        out["max_tool_speed_near_mps"] = round(self.max_speed_near, 3)
        st = self.stream.stats
        out["hand_frames"] = st["frames"]
        out["hand_loss_rate"] = round(st["lost"] / max(st["frames"], 1), 4)
        out["tracked_fraction"] = round(st["tracked"] / max(st["frames"], 1), 4)
        comm = np.asarray(st["comm"]) if st["comm"] else np.zeros(1)
        out["comm_mean_ms"] = round(1000 * float(comm.mean()), 2)
        out["comm_p95_ms"] = round(1000 * float(np.percentile(comm, 95)), 2)
        out["est_rmse_mm"] = round(1000 * float(np.sqrt(np.mean(np.square(self.est_err)))), 2) if self.est_err else ""
        out["est_valid_fraction"] = round(float(np.mean(self.est_valid)), 4) if self.est_valid else ""
        out["clock_offset_err_ms"] = round(1000 * float(np.mean(self.offset_err)), 3) if self.offset_err else ""
        lat = self.msgs[Topic.LATENCY]
        out["budget_exceeded_fraction"] = round(float(np.mean([m.budget_exceeded for _, m in lat])), 4) if lat else ""
        return out

    def write_timeseries(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(TIMESERIES)
            w.writerows(self.rows)


def write_rows(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
