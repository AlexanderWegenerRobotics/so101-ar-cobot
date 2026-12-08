"""Metrics for one sim run.

The task metrics (completion time, arm idle, human wait, slowdowns, stops, fallback time, handover duration, request
to release) have one definition and one implementation: task/metrics.py, documented in task/README.md (Metrics).
With the real task node in the pipeline, the row is the task node's own `RunMetrics` row, read at the scenario's end
event (`task_row`). With a stand-in task (test doubles, GoalLoop) only the interventions are computed, from the bus,
with the same `SafetyEpisodes` code (arm counted busy throughout when there is no task/state).

Sim only (ground truth or sim bookkeeping), seconds unless named otherwise:
  window_s           first operator command (or 0) to the scenario's end event (sorting: every cube done;
                     handover: handover goal cleared after release)
  arm_status_<s>_s   arm/state status idle / stopped / moving inside the window (the controller's view)
  mode_<m>_s         time per supervisor mode inside the window
  reach_to_release_s hand at the handover point to gripper open (dwell + gripper), from the sim hand's events
  min_clearance_m    true hand to arm link capsules (ssm.hand_model: joint and forearm spheres, or the palm sphere)
  min_clearance_moving_m  the same, only while the arm moves (any joint above standstill_joint_speed)
  contact_moving_s   time with clearance < 0 while the arm moves (should be 0)
  est_rmse_mm, est_valid_fraction, clock_offset_err_ms, budget_exceeded_fraction, comm_*_ms, hand_*  estimator and
                     stream quality
"""
import csv
import math
from collections import defaultdict

import numpy as np

from controls.kinematics import ARM_JOINTS
from interfaces.messages import ArmState, HandState, LatencyReport, TaskState, Topic
from supervisor.ssm import clearance as ssm_clearance
from supervisor.ssm import hand_geometry
from task.metrics import METRIC_FIELDS, SafetyEpisodes, episode_totals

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
        if self.ssm.hand_model == "joints":
            centers, radii = hand_geometry(self.driver.joints_for(palm), self.ssm)
        else:
            centers, radii = palm[None, :], np.array([self.ssm.hand_radius])
        clearance = ssm_clearance(centers, radii, segs, self.link_radius)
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

    def busy_timeline(self):
        """[(t, robot has a job)] from task/state, or None without a task node."""
        states = [(t, m.active_tag_id is not None) for t, m in self.msgs[Topic.TASK_STATE] if isinstance(m, TaskState)]
        return states or None

    def interventions(self, start, end):
        """Slowdowns, stops and fallback from the recorded SafetyStates, with the task metrics' own code."""
        events = []
        eps = SafetyEpisodes(lambda kind, a, b, note: events.append({"kind": kind, "duration_s": b - a}))
        busy = self.busy_timeline()
        times = [t for t, _ in busy] if busy else []
        for t, msg in self.msgs[Topic.SAFETY]:
            if t > end:
                break
            i = int(np.searchsorted(times, t, side="right")) - 1 if busy else 0
            arm_busy = busy[i][1] if busy and i >= 0 else busy is None
            eps.feed(max(t, start), msg, arm_busy and t >= start)
        eps.close(end)
        return episode_totals(events)

    def summary(self, end_t, completed, end_reason, task_row=None):
        start, end = self.window(end_t)
        ev = self.driver.events
        safety = self.msgs[Topic.SAFETY]
        arm = self.msgs[Topic.ARM_STATE]
        out = {"completed": int(bool(completed)), "end_reason": end_reason, "sim_time_s": round(self.h.now, 2),
               "window_s": round(end - start, 2)}
        if task_row:
            out.update({k: task_row.get(k, "") for k in METRIC_FIELDS})
        else:
            out.update(self.interventions(start, end))
        for status in ("idle", "stopped", "moving"):
            _, s = episodes(arm, start, end, lambda m, st=status: isinstance(m, ArmState) and m.status == st)
            out[f"arm_status_{status}_s"] = round(s, 2)
        for mode in ("normal", "handover_approach", "monitored_stop", "release", "retreat", "fallback"):
            _, s = episodes(safety, start, end, lambda m, md=mode: m.mode == md)
            out[f"mode_{mode}_s"] = round(s, 2)
        released = ev.get("released")
        out["reach_to_release_s"] = round(released - ev["reach_end"], 2) \
            if released is not None and ev.get("reach_end") is not None else ""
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
