"""Measure the real arm for the `ssm:` numbers in config/supervisor.yaml: command latency, stopping time, stopping
distance of the gripper and the elbow, top speed and acceleration, and how far the gripper really is from where the
joint angles say it is.

    python -m controls.measure                               latency and stop tests, 10 runs each
    python -m controls.measure --tests latency stop bus position     every test
    python -m controls.measure --speeds 0.05 --runs 1        slow first try
    python -m controls.measure --tests stop --moves pan
    python -m controls.measure --tests bus                   3 minutes of bus timing, the arm holds still
    python -m controls.measure --tests position --runs 1     one round of touching the printed crosses

Talks to the robot directly (no bus, no controller node), with the controller's own planner and trajectory, so the
motion is what the controller would send. Commands go out at the controller's 60 Hz and the encoders are read as fast
as the motor bus allows in between.

- latency: one joint gets a step command; latency is from just before the command is sent to the first sample that
  shows the joint moved. That sample is stamped after its read returns, so the number is an upper bound. The step
  is LATENCY_STEP_DEG because the servos' low position gain leaves a few degrees unanswered at rest (rest_error_deg:
  command minus measured before the step).
- stop: a joint move at the given `max_speed` (speed scale 1) is frozen at its fastest point, the way the controller
  stops (the command holds, the servos catch up). Stopping time is from the freeze to the first sample after which
  the gripper stays within STILL_DISTANCE of where it comes to rest (the last millimeters are a slow creep, they
  count as distance, not time). Stopping distance is the farthest the gripper and the elbow get from where they
  were at the freeze. Speed and acceleration peaks are taken before the freeze.
- bus: the arm holds its pose with the controller's bus traffic (commands at 60 Hz, encoders read at 30 Hz) and
  every call is timed. slow_calls counts the ones above SLOW_CALL.
- position: the torque goes off and, once per run, the jaw tips are held by hand on each cross of the sheet from
  `python -m tools.print_targets` (TARGETS_MM). The distance between two crosses calculated from the joint angles is
  compared with the printed one (distance_error_m, per pair of crosses), and the calculated heights of the crosses,
  which all lie on the flat table, are compared with each other (height_spread_m). No ruler needed: the printer
  sets the true distances. Runs last, the arm stays limp after it.

The motor bus sometimes stalls for up to 0.1 s (sample_gap_max_s). Samples next to a stall carry a late time stamp,
so speed and acceleration peaks of a run with a stall are not reliable; distances are.

Positions come from the joint encoders through the kinematic model. Writes raw.csv (every sample), summary.csv
(one row per run) and results.csv (mean and worst case of every metric) to logs/measure/<time>/ and prints the
results.

Every test starts from the reference pose (all joints 0: upper arm up, forearm forward). Hold the arm close to it
when the script starts and again before pressing Enter at the end: the arm goes limp on disconnect.
"""
import argparse
import csv
import itertools
import math
import time
from pathlib import Path

import numpy as np

from controls.kinematics import ARM_JOINTS, GRIPPER, SO101Kinematics
from controls.planner import Planner, Unreachable
from controls.trajectory import Trajectory
from hardware import load_robot_config, make_robot

ROOT = Path(__file__).resolve().parents[1]
ELBOW_BODY = "lower_arm"
MOVES = {"pan": ({"shoulder_pan": -50.0}, {"shoulder_pan": 50.0}),
         "lift": ({"shoulder_lift": -35.0}, {"shoulder_lift": 25.0}),
         "elbow": ({"elbow_flex": -40.0}, {"elbow_flex": 30.0})}
# Crosses of the position test sheet in mm: (away from the robot, to the robot's left), from the center cross.
TARGETS_MM = {"center": (0.0, 0.0), "near": (-80.0, 0.0), "far": (80.0, 0.0), "left": (0.0, 80.0),
              "right": (0.0, -80.0)}
SEND_PERIOD = 1 / 60
READ_EVERY = 2
SLOW_CALL = 0.010
RETURN_SPEED = 0.05
SETTLE_TIME = 0.5
STOP_FRACTION = 0.5
COLLECT_TIME = 1.0
LATENCY_STEP_DEG = 10.0
LATENCY_COLLECT_TIME = 0.5
MOVED_DEG = 0.3
STILL_DISTANCE = 0.005
SPEED_WINDOW = 0.05
ACCEL_WINDOW = 0.10
POSITION_HOLD_TIME = 0.5
METRICS = ["latency_s", "rest_error_deg", "tool_speed_at_stop", "tool_speed_max", "elbow_speed_max", "tool_accel_max",
           "stopping_time_s", "tool_stopping_distance_m", "elbow_stopping_distance_m", "distance_error_m",
           "height_spread_m", "sample_period_s", "sample_gap_max_s", "send_mean_s", "send_max_s", "send_slow_calls",
           "read_mean_s", "read_max_s", "read_slow_calls"]


def rate(times, values, window):
    """Change of `values` per second over the last `window` seconds, at every sample. 0 until the recording is one
    window long (over a shorter time one encoder tick already reads as a high speed) and right after a gap in the
    samples."""
    earlier = np.searchsorted(times, times - window)
    dt = times - times[earlier]
    change = values - values[earlier]
    size = np.linalg.norm(change, axis=1) if change.ndim > 1 else change
    return np.divide(size, dt, out=np.zeros(len(times)), where=(times - times[0] >= window) & (dt >= window / 2))


def latency_metrics(times, joint, send_time):
    before = joint[times <= send_time][-1]
    change = np.abs(joint - before)
    moved = np.flatnonzero((times > send_time) & (change > MOVED_DEG))
    if len(moved) == 0:
        raise RuntimeError(f"the joint moved only {change.max():.2f} deg after the step command")
    return {"latency_s": times[moved[0]] - send_time, "sample_period_s": float(np.mean(np.diff(times)))}


def stop_metrics(times, tool, elbow, stop_time):
    at_stop = np.flatnonzero(times <= stop_time)[-1]
    moving = np.flatnonzero(np.linalg.norm(tool - tool[-1], axis=1) > STILL_DISTANCE)
    if len(moving) and moving[-1] >= len(times) - 2:
        raise RuntimeError("the arm was still moving at the end of the recording, raise COLLECT_TIME")
    still = moving[-1] + 1 if len(moving) else 0
    tool_speed = rate(times, tool, SPEED_WINDOW)
    elbow_speed = rate(times, elbow, SPEED_WINDOW)
    tool_accel = rate(times, tool_speed, ACCEL_WINDOW)
    before = slice(0, at_stop + 1)
    return {"tool_speed_at_stop": tool_speed[at_stop],
            "tool_speed_max": tool_speed[before].max(),
            "elbow_speed_max": elbow_speed[before].max(),
            "tool_accel_max": tool_accel[before].max(),
            "stopping_time_s": max(times[still] - stop_time, 0.0),
            "tool_stopping_distance_m": np.linalg.norm(tool[at_stop:] - tool[at_stop], axis=1).max(),
            "elbow_stopping_distance_m": np.linalg.norm(elbow[at_stop:] - elbow[at_stop], axis=1).max(),
            "sample_period_s": float(np.mean(np.diff(times))),
            "sample_gap_max_s": np.diff(times).max()}


def position_metrics(touched):
    """Compare the tool positions calculated at the crosses with the printed sheet. `touched` maps every name in
    TARGETS_MM to its calculated tool position (m). One row per pair of crosses, and one for the table height."""
    rows = []
    for a, b in itertools.combinations(TARGETS_MM, 2):
        printed = math.dist(TARGETS_MM[a], TARGETS_MM[b]) / 1000
        calculated = float(np.linalg.norm(touched[a][:2] - touched[b][:2]))
        rows.append({"name": f"{a}-{b}", "printed_m": printed, "calculated_m": calculated,
                     "distance_error_m": abs(calculated - printed)})
    heights = [touched[name][2] for name in TARGETS_MM]
    rows.append({"name": "table_height", "height_spread_m": float(max(heights) - min(heights))})
    return rows


class Rig:
    def __init__(self):
        cfg = load_robot_config()
        self.robot = make_robot("real", cfg)
        self.robot.connect()
        self.kin = SO101Kinematics(cfg.get("sim", {}).get("joint_map", {}))
        self.planner = Planner(self.kin)
        self.elbow_id = self.kin.model.body(ELBOW_BODY).id
        obs = self.read()
        self.q_cmd = self.kin.robot_to_q(obs)
        self.gripper = obs[GRIPPER]
        self.samples = []

    def read(self):
        obs = self.robot.get_observation()
        return {k.removesuffix(".pos"): v for k, v in obs.items() if k.endswith(".pos")}

    def send(self):
        action = {f"{k}.pos": v for k, v in self.kin.q_to_robot(self.q_cmd).items()}
        action[f"{GRIPPER}.pos"] = float(self.gripper)
        self.robot.send_action(action)

    def release(self):
        """Torque off, so the arm can be moved by hand. It stays limp until the end."""
        self.robot.bus.disable_torque()

    def sample(self, phase):
        obs = self.read()
        command = self.kin.q_to_robot(self.q_cmd)
        self.samples.append((time.time(), phase, [command[j] for j in ARM_JOINTS], [obs[j] for j in ARM_JOINTS]))

    def hold(self, seconds, phase):
        end = time.time() + seconds
        while time.time() < end:
            self.sample(phase)

    def q_for(self, joints):
        """Model joint angles for robot joints in degrees, joints not named are 0."""
        return self.kin.robot_to_q({j: joints.get(j, 0.0) for j in ARM_JOINTS})

    def move(self, q_end, speed, stop_fraction=None):
        """Joint move to q_end. With stop_fraction the command freezes at that fraction of the move and the arm is
        recorded for COLLECT_TIME more; returns the time of the freeze."""
        traj = Trajectory([self.planner.joint(self.q_cmd, q_end, speed)])
        stop_time = None
        last = time.time()
        while not traj.done and (stop_time is None or time.time() - stop_time < COLLECT_TIME):
            now = time.time()
            if now - last >= SEND_PERIOD:
                if stop_time is None:
                    self.q_cmd = traj.advance(now - last)
                    if stop_fraction is not None and traj.tau >= stop_fraction:
                        stop_time = now
                self.send()
                last = now
            self.sample("moving" if stop_time is None else "stopped")
        return stop_time

    def points(self, joints):
        """Gripper and elbow position (m) for robot joints in degrees."""
        tool = self.kin.fk(self.kin.robot_to_q(dict(zip(ARM_JOINTS, joints))))[0]
        return tool, self.kin.data.xpos[self.elbow_id].copy()

    def arrays(self):
        times = np.array([s[0] for s in self.samples])
        joints = np.array([s[3] for s in self.samples])
        points = [self.points(j) for j in joints]
        return times, joints, np.array([p[0] for p in points]), np.array([p[1] for p in points])

    def raw_rows(self, tags):
        _, _, tool, elbow = self.arrays()
        for (t, phase, command, measured), p, e in zip(self.samples, tool, elbow):
            yield {**tags, "time": f"{t:.6f}", "phase": phase,
                   **{f"cmd_{j}_deg": round(v, 3) for j, v in zip(ARM_JOINTS, command)},
                   **{f"{j}_deg": round(v, 3) for j, v in zip(ARM_JOINTS, measured)},
                   **{f"tool_{a}": round(v, 5) for a, v in zip("xyz", p)},
                   **{f"elbow_{a}": round(v, 5) for a, v in zip("xyz", e)}}


def measure_latency(rig, joint, step):
    rig.samples = []
    rig.hold(0.1, "before")
    i = ARM_JOINTS.index(joint)
    _, _, command, measured = rig.samples[-1]
    rig.q_cmd[i] += math.radians(step)
    send_time = time.time()
    rig.send()
    rig.hold(LATENCY_COLLECT_TIME, "step")
    times, joints, _, _ = rig.arrays()
    return {"send_time": f"{send_time:.6f}", "rest_error_deg": abs(command[i] - measured[i]),
            **latency_metrics(times, joints[:, i], send_time)}


def measure_stop(rig, move, speed):
    start, end = MOVES[move]
    rig.move(rig.q_for(start), RETURN_SPEED)
    rig.hold(SETTLE_TIME, "settle")
    rig.samples = []
    stop_time = rig.move(rig.q_for(end), speed, STOP_FRACTION)
    times, _, tool, elbow = rig.arrays()
    return {"stop_time": f"{stop_time:.6f}", **stop_metrics(times, tool, elbow, stop_time)}


def measure_position(rig, run, runs):
    """One round of the position test: the jaw tips touch every cross, each is recorded for POSITION_HOLD_TIME."""
    rig.samples = []
    for name in TARGETS_MM:
        input(f"run {run + 1} of {runs}: hold the closed jaw tips on the {name} cross, then press Enter")
        rig.hold(POSITION_HOLD_TIME, name)
    _, _, tool, _ = rig.arrays()
    phases = np.array([s[1] for s in rig.samples])
    return position_metrics({name: tool[phases == name].mean(axis=0) for name in TARGETS_MM})


def measure_bus(rig, seconds):
    calls = []
    for tick in range(int(seconds / SEND_PERIOD)):
        start = time.time()
        rig.send()
        calls.append((start, "send", time.time() - start))
        if tick % READ_EVERY == 0:
            read_start = time.time()
            rig.read()
            calls.append((read_start, "read", time.time() - read_start))
        time.sleep(max(start + SEND_PERIOD - time.time(), 0.0))
    metrics = {}
    for kind in ("send", "read"):
        d = np.array([duration for _, k, duration in calls if k == kind])
        metrics.update({f"{kind}_mean_s": d.mean(), f"{kind}_max_s": d.max(),
                        f"{kind}_slow_calls": int(np.sum(d > SLOW_CALL))})
    return metrics, calls


def write_rows(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def results(summary, keys):
    """Mean and worst case of each metric, per test, name and speed: one row per metric."""
    groups = {}
    for row in summary:
        groups.setdefault((row["test"], row["name"], row["speed"]), []).append(row)
    out = []
    for (test, name, speed), rows in groups.items():
        for key in keys:
            values = [r[key] for r in rows if key in r]
            if values:
                out.append({"test": test, "name": name, "speed": speed, "metric": key, "runs": len(values),
                            "mean": round(float(np.mean(values)), 5), "worst": round(float(np.max(values)), 5)})
    return out


def report(rows):
    group = None
    for row in rows:
        if (row["test"], row["name"], row["speed"]) != group:
            group = (row["test"], row["name"], row["speed"])
            speed = f" at max_speed {row['speed']}" if row["speed"] else ""
            print(f"\n{row['test']} {row['name']}{speed} ({row['runs']} runs)")
        print(f"  {row['metric']:28s} mean {row['mean']:8.4f}   max {row['worst']:8.4f}")


def main():
    parser = argparse.ArgumentParser(description="Measure the real arm's latency, speed, stopping and position error")
    parser.add_argument("--tests", nargs="+", choices=["latency", "stop", "bus", "position"],
                        default=["latency", "stop"])
    parser.add_argument("--moves", nargs="+", choices=list(MOVES), default=list(MOVES))
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.10, 0.175, 0.25],
                        help="max_speed of the goal in m/s, the task node uses 0.25")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=180.0, help="length of the bus test")
    args = parser.parse_args()

    out = ROOT / "logs" / "measure" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    raw, summary = [], []
    rig = Rig()
    try:
        try:
            rig.move(rig.q_for({}), RETURN_SPEED)
        except Unreachable:
            raise SystemExit("the way to the reference pose goes through the table: hold the arm with the upper arm "
                             "up and the forearm forward, then start again")
        if "latency" in args.tests:
            for joint in ARM_JOINTS:
                for run in range(args.runs):
                    tags = {"test": "latency", "name": joint, "speed": "", "run": run}
                    print(f"latency {joint}: run {run + 1} of {args.runs}")
                    summary.append({**tags, **measure_latency(rig, joint, LATENCY_STEP_DEG * (-1) ** run)})
                    raw += rig.raw_rows(tags)
        if "stop" in args.tests:
            for move in args.moves:
                for speed in args.speeds:
                    for run in range(args.runs):
                        tags = {"test": "stop", "name": move, "speed": speed, "run": run}
                        summary.append({**tags, **measure_stop(rig, move, speed)})
                        raw += rig.raw_rows(tags)
                        print(f"stop {move} at {speed}: run {run + 1} of {args.runs}")
            rig.move(rig.q_for({}), RETURN_SPEED)
        if "bus" in args.tests:
            tags = {"test": "bus", "name": "hold", "speed": "", "run": 0}
            metrics, calls = measure_bus(rig, args.seconds)
            summary.append({**tags, **metrics})
            raw += [{**tags, "time": f"{t:.6f}", "phase": kind, "duration_s": round(d, 6)} for t, kind, d in calls]
        if "position" in args.tests:
            input("Position test: hold the arm, it goes limp when you press Enter")
            rig.release()
            for run in range(args.runs):
                tags = {"test": "position", "name": "crosses", "speed": "", "run": run}
                summary += [{**tags, **row} for row in measure_position(rig, run, args.runs)]
                raw += rig.raw_rows(tags)
    finally:
        if raw:
            write_rows(out / "raw.csv", raw)
            write_rows(out / "summary.csv", summary)
            print(f"\nwrote {out}")
        input("Hold the arm, then press Enter to release it")
        rig.robot.disconnect()
    rows = results(summary, METRICS)
    write_rows(out / "results.csv", rows)
    report(rows)
    print(f"\nresults: {out / 'results.csv'}")


if __name__ == "__main__":
    main()
