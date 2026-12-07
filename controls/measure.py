"""Measure the real arm for the `ssm:` numbers in config/supervisor.yaml: command latency, stopping time, stopping
distance of the gripper and the elbow, top speed and acceleration.

    python -m controls.measure                               every test, 10 runs each
    python -m controls.measure --speeds 0.05 --runs 1        slow first try
    python -m controls.measure --tests stop --moves pan

Talks to the robot directly (no bus, no controller node), with the controller's own planner and trajectory, so the
motion is what the controller would send. Commands go out at the controller's 60 Hz and the encoders are read as fast
as the motor bus"""Measure the real arm for the `ssm:` numbers in config/supervisor.yaml: command latency, stopping time, stopping
distance of the gripper and the elbow, top speed and acceleration.

    python -m controls.measure                               every test, 10 runs each
    python -m controls.measure --speeds 0.05 --runs 1        slow first try
    python -m controls.measure --tests stop --moves pan

Talks to the robot directly (no bus, no controller node), with the controller's own planner and trajectory, so the
motion is what the controller would send. Commands go out at the controller's 60 Hz and the encoders are read as fast
as the motor bus allows in between.

- latency: one joint gets a step command; latency is from just before the command is sent to the first sample that
  shows the joint moved. That sample is stamped after its read returns, so the number is an upper bound. The step
  is LATENCY_STEP_DEG because the servos' low position gain leaves a few degrees unanswered at rest (rest_error_deg:
  command minus measured before the step).
- stop: a joint move at the given `max_speed` (speed scale 1) is frozen at its fastest point, the way the controller
  stops (the command holds, the servos catch up). Stopping time is from the freeze to the first sample after which
  no joint leaves STILL_DEG of its final position. Stopping distance is the farthest the gripper and the elbow get
  from where they were at the freeze. Speed and acceleration peaks are taken before the freeze.

Positions come from the joint encoders through the kinematic model. Writes raw.csv (every sample) and summary.csv
(one row per run) to logs/measure/<time>/ and prints mean and worst case.

Hold the arm upright when it starts and again before pressing Enter at the end: the arm goes limp on disconnect.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from controls.kinematics import ARM_JOINTS, GRIPPER, SO101Kinematics
from controls.planner import Planner
from controls.trajectory import Trajectory
from hardware import load_robot_config, make_robot

ROOT = Path(__file__).resolve().parents[1]
ELBOW_BODY = "lower_arm"
MOVES = {"pan": ({"shoulder_pan": -50.0}, {"shoulder_pan": 50.0}),
         "lift": ({"shoulder_lift": -35.0}, {"shoulder_lift": 25.0}),
         "elbow": ({"elbow_flex": -40.0}, {"elbow_flex": 30.0})}
SEND_PERIOD = 1 / 60
RETURN_SPEED = 0.05
SETTLE_TIME = 0.5
STOP_FRACTION = 0.5
COLLECT_TIME = 1.0
LATENCY_STEP_DEG = 10.0
LATENCY_COLLECT_TIME = 0.5
MOVED_DEG = 0.3
STILL_DEG = 0.3
SPEED_WINDOW = 0.05
ACCEL_WINDOW = 0.10


def rate(times, values, window):
    """Change of `values` per second over the last `window` seconds, at every sample. 0 until the recording is one
    window long: over a shorter time one encoder tick already reads as a high speed."""
    earlier = np.searchsorted(times, times - window)
    dt = times - times[earlier]
    change = values - values[earlier]
    size = np.linalg.norm(change, axis=1) if change.ndim > 1 else change
    return np.divide(size, dt, out=np.zeros(len(times)), where=times - times[0] >= window)


def latency_metrics(times, joint, send_time):
    before = joint[times <= send_time][-1]
    change = np.abs(joint - before)
    moved = np.flatnonzero((times > send_time) & (change > MOVED_DEG))
    if len(moved) == 0:
        raise RuntimeError(f"the joint moved only {change.max():.2f} deg after the step command")
    return {"latency_s": times[moved[0]] - send_time, "sample_period_s": float(np.mean(np.diff(times)))}


def stop_metrics(times, joints, tool, elbow, stop_time):
    at_stop = np.flatnonzero(times <= stop_time)[-1]
    moving = np.flatnonzero(np.any(np.abs(joints - joints[-1]) > STILL_DEG, axis=1))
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
            "sample_period_s": float(np.mean(np.diff(times)))}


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
    return {"stop_time": f"{stop_time:.6f}", **stop_metrics(*rig.arrays(), stop_time)}


def write_rows(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def report(summary, keys):
    """Mean and worst case of each metric, per test, name and speed."""
    groups = {}
    for row in summary:
        groups.setdefault((row["test"], row["name"], row["speed"]), []).append(row)
    for (test, name, speed), rows in groups.items():
        print(f"\n{test} {name}" + (f" at max_speed {speed}" if speed else "") + f" ({len(rows)} runs)")
        for key in keys:
            values = [r[key] for r in rows if key in r]
            if values:
                print(f"  {key:28s} mean {np.mean(values):8.4f}   max {np.max(values):8.4f}")


def main():
    parser = argparse.ArgumentParser(description="Measure the real arm's latency, speed and stopping behaviour")
    parser.add_argument("--tests", nargs="+", choices=["latency", "stop"], default=["latency", "stop"])
    parser.add_argument("--moves", nargs="+", choices=list(MOVES), default=list(MOVES))
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.10, 0.175, 0.25],
                        help="max_speed of the goal in m/s, the task node uses 0.25")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    out = ROOT / "logs" / "measure" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    raw, summary = [], []
    rig = Rig()
    try:
        if "latency" in args.tests:
            rig.move(rig.q_for({}), RETURN_SPEED)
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
    finally:
        if raw:
            write_rows(out / "raw.csv", raw)
            write_rows(out / "summary.csv", summary)
            print(f"\nwrote {out}")
        input("Hold the arm, then press Enter to release it")
        rig.robot.disconnect()
    report(summary, ["latency_s", "rest_error_deg", "tool_speed_at_stop", "tool_speed_max", "elbow_speed_max", "tool_accel_max",
                     "stopping_time_s", "tool_stopping_distance_m", "elbow_stopping_distance_m", "sample_period_s"])


if __name__ == "__main__":
    main() allows in between.

- latency: one joint gets a step command; latency is from just before the command is sent to the first sample that
  shows the joint moved. That sample is stamped after its read returns, so the number is an upper bound. The step
  is LATENCY_STEP_DEG because the servos' low position gain leaves a few degrees unanswered at rest (rest_error_deg:
  command minus measured before the step).
- stop: a joint move at the given `max_speed` (speed scale 1) is frozen at its fastest point, the way the controller
  stops (the command holds, the servos catch up). Stopping time is from the freeze to the first sample after which
  no joint leaves STILL_DEG of its final position. Stopping distance is the farthest the gripper and the elbow get
  from where they were at the freeze. Speed and acceleration peaks are taken before the freeze.

Positions come from the joint encoders through the kinematic model. Writes raw.csv (every sample) and summary.csv
(one row per run) to logs/measure/<time>/ and prints mean and worst case.

Hold the arm upright when it starts and again before pressing Enter at the end: the arm goes limp on disconnect.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from controls.kinematics import ARM_JOINTS, GRIPPER, SO101Kinematics
from controls.planner import Planner
from controls.trajectory import Trajectory
from hardware import load_robot_config, make_robot

ROOT = Path(__file__).resolve().parents[1]
ELBOW_BODY = "lower_arm"
MOVES = {"pan": ({"shoulder_pan": -50.0}, {"shoulder_pan": 50.0}),
         "lift": ({"shoulder_lift": -35.0}, {"shoulder_lift": 25.0}),
         "elbow": ({"elbow_flex": -40.0}, {"elbow_flex": 30.0})}
SEND_PERIOD = 1 / 60
RETURN_SPEED = 0.05
SETTLE_TIME = 0.5
STOP_FRACTION = 0.5
COLLECT_TIME = 1.0
LATENCY_STEP_DEG = 10.0
LATENCY_COLLECT_TIME = 0.5
MOVED_DEG = 0.3
STILL_DEG = 0.3
SPEED_WINDOW = 0.05
ACCEL_WINDOW = 0.10


def rate(times, values, window):
    """Change of `values` per second over the last `window` seconds, at every sample."""
    earlier = np.searchsorted(times, times - window)
    dt = times - times[earlier]
    change = values - values[earlier]
    size = np.linalg.norm(change, axis=1) if change.ndim > 1 else change
    return np.divide(size, dt, out=np.zeros(len(times)), where=dt > 0)


def latency_metrics(times, joint, send_time):
    before = joint[times <= send_time][-1]
    change = np.abs(joint - before)
    moved = np.flatnonzero((times > send_time) & (change > MOVED_DEG))
    if len(moved) == 0:
        raise RuntimeError(f"the joint moved only {change.max():.2f} deg after the step command")
    return {"latency_s": times[moved[0]] - send_time, "sample_period_s": float(np.mean(np.diff(times)))}


def stop_metrics(times, joints, tool, elbow, stop_time):
    at_stop = np.flatnonzero(times <= stop_time)[-1]
    moving = np.flatnonzero(np.any(np.abs(joints - joints[-1]) > STILL_DEG, axis=1))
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
            "sample_period_s": float(np.mean(np.diff(times)))}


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
    return {"stop_time": f"{stop_time:.6f}", **stop_metrics(*rig.arrays(), stop_time)}


def write_rows(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def report(summary, keys):
    """Mean and worst case of each metric, per test, name and speed."""
    groups = {}
    for row in summary:
        groups.setdefault((row["test"], row["name"], row["speed"]), []).append(row)
    for (test, name, speed), rows in groups.items():
        print(f"\n{test} {name}" + (f" at max_speed {speed}" if speed else "") + f" ({len(rows)} runs)")
        for key in keys:
            values = [r[key] for r in rows if key in r]
            if values:
                print(f"  {key:28s} mean {np.mean(values):8.4f}   max {np.max(values):8.4f}")


def main():
    parser = argparse.ArgumentParser(description="Measure the real arm's latency, speed and stopping behaviour")
    parser.add_argument("--tests", nargs="+", choices=["latency", "stop"], default=["latency", "stop"])
    parser.add_argument("--moves", nargs="+", choices=list(MOVES), default=list(MOVES))
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.10, 0.175, 0.25],
                        help="max_speed of the goal in m/s, the task node uses 0.25")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    out = ROOT / "logs" / "measure" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    raw, summary = [], []
    rig = Rig()
    try:
        if "latency" in args.tests:
            rig.move(rig.q_for({}), RETURN_SPEED)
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
    finally:
        if raw:
            write_rows(out / "raw.csv", raw)
            write_rows(out / "summary.csv", summary)
            print(f"\nwrote {out}")
        input("Hold the arm, then press Enter to release it")
        rig.robot.disconnect()
    report(summary, ["latency_s", "rest_error_deg", "tool_speed_at_stop", "tool_speed_max", "elbow_speed_max", "tool_accel_max",
                     "stopping_time_s", "tool_stopping_distance_m", "elbow_stopping_distance_m", "sample_period_s"])


if __name__ == "__main__":
    main()
