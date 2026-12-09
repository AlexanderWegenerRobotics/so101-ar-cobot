"""Pick-and-place demo for the arm controller, talking only over the bus like the task node will.

    mjpython launch.py dev_viewer          # or vr, any profile with the controller and the supervisor
    python -m controls.demo                # sort every cube the robot may lift
    python -m controls.demo --tag 12       # one cube
    python -m controls.demo --home         # just go home
    python -m controls.demo --zero         # every arm joint at 0: upper arm straight up, forearm and gripper forward
    python -m controls.demo --pose 0.20 0 0.05   # tool to x y z (m, base frame), pointing straight down
    python -m controls.demo --pose 0.20 0 0.05 --gripper 60   # the same, then set the gripper (0 closed, 100 open)
    python -m controls.demo --hover 10     # gripper 2 cm above the center of tag 10 (--above 0.06: higher)
    python -m controls.demo --look 30      # wrist camera: look down at the table, pan 30 deg, print the tags it sees

Uses `objects` for poses and task/objects.py for colors and the too-heavy flag. Heavy cubes are skipped, like the
task node will hand them to the human.

Grasp checks (the task node will reuse them):
- after closing, the gripper must stop on the cube (measured opening above GRIPPER_EMPTY, it reads about 18 on a
  3 cm cube and 0 when it closes on nothing)
- while carrying, every 0.1 s: gripper still above GRIPPER_EMPTY and, if the cube is visible, the cube within
  LOST_DISTANCE of the tool; otherwise the arm is stopped
- after release, the cube must be inside the bin
A failed attempt opens the gripper, waits for the cube to settle, looks again and retries (up to --attempts).
"""
import argparse
import itertools
import math
import time

import numpy as np

from hardware import load_robot_config
from interfaces.bus import Publisher, Subscriber
from interfaces.messages import ArmGoal, Topic, ToolTarget
from interfaces.transforms import quat_to_matrix
from task.node import jaw_direction
from task.objects import DEFAULT_MANIFEST, ROOT, load_objects, target_bin

LOOK_JOINTS = {"shoulder_lift": -55.0, "elbow_flex": 25.0, "wrist_flex": 90.0, "wrist_roll": -90.0}
LOOK_TIME = 1.5
ZERO_JOINTS = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
GRIPPER_OPEN = 60.0
GRIPPER_CLOSED = 0.0
GRIPPER_EMPTY = 6.0
LOST_DISTANCE = 0.05
FRESH_TIME = 0.3
MAX_TILT_DEG = 15.0
BIN_HALF = 0.055
SIGHTING_TIMEOUT = 3.0   # s, wait this long for a fresh camera reading of a cube
PAN_AXIS = (0.0388, 0.0)
_ids = itertools.count(1)


class Lost(Exception):
    pass


def cube_grasp(pos, quat):
    """Roll that lines the jaws up with the cube faces, from the full orientation, so a cube that landed on
    another face works too. Returns (roll, tilt_deg); tilt is how far the cube's most vertical axis is off vertical."""
    R = quat_to_matrix(quat)
    up = int(np.argmax(np.abs(R[2])))
    tilt = math.degrees(math.acos(min(1.0, abs(R[2, up]))))
    side = R[:, (up + 1) % 3]
    cube_yaw = math.atan2(side[1], side[0])
    arm_yaw = math.atan2(pos[1] - PAN_AXIS[1], pos[0] - PAN_AXIS[0])
    r = arm_yaw - cube_yaw
    return (r + math.pi / 4) % (math.pi / 2) - math.pi / 4, tilt


class Arm:
    def __init__(self, timeout=30.0):
        self.pub = Publisher()
        self.sub = Subscriber([Topic.ARM_STATUS, Topic.OBJECTS, Topic.ARM_STATE])
        self.timeout = timeout
        time.sleep(0.5)

    def objects(self):
        deadline = time.time() + 3
        while time.time() < deadline:
            msg = self.sub.latest(Topic.OBJECTS, max_age=0.5)
            if msg is not None:
                return {o.tag_id: o for o in msg.objects}
            time.sleep(0.05)
        raise RuntimeError("no objects on the bus, is the launcher running?")

    def state(self):
        return self.sub.latest(Topic.ARM_STATE, max_age=0.5)

    def gripper(self):
        st = self.state()
        return st.joints["gripper"] if st is not None else None

    def stop(self):
        self.pub.publish(Topic.ARM_GOAL, ArmGoal(f"demo-{next(_ids)}", "stop", source="task"))

    def run(self, kind, target=None, gripper=None, speed=0.10, label="", monitor=None, joints=None):
        """Send a goal and wait. monitor() is called every 0.1 s while it runs; if it returns a reason, the arm is
        stopped and Lost(reason) raised. Returns True on success."""
        goal = ArmGoal(f"demo-{next(_ids)}", kind, target=target, gripper=gripper, joints=joints, max_speed=speed,
                       source="task")
        self.sub.drain()
        self.pub.publish(Topic.ARM_GOAL, goal)
        deadline = time.time() + self.timeout
        next_check = time.time() + 0.1
        while time.time() < deadline:
            r = self.sub.recv(timeout_ms=20)
            if monitor is not None and time.time() >= next_check:
                next_check += 0.1
                reason = monitor()
                if reason:
                    self.stop()
                    raise Lost(reason)
            if r is None or r[0] != Topic.ARM_STATUS or r[1].goal_id != goal.goal_id:
                continue
            st = r[1]
            if st.status == "accepted" and st.reason:
                print(f"  {label}: {st.reason}")
            if st.status in ("succeeded", "failed", "rejected", "preempted"):
                if st.status != "succeeded":
                    print(f"  {label}: {st.status} {st.reason}")
                return st.status == "succeeded"
        print(f"  {label}: timed out")
        return False

    def pose(self, pos, pitch=-math.pi / 2, roll=0.0, gripper=None, speed=0.10, label="move", monitor=None):
        return self.run("pose", ToolTarget([float(v) for v in pos], pitch, roll), gripper, speed, label, monitor)


def holding_monitor(arm, tag, lost_distance=LOST_DISTANCE):
    """lost_distance 0: no camera check, the gripper reading alone (the overhead camera sees a lifted cube's small tag
    as lying on the table, centimeters away from the gripper that holds it)."""
    def check():
        g = arm.gripper()
        if g is not None and g < GRIPPER_EMPTY:
            return f"gripper closed to {g:.0f}, nothing in it"
        obj = arm.objects().get(tag)
        st = arm.state()
        seen_now = obj is not None and time.time() - obj.stamp < FRESH_TIME
        if seen_now and st is not None and st.tool is not None:
            d = float(np.linalg.norm(np.asarray(obj.pose.pos) - np.asarray(st.tool.pos)))
            if lost_distance and d > lost_distance:
                return f"cube {d * 100:.0f} cm away from the gripper"
        return None
    return check


def fresh_sighting(arm, tag, since, timeout=SIGHTING_TIMEOUT):
    """The camera's reading of tag taken after `since`, or None if none comes within timeout (the overhead camera
    reads small tags a few times a second, and an older reading can be from before the move)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        obj = arm.objects().get(tag)
        if obj is not None and obj.stamp >= since:
            return obj
        time.sleep(0.2)
    return None


def rest_joints(side):
    """The arm's resting pose (robot.yaml real_home_qpos, else home_qpos) in joint degrees: side 1 as configured,
    side -1 turned to the other side of the base."""
    cfg = load_robot_config()
    q = cfg.get("real_home_qpos", cfg["home_qpos"])
    joints = {j: math.degrees(v) for j, v in zip(ZERO_JOINTS, q)}
    joints["shoulder_pan"] *= side
    return joints


def locate(arm, tag):
    """A fresh camera reading of tag, taken with the arm resting on one side of the base and, if the folded arm hid
    the cube there, on the other side. None if neither sees it."""
    for side in (1, -1):
        arm.run("joints", joints=rest_joints(side), label="look from rest")
        obj = fresh_sighting(arm, tag, time.time())
        if obj is not None:
            return obj
        print(f"  tag {tag} not seen with the arm resting on this side")
    return None


def in_bin(obj, bin_obj):
    return np.max(np.abs(np.asarray(obj.pose.pos[:2]) - np.asarray(bin_obj.pose.pos[:2]))) < BIN_HALF


def attempt(arm, cube, a, bin_id):
    obj = locate(arm, cube.tag_id)   # where the cube is now, not where it was last seen
    if obj is None:
        raise Lost("cube not seen from either side")
    bin_obj = arm.objects()[bin_id]
    p = np.asarray(obj.pose.pos, float)
    roll, tilt = cube_grasp(p, obj.pose.quat)
    if tilt > MAX_TILT_DEG:
        raise Lost(f"cube is tilted {tilt:.0f} deg, cannot grasp from the top")
    # grasp height from the cube's size (it rests on the table), not the camera's height estimate, which is a few
    # centimeters off for small tags far away (as in the task node)
    grasp = np.array([p[0], p[1], cube.size / 2 + a.grasp_offset])
    grasp[:2] += a.grasp_shift * jaw_direction(p, roll, PAN_AXIS)   # cube between the jaws
    above = grasp + [0, 0, a.approach]
    print(f"  cube at {np.round(p, 3).tolist()}, roll {math.degrees(roll):.0f} deg")
    hold = holding_monitor(arm, cube.tag_id, a.lost_distance)
    if not arm.pose(above, roll=roll, gripper=a.grasp_open, speed=a.speed, label="above cube"):
        return False
    if not arm.pose(grasp, roll=roll, speed=a.speed / 2, label="descend"):
        return False
    arm.run("gripper", gripper=GRIPPER_CLOSED, label="close")
    time.sleep(0.1)
    g = arm.gripper()
    if g is None or g < GRIPPER_EMPTY:
        raise Lost(f"missed, gripper closed to {g:.0f}")
    arm.pose(above, roll=roll, speed=a.speed / 2, label="lift", monitor=hold)
    if not arm.pose(np.asarray(bin_obj.pose.pos) + [0, 0, a.drop_height], speed=a.speed, label="over bin",
                    monitor=hold):
        return False
    arm.run("gripper", gripper=GRIPPER_OPEN, label="release")
    final = locate(arm, cube.tag_id)   # the arm rests out of the camera's view of the bin first
    if final is None:
        raise Lost("cube not seen after the release")
    if not in_bin(final, bin_obj):
        raise Lost(f"released but the cube is at {np.round(final.pose.pos, 3).tolist()}, not in the bin")
    print(f"  in the bin at {np.round(final.pose.pos, 3).tolist()}")
    return True


def pick_and_place(arm, cube, bin_id, a):
    for n in range(1, a.attempts + 1):
        try:
            if attempt(arm, cube, a, bin_id):
                return True
            return False
        except Lost as e:
            print(f"  attempt {n} failed: {e}")
            arm.run("gripper", gripper=GRIPPER_OPEN, label="open")
            time.sleep(1.0)
            objs = arm.objects()
            if cube.tag_id in objs and in_bin(objs[cube.tag_id], objs[bin_id]):
                print("  it fell into the bin anyway")
                return True
            if "tilted" in str(e):
                print("  leaving it for the human")
                return False
    print(f"  giving up after {a.attempts} attempts")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=int, action="append")
    ap.add_argument("--home", action="store_true")
    ap.add_argument("--zero", action="store_true", help="every arm joint at 0, to compare the real arm with the model")
    ap.add_argument("--pose", type=float, nargs=3, metavar=("X", "Y", "Z"))
    ap.add_argument("--gripper", type=float, help="with --pose: gripper opening after the move")
    ap.add_argument("--look", type=float, metavar="PAN_DEG")
    ap.add_argument("--hover", type=int, metavar="TAG", help="gripper straight above where the camera sees TAG "
                                                             "(check the camera calibration by eye)")
    ap.add_argument("--above", type=float, default=0.02, help="with --hover: tool height above the cube center (m)")
    ap.add_argument("--speed", type=float, default=0.15)
    ap.add_argument("--grasp-offset", type=float, default=0.0, help="tool z relative to the cube center")
    ap.add_argument("--grasp-open", type=float, default=GRIPPER_OPEN, help="gripper opening on the way down (0-100)")
    ap.add_argument("--grasp-shift", type=float, default=0.0,
                    help="grasp point moved this far (m) toward the opening jaw; negative: toward the fixed jaw")
    ap.add_argument("--approach", type=float, default=0.06)
    ap.add_argument("--drop-height", type=float, default=0.10, help="tool z above the bin floor")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--manifest", help="object list from the repo root, e.g. config/real_objects.json (default: sim)")
    ap.add_argument("--lost-distance", type=float, default=LOST_DISTANCE,
                    help="carrying: stop if the camera sees the cube this far (m) from the gripper; 0: gripper only")
    a = ap.parse_args()

    arm = Arm()
    if a.home:
        arm.run("home", label="home")
        return
    if a.pose:
        arm.pose(a.pose, gripper=a.gripper, speed=a.speed, label="pose")
        time.sleep(0.5)
        st = arm.state()
        if st is not None and st.tool is not None:
            print(f"the joint angles put the tool at {np.round(st.tool.pos, 3).tolist()} (asked {a.pose})")
        return
    if a.zero:
        arm.run("joints", joints=ZERO_JOINTS, speed=a.speed, label="zero")
        return
    if a.hover is not None:
        obj = arm.objects().get(a.hover)
        if obj is None:
            print(f"tag {a.hover} not seen")
            return
        p = obj.pose.pos
        print(f"tag {a.hover} seen at x {p[0]:.3f}  y {p[1]:.3f}  z {p[2]:.3f}, tool {a.above * 100:.0f} cm above its center")
        arm.pose([float(p[0]), float(p[1]), float(p[2]) + a.above], gripper=60, speed=a.speed, label="hover")
        return
    if a.look is not None:
        arm.run("joints", joints={**LOOK_JOINTS, "shoulder_pan": a.look}, speed=a.speed, label="look")
        start = time.time()
        time.sleep(LOOK_TIME)
        seen = {tag: obj for tag, obj in sorted(arm.objects().items()) if obj.stamp >= start}
        for tag, obj in seen.items():
            print(f"tag {tag:3d} {obj.name:10s} at x {obj.pose.pos[0]:.3f}  y {obj.pose.pos[1]:.3f}")
        if not seen:
            print("no tags in view")
        return
    cubes, bins = load_objects(ROOT / a.manifest if a.manifest else DEFAULT_MANIFEST)
    tags = a.tag or sorted(cubes)
    done = 0
    for tag in tags:
        cube = cubes[tag]
        b = target_bin(cube, bins)
        print(f"tag {tag} ({cube.color}) -> {b.name}")
        if not cube.robot_feasible:
            print(f"  skipped, {cube.reason} (for the human)")
            continue
        objs = arm.objects()
        if b.tag_id not in objs and locate(arm, b.tag_id) is None:
            print(f"  {b.name} tag not visible (in the camera's view, not hidden by the arm?)")
            continue
        objs = arm.objects()
        if tag in objs and in_bin(objs[tag], objs[b.tag_id]):
            print("  already in the bin")
            continue
        if pick_and_place(arm, cube, b.tag_id, a):
            done += 1
    arm.run("home", label="home")
    print(f"done, {done} cube(s) sorted")


if __name__ == "__main__":
    main()
