"""Line up the overhead camera with the arm: the arm sets a cube down at a few known spots, the camera measures where
it sees it, and the fitted correction (camera position -> position the arm reaches) goes into config/camera.yaml as
`arm_correction` of the camera block. With it the arm goes to where the camera sees a cube. It covers the camera's
error and the arm's together, which is what picking and placing need.

    caffeinate -i python launch.py real_overhead      # first, in another terminal
    python -m tools.calibrate_pick --tag 12           # then restart the launcher to use the new correction

For each spot the arm stops above it with the gripper open: put the cube with --tag between the jaws and press ENTER.
The arm closes, sets the cube down, opens, goes home, and the camera reads the cube. Running it again refines the
correction that is already there.
"""
import argparse
import re
import time

import numpy as np
import yaml

from controls.demo import GRIPPER_CLOSED, GRIPPER_OPEN, Arm
from hardware import CAMERA_CONFIG

SPOTS = [(0.13, -0.08), (0.13, 0.08), (0.17, 0.0), (0.20, -0.06), (0.20, 0.06)]
ABOVE = 0.10   # m, tool height above a spot
PLACE = 0.017  # m, tool height when the cube is set down (cube center plus a few mm)
SETTLE = 1.0   # s, after going home before the camera reading counts
LOOK_TIME = 6.0   # s, how long to wait for a fresh camera reading (the overhead camera reads small tags slowly)
MAX_LEFT = 0.015   # m, a fit that leaves more than this at a spot is not written (a wrong reading or too few spots)


def place_and_measure(arm, tag, spot, speed):
    """Set the cube down at spot (x, y) and return where the camera sees it, or None."""
    above, down = [*spot, ABOVE], [*spot, PLACE]
    if not arm.pose(above, gripper=GRIPPER_OPEN, speed=speed, label="above spot"):
        return None
    input(f"put cube {tag} between the jaws, then press ENTER ")
    arm.run("gripper", gripper=GRIPPER_CLOSED, label="close")
    if not arm.pose(down, speed=speed / 2, label="set down"):
        return None
    arm.run("gripper", gripper=GRIPPER_OPEN, label="open")
    arm.pose(above, speed=speed / 2, label="lift")
    arm.run("home", label="home")
    start = time.time()
    time.sleep(SETTLE)
    obj = arm.objects().get(tag)
    while (obj is None or obj.stamp < start) and time.time() - start < LOOK_TIME:
        time.sleep(0.2)
        obj = arm.objects().get(tag)
    if obj is None or obj.stamp < start:
        print("  the camera does not see the cube here, spot skipped")
        return None
    seen = np.asarray(obj.pose.pos[:2], float)
    diff = (seen - np.asarray(spot)) * 1000
    print(f"  spot {spot[0]:.3f} {spot[1]:.3f}  camera {seen[0]:.3f} {seen[1]:.3f}  off by {diff[0]:+.0f} {diff[1]:+.0f} mm")
    return seen


def fit(seen, spots):
    """2x3 matrix M with spot = M @ [x, y, 1] for the camera's (x, y), least squares. Fewer than 3 points: a shift."""
    seen, spots = np.asarray(seen, float), np.asarray(spots, float)
    if len(seen) < 3:
        shift = (spots - seen).mean(axis=0)
        return np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]])
    rows = np.hstack([seen, np.ones((len(seen), 1))])
    M, *_ = np.linalg.lstsq(rows, spots, rcond=None)
    return M.T


def compose(new, old):
    """new applied after old, both 2x3."""
    if old is None:
        return new
    square = lambda m: np.vstack([np.asarray(m, float), [0.0, 0.0, 1.0]])
    return (square(new) @ square(old))[:2]


def write_correction(block, matrix):
    text = CAMERA_CONFIG.read_text()
    line = "  arm_correction: " + str([[round(float(v), 5) for v in row] for row in matrix])
    start = text.index(f"\n{block}:\n")
    end = text.find("\n\n", start + 1)
    end = len(text.rstrip("\n")) if end < 0 else end
    body = text[start:end]
    if "\n  arm_correction:" in body:
        body = re.sub(r"\n  arm_correction: .*", "\n" + line, body)
    else:
        body += "\n" + line
    CAMERA_CONFIG.write_text(text[:start] + body + text[end:].rstrip("\n") + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", type=int, required=True, help="tag of the cube to set down")
    parser.add_argument("--camera", default="overhead", help="camera block in config/camera.yaml")
    parser.add_argument("--speed", type=float, default=0.10)
    parser.add_argument("--spots", nargs="+", metavar="X,Y", help="spots in m (base frame), e.g. 0.15,0.05 0.18,-0.04")
    args = parser.parse_args()

    old = yaml.safe_load(CAMERA_CONFIG.read_text())[args.camera].get("arm_correction")
    arm = Arm()
    targets = [tuple(float(v) for v in s.split(",")) for s in args.spots] if args.spots else SPOTS
    seen, spots = [], []
    for number, spot in enumerate(targets, start=1):
        print(f"spot {number} of {len(targets)}: x {spot[0]:.3f}  y {spot[1]:.3f}")
        result = place_and_measure(arm, args.tag, spot, args.speed)
        if result is not None:
            seen.append(result)
            spots.append(spot)
    if not seen:
        raise SystemExit("no spot measured, nothing written")
    new = fit(seen, spots)
    left = [np.linalg.norm(new @ [*s, 1.0] - np.asarray(p)) * 1000 for s, p in zip(seen, spots)]
    print(f"{len(seen)} spots, left after the correction: worst {max(left):.0f} mm")
    if len(seen) < 3 or max(left) > MAX_LEFT * 1000:
        raise SystemExit("not written: need at least 3 spots that agree within 15 mm (check for a second copy of the "
                         "tag in view, or cubes that landed tilted)")
    write_correction(args.camera, compose(new, old))
    print(f"wrote arm_correction to {CAMERA_CONFIG}, restart the launcher to use it")


if __name__ == "__main__":
    main()
