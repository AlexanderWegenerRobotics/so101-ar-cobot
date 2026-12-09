"""Check the table camera before python launch.py real_quest: connects it, saves what it sees, finds its pose from
the three plate QR codes and lists the AprilTags (cubes, bins) it sees in the robot base frame.

    python -m tools.camera_check                  RealSense (config/camera.yaml)
    python -m tools.camera_check --camera opencv  USB webcam (camera.yaml opencv:)

The image goes to logs/camera_check.png. Nothing else may use the camera at the same time.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from hardware import camera_intrinsics, make_camera
from perception import load_perception_config
from perception.apriltag import camera_matrix
from perception.apriltag_tracker import AprilTagTracker, build_registry
from perception.qr_extrinsics import LAST_POSE, camera_pose, load_markers

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="real", help="real (RealSense), realsense_uvc (RealSense as a webcam) or opencv")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    camera = make_camera(args.camera)
    camera.connect()
    try:
        frame = camera.read_latest()
        out = ROOT / "logs" / "camera_check.png"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"camera up, image {frame.shape[1]}x{frame.shape[0]} saved to {out}")

        intr = camera_intrinsics(camera)
        K, dist = camera_matrix(intr), np.array(intr["coeffs"])
        markers = load_markers()
        pose, found = None, []
        t_end = time.time() + args.seconds
        while time.time() < t_end and pose is None:
            gray = cv2.cvtColor(camera.read_latest(), cv2.COLOR_RGB2GRAY)
            pose, found = camera_pose(gray, K, dist, markers)
            time.sleep(0.1)
        if pose is None:
            print(f"plate QR codes seen: {found or 'none'} (need at least two). Look at {out}: move the camera so W1, W2 "
                  f"and W3 are all in view and not covered by the arm (arm at home)")
            return
        print(f"plate QR codes seen: {found}; camera at {np.round(pose.pos, 3)} m in the base frame")
        LAST_POSE.write_text(json.dumps({"pos": pose.pos.tolist(), "quat": pose.quat.tolist(), "codes": found,
                                         "stamp": time.time()}))

        cfg = load_perception_config()
        manifest = json.loads((ROOT / cfg["manifest"]).read_text())
        tracker = AprilTagTracker(camera, pose, build_registry(manifest), manifest["tag_family"])
        seen = {}
        t_end = time.time() + 3.0
        while time.time() < t_end:
            seen.update(tracker.get_objects())
            time.sleep(0.1)
        if not seen:
            print("no AprilTags seen: put the tagged cubes in view, tag side up")
        for tag_id, obj in sorted(seen.items()):
            p = obj.pose.pos
            print(f"tag {tag_id:3d} {obj.name:10s} at [{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] m")
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
