"""Check the table camera before python launch.py real_quest: connects it, saves what it sees, finds its pose from
the three plate QR codes and lists the AprilTags (cubes, bins) it sees in the robot base frame.

    python -m tools.camera_check                  RealSense (config/camera.yaml)
    python -m tools.camera_check --camera opencv  USB webcam (camera.yaml opencv:)
    python -m tools.camera_check --camera overhead --live   live view first (QR codes green, tags blue): q goes on

The image goes to logs/camera_check.png. Nothing else may use the camera at the same time.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from hardware import camera_intrinsics, load_camera_config, make_camera
from perception import load_perception_config
from perception.apriltag import camera_matrix, detect_tags, make_detector
from perception.apriltag_tracker import LIFTED, AprilTagTracker, build_registry
from perception.qr_extrinsics import LAST_POSE, camera_pose, detect, load_markers

ROOT = Path(__file__).resolve().parents[1]


def live_view(camera, markers, family, small_tags):
    """Shows the camera picture with the plate QR codes (green) and the AprilTags (blue, with their number) it reads,
    to place the camera. q quits."""
    detector = make_detector(family, small_tags)
    while True:
        frame = cv2.cvtColor(camera.read_latest(), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = detect(gray, markers)
        for corners in found.values():
            cv2.polylines(frame, [corners.astype(np.int32)], True, (0, 255, 0), 3)
        for tag_id, corners in detect_tags(detector, gray, small_tags).items():
            cv2.polylines(frame, [corners.astype(np.int32)], True, (255, 0, 0), 2)
            x, y = corners.min(axis=0).astype(int)
            cv2.putText(frame, str(tag_id), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        text = f"QR codes read: {', '.join(sorted(found)) or 'none'} (need 2 or more). q: go on"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("camera_check", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="real", help="real (RealSense), realsense_uvc (RealSense as a webcam) or opencv")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--live", action="store_true", help="live view to place the camera before the check")
    ap.add_argument("--manifest", help="object list from the repo root, e.g. config/real_objects.json (default: sim)")
    args = ap.parse_args()

    camera = make_camera(args.camera)
    camera.connect()
    try:
        markers = load_markers()
        manifest = json.loads((ROOT / (args.manifest or load_perception_config()["manifest"])).read_text())
        camera_cfg = load_camera_config().get(args.camera, {})
        small_tags = camera_cfg.get("small_tags", False)
        if args.live:
            live_view(camera, markers, manifest["tag_family"], small_tags)
        frame = camera.read_latest()
        out = ROOT / "logs" / "camera_check.png"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"camera up, image {frame.shape[1]}x{frame.shape[0]} saved to {out}")

        intr = camera_intrinsics(camera)
        K, dist = camera_matrix(intr), np.array(intr["coeffs"])
        pose, found, seen = None, [], {}
        t_end = time.time() + args.seconds
        while time.time() < t_end and pose is None:
            gray = cv2.cvtColor(camera.read_latest(), cv2.COLOR_RGB2GRAY)
            pose, found = camera_pose(gray, K, dist, markers, seen=seen)
            time.sleep(0.1)
        if pose is None:
            print(f"plate QR codes seen: {found or 'none'} (need at least two). Look at {out}: move the camera so W1, W2 "
                  f"and W3 are all in view and not covered by the arm (arm at home)")
            return
        print(f"plate QR codes seen: {found}; camera at {np.round(pose.pos, 3)} m in the base frame")
        LAST_POSE.write_text(json.dumps({"pos": pose.pos.tolist(), "quat": pose.quat.tolist(), "codes": found,
                                         "stamp": time.time()}))

        tracker = AprilTagTracker(camera, pose, build_registry(manifest), manifest["tag_family"], small_tags=small_tags,
                                  lifted_above=camera_cfg.get("lifted_above", LIFTED))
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
