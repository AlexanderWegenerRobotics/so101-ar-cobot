import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

from hardware import camera_intrinsics
from interfaces import ObjectState, Pose, pose_error
from perception.apriltag import camera_matrix, detect_tags, make_detector, tag_pose_camera


@dataclass
class TagSpec:
    name: str
    kind: str
    tag_size: float
    center_height: float
    tag_height: float


def make_spec(entry, kind, center_height):
    return TagSpec(entry["name"], kind, entry["tag_size"], center_height, center_height + entry["tag_offset"][2])


def build_registry(manifest):
    registry = {c["tag_id"]: make_spec(c, "cube", c["size"] / 2) for c in manifest["cubes"]}
    registry.update({b["tag_id"]: make_spec(b, "bin", 0.0) for b in manifest["bins"]})
    return registry


LIFTED = 0.04   # m, a tag this far above its resting height is taken as lifted (camera.yaml lifted_above overrides)


def point_at_height(origin, point, height):
    scale = (height - origin[2]) / (point[2] - origin[2])
    return origin + scale * (point - origin)


class AprilTagTracker:
    source = "apriltag"

    def __init__(self, camera, T_base_camera, registry, family, correction=None, small_tags=False, lifted_above=LIFTED):
        self.camera = camera
        # camera (x, y) -> where the arm reaches, 2x3 (camera.yaml arm_correction, from tools/calibrate_pick.py)
        self.correction = np.asarray(correction, float) if correction is not None else None
        self.T_base_camera = T_base_camera
        self.registry = registry
        self.small_tags = small_tags   # camera.yaml small_tags: tags only about 20 px wide in this camera's image
        self.lifted_above = lifted_above   # small tags: their distance estimate is a few cm off, so a higher margin
        self.detector = make_detector(family, small_tags)
        i = camera_intrinsics(camera)
        self.K = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]])
        self.dist = np.array(i["coeffs"])
        self.last_seen = {}

    def get_objects(self, kinds=None):
        self._update()
        return {tag_id: obj for tag_id, obj in self.last_seen.items() if kinds is None or obj.kind in kinds}

    def get_object(self, tag_id):
        self._update()
        return self.last_seen[tag_id]

    def camera_pose(self):
        return self.T_base_camera

    def close(self):
        self.camera.disconnect()

    def _update(self):
        try:
            frame = self.camera.read_latest()
        except (TimeoutError, RuntimeError):
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        stamp = time.time()
        for tag_id, corners in detect_tags(self.detector, gray, self.small_tags).items():
            spec = self.registry.get(tag_id)
            if spec is None:
                continue
            pose = self._object_pose(corners, spec)
            if pose is not None:
                self.last_seen[tag_id] = ObjectState(tag_id, spec.name, spec.kind, pose, stamp, self.source)

    def _object_pose(self, corners, spec):
        tag_in_camera = tag_pose_camera(corners, spec.tag_size, self.K, self.dist)
        if tag_in_camera is None:
            return None
        tag_in_base = self.T_base_camera * tag_in_camera
        yaw = tag_in_base.yaw()
        quat = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        if tag_in_base.pos[2] > spec.tag_height + self.lifted_above:
            # lifted (in the gripper or a hand): the ray to the table plane would put it far behind its real place,
            # so take the tag's own distance estimate, less exact but right in height
            x, y, z = tag_in_base.pos
            x, y = self._to_arm(x, y)
            return Pose([x, y, z - (spec.tag_height - spec.center_height)], quat)
        x, y, _ = point_at_height(self.T_base_camera.pos, tag_in_base.pos, spec.tag_height)
        x, y = self._to_arm(x, y)
        return Pose([x, y, spec.center_height], quat)

    def _to_arm(self, x, y):
        if self.correction is None:
            return x, y
        x, y = self.correction @ [x, y, 1.0]
        return float(x), float(y)


def sim_check():
    from hardware import get_sim_world, make_camera
    from perception.ground_truth import GroundTruthTracker
    from perception.qr_extrinsics import calibrate_camera

    world = get_sim_world()
    manifest = world.manifest
    with make_camera("sim") as camera:
        tracker = AprilTagTracker(camera, calibrate_camera(camera), build_registry(manifest), manifest["tag_family"])
        truth = GroundTruthTracker(world).get_objects()
        detected = tracker.get_objects()
    for tag_id, obj in detected.items():
        error = pose_error(truth[tag_id].pose, obj.pose)
        print(f"tag {tag_id:3d}  position error {error['pos'] * 1000:5.2f} mm  yaw error {np.degrees(error['yaw']):7.2f} deg")
    print(f"{len(detected)} of {len(truth)} objects detected")


def live_check(backend):
    from perception import load_perception_config, make_apriltag_tracker

    tracker = make_apriltag_tracker(load_perception_config(), backend)
    print(f"camera at {np.round(tracker.camera_pose().pos, 3).tolist()} m in the base frame, Ctrl+C to stop")
    try:
        while True:
            start = time.time()
            seen = [obj for _, obj in sorted(tracker.get_objects().items()) if obj.stamp >= start]
            print(f"--- {time.strftime('%H:%M:%S')}  {len(seen)} tags")
            for obj in seen:
                print(f"tag {obj.tag_id:3d} {obj.name:10s} at x {obj.pose.pos[0]:.3f}  y {obj.pose.pos[1]:.3f}"
                      f"  z {obj.pose.pos[2]:.3f}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--camera", help="live check with this camera from config/camera.yaml, e.g. overhead")
    args = parser.parse_args()
    if args.sim:
        sim_check()
    elif args.camera:
        live_check(args.camera)


if __name__ == "__main__":
    main()
