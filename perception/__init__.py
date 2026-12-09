import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_CONFIG = ROOT / "config" / "perception.yaml"


def load_perception_config(path=PERCEPTION_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def make_apriltag_tracker(cfg, camera_backend=None, manifest=None):
    """manifest: object list to track (path from the repo root), default the perception config's (the sim's)."""
    from hardware import load_camera_config, make_camera
    from perception.apriltag_tracker import LIFTED, AprilTagTracker, build_registry
    from perception.qr_extrinsics import calibrate_camera

    manifest = json.loads((ROOT / (manifest or cfg["manifest"])).read_text())
    camera = make_camera(camera_backend)
    camera.connect()
    camera_cfg = load_camera_config().get(camera_backend or "", {})
    return AprilTagTracker(camera, calibrate_camera(camera), build_registry(manifest), manifest["tag_family"],
                           camera_cfg.get("arm_correction"), camera_cfg.get("small_tags", False),
                           camera_cfg.get("lifted_above", LIFTED))


def make_wrist_tracker(cfg, camera_backend=None):
    from hardware import load_robot_config, make_camera
    from perception.apriltag_tracker import build_registry
    from perception.wrist_camera import WristTagTracker

    manifest = json.loads((ROOT / cfg["manifest"]).read_text())
    camera = make_camera(camera_backend)
    camera.connect()
    joint_map = load_robot_config().get("sim", {}).get("joint_map", {})
    return WristTagTracker(camera, build_registry(manifest), manifest["tag_family"], joint_map)


def make_object_tracker(source=None, cfg=None, world=None, camera_backend=None, manifest=None):
    cfg = cfg or load_perception_config()
    source = source or cfg["source"]
    if source == "ground_truth":
        from hardware import get_sim_world
        from perception.ground_truth import GroundTruthTracker
        return GroundTruthTracker(world or get_sim_world())
    if source == "apriltag":
        return make_apriltag_tracker(cfg, camera_backend, manifest)
    if source == "apriltag_wrist":
        return make_wrist_tracker(cfg, camera_backend)
    raise ValueError(f"unknown source {source!r}, use 'ground_truth', 'apriltag' or 'apriltag_wrist'")
