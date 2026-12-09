import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from hardware import camera_intrinsics
from interfaces.transforms import Pose
from perception.apriltag import camera_matrix

ROOT = Path(__file__).resolve().parents[1]
MARKERS_YAML = ROOT / "config" / "world_markers.yaml"
FINDER_CORNERS = [0, 1, 3]
SUBPIX = ((2, 2), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))


def load_markers(path=MARKERS_YAML):
    with open(path) as f:
        data = yaml.safe_load(f)
    return {m["payload"]: m for m in data["markers"] if "realsense" in m["use"]}


# Small codes (a table camera 0.5 m or more away) are found but often not decoded at the camera's resolution:
# try the image upscaled too, with both OpenCV detectors, and keep every code decoded in any of them. The last tries
# also binarize the upscaled image (local threshold), which decodes soft, dim codes the plain image does not.
TRIES = [(cv2.QRCodeDetectorAruco, 1.0, False), (cv2.QRCodeDetector, 1.5, False), (cv2.QRCodeDetector, 2.0, False),
         (cv2.QRCodeDetectorAruco, 1.5, False), (cv2.QRCodeDetector, 3.0, True), (cv2.QRCodeDetectorAruco, 4.0, True)]


def inside_image(points, shape):
    """All points far enough inside the image for the corner refinement window (SUBPIX) around them."""
    margin = SUBPIX[0][0] + 1
    height, width = shape
    return bool(np.all((points >= margin) & (points < [width - margin, height - margin])))


def detect(gray, markers):
    found = {}
    for make, scale, binarize in TRIES:
        img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if binarize:
            img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 5)
        ok, texts, corners, _ = make().detectAndDecodeMulti(img)
        if not ok or corners is None:
            continue
        for text, pts in zip(texts, corners):
            if text not in markers or text in found:
                continue
            pts = (np.asarray(pts, np.float32).reshape(-1, 1, 2) / scale)
            if not inside_image(pts.reshape(-1, 2), gray.shape):
                continue   # code cut off by the image edge: its corners are not usable
            found[text] = cv2.cornerSubPix(gray, pts, *SUBPIX).reshape(-1, 2)
        if len(found) == len(markers):
            break
    return found


def camera_pose(gray, K, dist=None, markers=None, min_markers=2, seen=None):
    """seen: codes read in earlier frames of the same fixed camera, merged with this frame's and updated in place, so
    codes that are only readable in some frames (small, soft) still add up to two."""
    markers = markers or load_markers()
    found = detect(gray, markers)
    if seen is not None:
        seen.update(found)
        found = seen
    if len(found) < min_markers:
        return None, sorted(found)
    obj = np.concatenate([np.array(markers[t]["corners"], float)[FINDER_CORNERS] for t in found])
    img = np.concatenate([c[FINDER_CORNERS] for c in found.values()])
    ok, rvec, tvec = cv2.solvePnP(obj, img, np.asarray(K, float), dist)
    if not ok:
        return None, sorted(found)
    R_cw, _ = cv2.Rodrigues(rvec)
    R_wc = R_cw.T
    pos = (-R_wc @ tvec).ravel()
    return Pose.from_rotation(pos, R_wc), sorted(found)


LAST_POSE = ROOT / "logs" / "table_camera_pose.json"


def calibrate_camera(camera, attempts=50, delay=0.1):
    """Camera pose in the base frame from the plate QR codes. Each pose found is saved; when the codes are covered
    (arm over the plate at startup) the last saved pose is used instead, which is right as long as the camera has not
    moved since."""
    import json
    import logging
    log = logging.getLogger("object_publisher")
    intrinsics = camera_intrinsics(camera)
    K = camera_matrix(intrinsics)
    dist = np.array(intrinsics["coeffs"])
    markers = load_markers()
    found, seen = [], {}
    for _ in range(attempts):
        gray = cv2.cvtColor(camera.read_latest(), cv2.COLOR_RGB2GRAY)
        pose, found = camera_pose(gray, K, dist, markers, seen=seen)
        if pose is not None:
            LAST_POSE.parent.mkdir(exist_ok=True)
            LAST_POSE.write_text(json.dumps({"pos": pose.pos.tolist(), "quat": pose.quat.tolist(), "codes": found,
                                             "stamp": time.time()}))
            log.info(f"table camera at {np.round(pose.pos, 3).tolist()} from {found}")
            return pose
        time.sleep(delay)
    if LAST_POSE.exists():
        saved = json.loads(LAST_POSE.read_text())
        age = (time.time() - saved["stamp"]) / 60
        log.warning(f"plate codes seen now: {found or 'none'}; using the camera pose saved {age:.0f} min ago "
                    f"({np.round(saved['pos'], 3).tolist()}), right only if the camera has not moved")
        return Pose(np.array(saved["pos"]), np.array(saved["quat"]))
    raise RuntimeError("camera calibration failed, fewer than two plate QR codes visible")


def sim_check():
    from sim.scene_builder import build, render_camera, home_data

    _, model, man = build()
    w, h = man["camera"]["resolution"]
    k = man["camera"]["intrinsics"]
    K = [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]
    gray = cv2.cvtColor(render_camera(model, man["camera"]["name"], w, h), cv2.COLOR_RGB2GRAY)
    est, found = camera_pose(gray, K)
    data = home_data(model)
    cid = model.camera(man["camera"]["name"]).id
    true_pos = data.cam_xpos[cid]
    true_R = data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
    print("markers found:", found)
    if est is None:
        print("calibration failed")
        return
    T = est.matrix()
    dR = T[:3, :3].T @ true_R
    angle = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    print(f"position error {np.linalg.norm(T[:3, 3] - true_pos) * 1000:.2f} mm, rotation error {angle:.3f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    args = ap.parse_args()
    if args.sim:
        sim_check()


if __name__ == "__main__":
    main()
