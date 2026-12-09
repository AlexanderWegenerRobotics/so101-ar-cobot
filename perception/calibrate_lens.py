"""Calibrate the lens of the USB camera (focal length, image center, distortion) with the printed AprilTag sheet.

    python -m perception.calibrate_lens

Lay the uncut tag sheet (two copies of cube tags 10 to 17 above bin tags 1 and 2) flat in good light. For half a
minute the camera takes a picture every half second: move it slowly over the sheet, close and far, straight down and
tilted from every side, and hold it still for a moment in each place. The result replaces the `intrinsics:` line of
the `opencv:` block in config/camera.yaml. A reprojection error under 1 pixel is good.

The wide lens bends straight lines, so the rational distortion model (8 coefficients) is used.
"""
import argparse
import re
import time

import cv2
import numpy as np

from hardware import CAMERA_CONFIG, make_camera
from perception.apriltag import make_detector

FAMILY = "tag36h11"
CUBE_IDS = range(10, 18)
BIN_IDS = (1, 2)
CUBE_BLACK, BIN_BLACK = 0.0192, 0.032
CUBE_ORIGIN, CUBE_PITCH = (0.0174, 0.2098), (0.045, 0.036)
BIN_ORIGINS = {1: (0.019, 0.028), 2: (0.094, 0.028)}
MIN_TAGS = 6
MIN_VIEWS = 10


def square(x, y, size):
    """Corners of a tag's black square on the sheet (m, x right, y up), in the detector's order."""
    return np.array([[x, y + size, 0], [x + size, y + size, 0], [x + size, y, 0], [x, y, 0]], np.float32)


def cube_square(tag_id, lower_copy):
    column, row = (tag_id - 10) % 4, (tag_id - 10) // 4 + 2 * lower_copy
    return square(CUBE_ORIGIN[0] + column * CUBE_PITCH[0], CUBE_ORIGIN[1] - row * CUBE_PITCH[1], CUBE_BLACK)


def match_sheet(corners, ids):
    """Sheet and image points of one picture. Each cube tag is on the sheet twice: of a pair, the copy farther from
    the bin tags is the upper one. Cube tags seen only once are left out."""
    seen = {}
    for tag_id, c in zip(ids.ravel(), corners):
        seen.setdefault(int(tag_id), []).append(c.reshape(4, 2))
    bins = [seen[b][0] for b in BIN_IDS if len(seen.get(b, [])) == 1]
    if not bins:
        return None
    bin_center = np.mean(bins, axis=(0, 1))
    sheet = [square(*BIN_ORIGINS[b], BIN_BLACK) for b in BIN_IDS if len(seen.get(b, [])) == 1]
    image = list(bins)
    for tag_id in CUBE_IDS:
        if len(seen.get(tag_id, [])) != 2:
            continue
        lower, upper = sorted(seen[tag_id], key=lambda c: np.linalg.norm(c.mean(axis=0) - bin_center))
        sheet += [cube_square(tag_id, True), cube_square(tag_id, False)]
        image += [lower, upper]
    if len(image) < MIN_TAGS:
        return None
    return np.concatenate(sheet), np.concatenate(image).astype(np.float32)


def calibrate(views, size):
    error, K, dist, _, _ = cv2.calibrateCamera([v[0] for v in views], [v[1] for v in views], size, None, None,
                                               flags=cv2.CALIB_RATIONAL_MODEL)
    return error, {"width": size[0], "height": size[1], "fx": round(float(K[0, 0]), 1), "fy": round(float(K[1, 1]), 1),
                   "cx": round(float(K[0, 2]), 1), "cy": round(float(K[1, 2]), 1),
                   "coeffs": [round(float(c), 5) for c in dist.ravel()[:8]]}


def main():
    parser = argparse.ArgumentParser(description="Calibrate the USB camera lens with the printed AprilTag sheet")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--camera", default="opencv", help="camera.yaml block to calibrate: opencv or realsense_uvc")
    args = parser.parse_args()

    detector = make_detector(FAMILY)
    camera = make_camera(args.camera)
    camera.connect()
    views = []
    end = time.time() + args.seconds
    while time.time() < end:
        time.sleep(0.5)
        gray = cv2.cvtColor(camera.read_latest(), cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        view = match_sheet(corners, ids) if ids is not None else None
        if view is not None:
            views.append(view)
        note = "" if view is not None else "  (this one: too few tags)"
        print(f"{end - time.time():4.0f} s left, {len(views)} usable pictures{note}")
    camera.disconnect()
    if len(views) < MIN_VIEWS:
        raise SystemExit(f"only {len(views)} usable pictures, need {MIN_VIEWS}: more light, slower moves, "
                         "whole sheet in view")
    error, intrinsics = calibrate(views, gray.shape[::-1])
    print(f"reprojection error {error:.2f} px")
    line = "  intrinsics: {" + ", ".join(f"{k}: {v}" for k, v in intrinsics.items()) + "}"
    text = CAMERA_CONFIG.read_text()
    block = re.search(rf"^{args.camera}:\n(?:(?:  .*|\s*)\n)*", text, flags=re.MULTILINE)
    old = re.search(r"^  intrinsics: .*$", block.group(0), flags=re.MULTILINE) if block else None
    if old is None:
        raise SystemExit(f"no intrinsics line in the {args.camera} block of {CAMERA_CONFIG}, put this in by hand:\n{line}")
    start = block.start() + old.start()
    CAMERA_CONFIG.write_text(text[:start] + line + text[block.start() + old.end():])
    print(f"wrote {CAMERA_CONFIG}:\n{line}")


if __name__ == "__main__":
    main()
