"""Hands in a camera image with MediaPipe's hand landmarker, for the camera safety guard (supervisor/camera_guard.py).

    python -m perception.hand_detector         live check: prints the size of every hand the camera sees

MediaPipe brings its own OpenCV, so it is installed in the conda env cobot-cam, not in cobot. The model file is not in
the repo, download it once into models/:

    curl -L -o models/hand_landmarker.task \
        https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

A hand's size is the distance from the wrist to the middle finger knuckle (landmarks 0 and 9) as a fraction of the
image height. A hand looks bigger the closer it is, so the guard uses the size in place of a distance (one camera
can't measure depth). The live check and the guard open the camera the same way (make_hand_camera): at another image
size the camera may crop differently, and the same hand would give another size.
"""
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"
WRIST = 0
MIDDLE_KNUCKLE = 9
DETECT_WIDTH = 640    # px, frames are scaled down to this width first: faster, and a hand stays large enough
CAMERA_WIDTH = 640    # px, camera image size for the guard and the live check (full HD only costs time)
CAMERA_HEIGHT = 480


def make_hand_camera(width=CAMERA_WIDTH, height=CAMERA_HEIGHT, backend="opencv"):
    """The camera from config/camera.yaml at the size the hand sizes were picked at."""
    from hardware import load_camera_config, make_camera
    cfg = load_camera_config()
    cfg["opencv"] = {**cfg["opencv"], "width": width, "height": height}
    return make_camera(backend, cfg)


class HandDetector:
    def __init__(self, model_path=MODEL, max_hands=2):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=max_hands)
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.last_ms = 0

    def hand_sizes(self, rgb):
        """Size of every hand in an RGB image as a fraction of the image height, biggest first."""
        height, width = rgb.shape[:2]
        small = cv2.resize(rgb, (DETECT_WIDTH, round(height * DETECT_WIDTH / width)))
        # the VIDEO mode needs a strictly increasing time stamp in ms
        self.last_ms = max(int(time.monotonic() * 1000), self.last_ms + 1)
        result = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=small),
                                                  self.last_ms)
        sizes = []
        for hand in result.hand_landmarks:
            wrist, knuckle = hand[WRIST], hand[MIDDLE_KNUCKLE]
            # landmark x is a fraction of the image width and y of the height: bring x to height units
            dx = (knuckle.x - wrist.x) * width / height
            dy = knuckle.y - wrist.y
            sizes.append(math.hypot(dx, dy))
        return sorted(sizes, reverse=True)

    def close(self):
        self.landmarker.close()


def main():
    camera = make_hand_camera()
    camera.connect()
    detector = HandDetector()
    print("show your hand to the camera at different distances, Ctrl+C to stop")
    try:
        while True:
            sizes = detector.hand_sizes(camera.async_read())
            print("hand sizes: " + (", ".join(f"{s:.3f}" for s in sizes) if sizes else "no hand"))
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        detector.close()
        camera.disconnect()


if __name__ == "__main__":
    main()
