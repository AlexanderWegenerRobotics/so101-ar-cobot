"""Camera safety guard: slows and stops the arm when the camera sees a hand, to test stop, slow and resume without
the Quest.

Stands in for the pass-through supervisor: forwards every arm/goal to arm/command and publishes the safety state from
the camera. How big the biggest hand looks (perception.hand_detector) stands in for how close it is:

    no hand, or size below slow_size    full speed
    size from slow_size to stop_size    speed_scale falls linearly from 1 to 0
    size at or above stop_size          stop
    no camera frame                     stop (the guard can't see)

After a hand leaves the view the last decision holds for `clear_time`, so a hand that flickers in and out of the
detection doesn't restart the arm. Once stopped, the stop holds until the size falls `hysteresis` below stop_size, so
a hand whose size wavers around stop_size doesn't stop and restart the arm many times a second. It only sees what is in front of the camera: a test of the arm's reaction, not a
replacement for the supervisor with the Quest hand tracking (supervisor/node.py).

The camera runs at `width` x `height` (default 640 x 480 as in `python -m perception.hand_detector`, where the size
thresholds are picked): a full HD stream costs enough time to delay the safety heartbeat past the controller's 0.2 s
timeout now and then. A step slower than SLOW_STEP is logged.

Runs in the conda env cobot-cam (MediaPipe) as its own launcher next to the arm's: `python launch.py camera_guard`.
"""
import time

from interfaces.messages import ArmGoal, SafetyState, Topic
from interfaces.node import Node
from perception.hand_detector import CAMERA_HEIGHT, CAMERA_WIDTH, HandDetector, make_hand_camera

SLOW_STEP = 0.1   # s, half the controller's safety timeout


class CameraGuard(Node):
    name = "supervisor"
    rate_hz = 30.0
    subscribe = [Topic.ARM_GOAL]

    def setup(self):
        self.slow_size = float(self.params.get("slow_size", 0.10))
        self.stop_size = float(self.params.get("stop_size", 0.20))
        self.clear_time = float(self.params.get("clear_time", 0.5))
        self.hysteresis = float(self.params.get("hysteresis", 0.0))
        self.camera = make_hand_camera(self.params.get("width", CAMERA_WIDTH), self.params.get("height", CAMERA_HEIGHT),
                                       self.params.get("camera", "opencv"))
        self.camera.connect()
        self.detector = HandDetector()
        self.decision = (1.0, "clear")
        self.seen_at = None
        self.zone = None
        self.log.warning("camera guard: only hands in front of the camera are seen, this is not the Quest supervisor")

    def decide(self, size):
        """(speed_scale, zone) for the size of the biggest hand in view."""
        stop_at = self.stop_size - self.hysteresis if self.zone == "stop" else self.stop_size
        if size >= stop_at:
            return 0.0, "stop"
        if size >= self.slow_size:
            return (self.stop_size - size) / (self.stop_size - self.slow_size), "slow"
        return 1.0, "clear"

    def step(self):
        for _, msg in self.sub.drain():
            if isinstance(msg, ArmGoal):
                self.publish(Topic.ARM_COMMAND, msg)
        now = time.time()
        try:
            frame = self.camera.read_latest()
        except (TimeoutError, RuntimeError) as error:
            self.report(0.0, "stop", f"no camera frame ({error})")
            return
        sizes = self.detector.hand_sizes(frame)
        if sizes:
            self.seen_at = now
            self.decision = self.decide(sizes[0])
            reason = f"hand size {sizes[0]:.3f}"
        elif self.seen_at is not None and now - self.seen_at < self.clear_time:
            reason = f"hand seen {now - self.seen_at:.1f} s ago"
        else:
            self.decision = (1.0, "clear")
            reason = "no hand in view"
        self.report(*self.decision, reason)
        took = time.time() - now
        if took > SLOW_STEP:
            self.log.warning(f"slow step: {took:.2f} s")

    def report(self, scale, zone, reason):
        if zone != self.zone:
            self.log.info(f"zone {self.zone} -> {zone} ({reason})")
            self.zone = zone
        self.publish(Topic.SAFETY, SafetyState(speed_scale=round(scale, 3), stop=zone == "stop", zone=zone,
                                               reason=reason))

    def teardown(self):
        self.detector.close()
        self.camera.disconnect()
