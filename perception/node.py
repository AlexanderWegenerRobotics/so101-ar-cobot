import time

import cv2

from controls.kinematics import ARM_JOINTS
from interfaces.messages import ObjectArray, Topic
from interfaces.node import Node
from perception import make_object_tracker


class ObjectPublisher(Node):
    name = "object_publisher"
    rate_hz = 30.0

    def setup(self):
        self.rate_hz = self.params.get("rate_hz", self.rate_hz)
        self.tracker = make_object_tracker(self.params.get("source"), camera_backend=self.params.get("camera"),
                                           manifest=self.params.get("manifest"))

    def step(self):
        objects = self.tracker.get_objects()
        self.publish(Topic.OBJECTS, ObjectArray(objects=list(objects.values()), source=self.tracker.source))

    def teardown(self):
        self.tracker.close()


class WristObjectPublisher(Node):
    """Objects from the camera on the gripper. The camera pose comes from the joint angles in arm/state, and the
    tracker only looks after the arm has stood still for `still_time`, so the image and the angles belong together.
    With `image_path` the image it looked at is saved there once a second, to see what the camera sees."""
    name = "object_publisher"
    rate_hz = 10.0
    subscribe = [Topic.ARM_STATE]

    def setup(self):
        self.tracker = make_object_tracker("apriltag_wrist", camera_backend=self.params.get("camera"))
        self.still_time = self.params.get("still_time", 0.3)
        self.still_deg = self.params.get("still_deg", 0.2)
        self.image_path = self.params.get("image_path")
        self.joints = None
        self.still_since = None
        self.seen = None
        self.saved = 0.0

    def step(self):
        for _, state in self.sub.drain():
            if self.joints is None or any(abs(state.joints[j] - self.joints[j]) > self.still_deg for j in ARM_JOINTS):
                self.still_since = state.stamp
            self.joints = state.joints
        now = time.time()
        looking = self.joints is not None and now - self.still_since >= self.still_time
        if looking:
            self.tracker.look(self.joints)
        objects = self.tracker.get_objects()
        if looking:
            seen = sorted(tag_id for tag_id, obj in objects.items() if obj.stamp >= now)
            if seen != self.seen:
                self.seen = seen
                self.log.info(f"arm still, camera sees tags {seen}")
            if self.image_path and now - self.saved >= 1.0:
                self.saved = now
                cv2.imwrite(self.image_path, cv2.cvtColor(self.tracker.camera.read_latest(), cv2.COLOR_RGB2BGR))
        self.publish(Topic.OBJECTS, ObjectArray(objects=list(objects.values()), source=self.tracker.source))

    def teardown(self):
        self.tracker.close()
