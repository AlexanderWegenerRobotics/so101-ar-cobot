import time

from controls.kinematics import ARM_JOINTS
from interfaces.messages import ObjectArray, Topic
from interfaces.node import Node
from perception import make_object_tracker


class ObjectPublisher(Node):
    name = "object_publisher"
    rate_hz = 30.0

    def setup(self):
        self.rate_hz = self.params.get("rate_hz", self.rate_hz)
        self.tracker = make_object_tracker(self.params.get("source"), camera_backend=self.params.get("camera"))

    def step(self):
        objects = self.tracker.get_objects()
        self.publish(Topic.OBJECTS, ObjectArray(objects=list(objects.values()), source=self.tracker.source))

    def teardown(self):
        self.tracker.close()


class WristObjectPublisher(Node):
    """Objects from the camera on the gripper. The camera pose comes from the joint angles in arm/state, and the
    tracker only looks after the arm has stood still for `still_time`, so the image and the angles belong together."""
    name = "object_publisher"
    rate_hz = 10.0
    subscribe = [Topic.ARM_STATE]

    def setup(self):
        self.tracker = make_object_tracker("apriltag_wrist", camera_backend=self.params.get("camera"))
        self.still_time = self.params.get("still_time", 0.3)
        self.still_deg = self.params.get("still_deg", 0.2)
        self.joints = None
        self.still_since = None

    def step(self):
        for _, state in self.sub.drain():
            if self.joints is None or any(abs(state.joints[j] - self.joints[j]) > self.still_deg for j in ARM_JOINTS):
                self.still_since = state.stamp
            self.joints = state.joints
        if self.joints is not None and time.time() - self.still_since >= self.still_time:
            self.tracker.look(self.joints)
        objects = self.tracker.get_objects()
        self.publish(Topic.OBJECTS, ObjectArray(objects=list(objects.values()), source=self.tracker.source))

    def teardown(self):
        self.tracker.close()
