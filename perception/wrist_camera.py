"""AprilTag objects from the camera on the gripper (the SO-101 wrist camera) instead of a fixed camera over the table.

The camera moves with the arm, so its pose is not calibrated once from the base plate QR codes: it comes from the
joint angles, through the `wrist_cam` camera of the arm model (sim/model/so101.xml). `look(joints)` detects from where
the arm is now and must only be called while the arm stands still. Objects out of view keep their last seen pose and
stamp, so a cube that was moved since is wrong until the camera sees it again.
"""
import mujoco

from controls.kinematics import SO101Kinematics
from interfaces.transforms import Pose
from perception.apriltag import CV_FROM_MJ_CAMERA
from perception.apriltag_tracker import AprilTagTracker

CAMERA = "wrist_cam"


class WristTagTracker(AprilTagTracker):
    source = "apriltag_wrist"

    def __init__(self, camera, registry, family, joint_map):
        super().__init__(camera, None, registry, family)
        self.kin = SO101Kinematics(joint_map)
        self.camera_id = self.kin.model.camera(CAMERA).id

    def camera_pose_at(self, joints):
        """Camera pose in the base frame for robot joints in degrees (OpenCV axes: x right, y down, z forward)."""
        self.kin.fk(self.kin.robot_to_q(joints))
        mujoco.mj_camlight(self.kin.model, self.kin.data)
        R = self.kin.data.cam_xmat[self.camera_id].reshape(3, 3) @ CV_FROM_MJ_CAMERA
        return Pose.from_rotation(self.kin.data.cam_xpos[self.camera_id].copy(), R)

    def look(self, joints):
        self.T_base_camera = self.camera_pose_at(joints)
        self._update()

    def get_objects(self, kinds=None):
        return {tag_id: obj for tag_id, obj in self.last_seen.items() if kinds is None or obj.kind in kinds}

    def get_object(self, tag_id):
        return self.last_seen[tag_id]
