import dataclasses
import time
import types
import typing
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from interfaces.objects import ObjectState
from interfaces.transforms import Pose

HAND_JOINTS = [
    "palm", "wrist",
    "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip",
    "index_metacarpal", "index_proximal", "index_intermediate", "index_distal", "index_tip",
    "middle_metacarpal", "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
    "ring_metacarpal", "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
    "little_metacarpal", "little_proximal", "little_intermediate", "little_distal", "little_tip",
]


class Topic:
    OBJECTS = "objects"
    HAND = "hand"
    ARM_GOAL = "arm/goal"
    ARM_COMMAND = "arm/command"
    ARM_STATUS = "arm/status"
    ARM_STATE = "arm/state"
    ARM_PLAN = "arm/plan"
    ARM_WORKSPACE = "arm/workspace"
    SAFETY = "safety"
    TASK_STATE = "task/state"
    OPERATOR_COMMAND = "operator/command"
    OPERATOR_TELEOP = "operator/teleop"
    HAND_STATE = "hand/state"
    LATENCY = "latency"
    CLOCK_REQUEST = "clock/request"
    CLOCK_REPLY = "clock/reply"
    HANDOVER_GOAL = "handover/goal"
    SIM_SCENE_INFO = "sim/scene_info"
    SIM_SCENE = "sim/scene"


GROUND_TRUTH_PREFIX = "sim/"


def now():
    return time.time()


@dataclass
class ToolTarget:
    pos: list
    pitch: float = -np.pi / 2
    roll: float = 0.0


@dataclass
class ArmGoal:
    goal_id: str
    kind: str
    target: ToolTarget | None = None
    gripper: float | None = None
    joints: dict | None = None
    max_speed: float = 0.10
    source: str = "task"
    stamp: float = field(default_factory=now)


@dataclass
class GoalStatus:
    goal_id: str
    status: str
    reason: str = ""
    stamp: float = field(default_factory=now)


@dataclass
class ArmState:
    joints: dict
    status: str = "idle"
    goal_id: str | None = None
    tool: ToolTarget | None = None
    speed_scale: float = 1.0
    stamp: float = field(default_factory=now)


@dataclass
class ArmPlan:
    goal_id: str
    waypoints: list
    stamp: float = field(default_factory=now)


class SupervisorMode(str, Enum):
    NORMAL = "normal"
    HANDOVER_APPROACH = "handover_approach"
    MONITORED_STOP = "monitored_stop"
    RELEASE = "release"
    RETREAT = "retreat"
    FALLBACK = "fallback"


@dataclass
class SpeedCommand:
    """What the supervisor tells controls. Travels on the bus inside SafetyState (speed_scale, stop, reason)."""
    speed_scale: float
    stop: bool = False
    reason: str = ""

    def __post_init__(self):
        self.speed_scale = 0.0 if self.stop else min(1.0, max(0.0, float(self.speed_scale)))


@dataclass
class SafetyState:
    speed_scale: float
    stop: bool = False
    zone: str = "clear"
    reason: str = ""
    min_distance: float | None = None
    raw_distance: float | None = None
    mode: str = SupervisorMode.NORMAL.value
    protective_distance: float | None = None
    closing_speed: float | None = None
    fallback: bool = False
    hand_stamp: float | None = None
    release_progress: float | None = None
    stamp: float = field(default_factory=now)

    @classmethod
    def from_command(cls, cmd, **fields):
        return cls(speed_scale=cmd.speed_scale, stop=cmd.stop, reason=cmd.reason, **fields)

    @property
    def command(self):
        return SpeedCommand(self.speed_scale, self.stop, self.reason)


@dataclass
class HandSample:
    """One hand sample from the Quest (topic `hand`). `position`/`velocity` are the palm in base, velocity computed
    on the Quest from its own capture timestamps. `joints` are all 26 joints in HAND_JOINTS order (fingertips
    included, see `joint`). `quest_stamp` is the capture time in the Quest clock (never the predicted display time),
    `quest_pose_stamp` the time the Quest predicted the joint poses for, if it differs (logged only),
    `recv_stamp` the PC time the bridge read the packet, `stamp` the sender's wall clock (legacy, not for
    latency)."""
    side: str
    tracked: bool
    joints: list = field(default_factory=list)
    pinch: float = 0.0
    ray_origin: list | None = None
    ray_dir: list | None = None
    source: str = "quest"
    position: list | None = None
    velocity: list | None = None
    quest_stamp: float | None = None
    seq: int | None = None
    confidence: float = 1.0
    recv_stamp: float | None = None
    quest_pose_stamp: float | None = None
    stamp: float = field(default_factory=now)

    def joint(self, name):
        """One joint position (e.g. "thumb_tip", "index_tip") as an array, None if not tracked."""
        if not self.tracked or len(self.joints) != len(HAND_JOINTS):
            return None
        return np.asarray(self.joints[HAND_JOINTS.index(name)], float)


@dataclass
class HandState:
    """Filtered, latency compensated palm state (topic `hand/state`), predicted to `stamp` (PC clock).
    `covariance` is 6x6 over (position, velocity), row major nested lists."""
    side: str
    valid: bool
    position: list | None = None
    velocity: list | None = None
    covariance: list | None = None
    sample_age: float | None = None
    recv_stamp: float | None = None
    seq: int | None = None
    reason: str = ""
    source: str = "kalman"
    stamp: float = field(default_factory=now)

    def position_std(self, direction=None):
        """Position standard deviation along a direction (or the largest one if None), meters."""
        if self.covariance is None:
            return None
        P = np.asarray(self.covariance, float)[:3, :3]
        if direction is None:
            return float(np.sqrt(max(np.linalg.eigvalsh(P).max(), 0.0)))
        u = np.asarray(direction, float)
        u = u / np.linalg.norm(u)
        return float(np.sqrt(max(u @ P @ u, 0.0)))


@dataclass
class LatencyReport:
    """Runtime latency (topic `latency`), seconds. `clock_offset` = quest clock - pc clock, so
    pc_time = quest_time - clock_offset. `comm_*` is capture (Quest) to receive (PC), over the last `window` seconds.
    `processing_*` is bridge receive to supervisor output. `tracking_latency` is the offline measured Quest
    pipeline delay from config. `total_p95` = tracking_latency + comm_p95 + processing_p95 (logged),
    `total_mean` = tracking_latency + comm_mean + processing_mean, the moving average checked against `budget`."""
    clock_offset: float | None
    synced: bool = False
    rtt: float | None = None
    comm_mean: float | None = None
    comm_p95: float | None = None
    comm_max: float | None = None
    processing_mean: float | None = None
    processing_p95: float | None = None
    processing_max: float | None = None
    tracking_latency: float = 0.0
    total_p95: float | None = None
    total_mean: float | None = None
    budget: float = 0.0
    budget_exceeded: bool = True
    window: float = 0.0
    samples: int = 0
    stamp: float = field(default_factory=now)


@dataclass
class ClockSyncRequest:
    """PC -> Quest (topic `clock/request`). The bridge overwrites `pc_send` right before the socket write."""
    seq: int
    pc_send: float = field(default_factory=now)


@dataclass
class ClockSyncReply:
    """Quest -> PC (topic `clock/reply`). `pc_send` echoed, `quest_recv`/`quest_send` in the Quest clock (the clock of
    `HandSample.quest_stamp`), `pc_recv` filled by the bridge when the line arrives."""
    seq: int
    pc_send: float
    quest_recv: float
    quest_send: float
    pc_recv: float | None = None

    def offset(self):
        return ((self.quest_recv - self.pc_send) + (self.quest_send - self.pc_recv)) / 2.0

    def rtt(self):
        return (self.pc_recv - self.pc_send) - (self.quest_send - self.quest_recv)


@dataclass
class HandoverGoal:
    """Static handover point (topic `handover/goal`), computed once and locked. `active` false clears it
    (handover finished or cancelled). `preview` (stacking study condition): true shows the point and a get-ready
    ring at `ready` as soon as the goal is published, false shows nothing until the arm stands in monitored stop,
    None (sorting, handover) keeps the marker as before (ARM MOVING while the arm approaches). `ready` is where the
    hand may wait while the arm approaches (base frame), None outside stacking."""
    goal_id: str
    target: ToolTarget
    locked: bool = True
    active: bool = True
    tag_id: int | None = None
    side: str | None = None
    preview: bool | None = None
    ready: list | None = None
    stamp: float = field(default_factory=now)


@dataclass
class ObjectArray:
    objects: list
    source: str
    stamp: float = field(default_factory=now)


@dataclass
class ObjectTask:
    tag_id: int
    owner: str
    target_bin: int | None = None
    status: str = "pending"
    reason: str = ""
    order: int = 0
    robot_ok: bool = True
    robot_reason: str = ""
    locked: str | None = None
    est_start: float = 0.0
    est_end: float = 0.0


@dataclass
class TaskState:
    mode: str
    objects: list
    active_tag_id: int | None = None
    human_next_tag_id: int | None = None
    robot_step: str = ""
    plan: dict = field(default_factory=dict)
    message: str = ""
    human_route: list = field(default_factory=list)
    trial: int = 0
    trial_stats: dict = field(default_factory=dict)
    scenario: str = "sorting"
    stack: dict = field(default_factory=dict)
    stamp: float = field(default_factory=now)


@dataclass
class OperatorCommand:
    kind: str
    mode: str | None = None
    tag_id: int | None = None
    bin_tag_id: int | None = None
    owner: str | None = None
    value: float | None = None
    stamp: float = field(default_factory=now)


@dataclass
class TeleopTarget:
    target: ToolTarget
    gripper: float | None = None
    active: bool = True
    stamp: float = field(default_factory=now)


@dataclass
class WorkspaceMap:
    version: str
    bounds: list
    z: float
    zones: list
    image: str
    frame: str = "base"
    stamp: float = field(default_factory=now)


@dataclass
class SceneInfo:
    version: str
    asset_version: str
    bodies: list
    textures: dict = field(default_factory=dict)
    frame: str = "base"
    stamp: float = field(default_factory=now)


@dataclass
class ScenePoses:
    version: str
    names: list
    poses: list
    sim_time: float = 0.0
    stamp: float = field(default_factory=now)


MESSAGE_TYPES = {cls.__name__: cls for cls in [
    ToolTarget, ArmGoal, GoalStatus, ArmState, ArmPlan, SafetyState, HandSample, HandState,
    ObjectArray, ObjectTask, TaskState, OperatorCommand, TeleopTarget, ObjectState, Pose,
    SceneInfo, ScenePoses, WorkspaceMap, SpeedCommand, LatencyReport, ClockSyncRequest, ClockSyncReply,
    HandoverGoal,
]}


def to_jsonable(obj):
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Pose):
        return obj.to_dict()
    if isinstance(obj, ObjectState):
        return obj.to_dict()
    if dataclasses.is_dataclass(obj):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def encode(msg):
    d = to_jsonable(msg)
    d["type"] = type(msg).__name__
    return d


def _decode_value(hint, value):
    if value is None:
        return None
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(hint):
            if arg is type(None):
                continue
            return _decode_value(arg, value)
    if hint is Pose:
        return Pose.from_dict(value)
    if hint is ObjectState:
        return ObjectState.from_dict(value)
    if dataclasses.is_dataclass(hint):
        return decode_as(hint, value)
    return value


def decode_as(cls, d):
    hints = typing.get_type_hints(cls)
    kwargs = {f.name: _decode_value(hints[f.name], d[f.name]) for f in dataclasses.fields(cls) if f.name in d}
    msg = cls(**kwargs)
    if cls is ObjectArray:
        msg.objects = [o if isinstance(o, ObjectState) else ObjectState.from_dict(o) for o in msg.objects]
    if cls is TaskState:
        msg.objects = [o if isinstance(o, ObjectTask) else decode_as(ObjectTask, o) for o in msg.objects]
    return msg


def decode(d):
    return decode_as(MESSAGE_TYPES[d["type"]], d)
