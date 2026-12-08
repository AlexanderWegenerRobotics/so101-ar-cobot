"""Typed access to the shared config for hand tracking, speed and separation monitoring, the handover and stacking.

Every key in the yaml files must exist as a field here and the other way round, so a typo fails loudly.
`overrides` (for example node params) are merged on top, section by section.
"""
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@dataclass(frozen=True)
class ClockSyncConfig:
    rate_hz: float
    keep: int
    max_rtt: float


@dataclass(frozen=True)
class LatencyConfig:
    window: float
    budget: float
    tracking_latency: float
    publish_hz: float
    log_dir: str


@dataclass(frozen=True)
class KalmanConfig:
    process_accel_std: float
    meas_pos_std: float
    meas_vel_std: float
    init_pos_std: float
    init_vel_std: float


@dataclass(frozen=True)
class ValidityConfig:
    max_sample_age: float
    max_position_std: float
    min_confidence: float
    max_gap: float


@dataclass(frozen=True)
class HandTrackingConfig:
    clock_sync: ClockSyncConfig
    latency: LatencyConfig
    kalman: KalmanConfig
    validity: ValidityConfig


@dataclass(frozen=True)
class SsmConfig:
    enabled: bool
    sigma_factor: float
    human_speed_fallback: float
    human_speed_fallback_far: float
    far_distance: float
    human_speed_min: float
    command_latency: float
    stopping_time: float
    stopping_distance: float
    intrusion_distance: float
    human_position_uncertainty: float
    robot_position_uncertainty: float
    hand_radius: float
    slow_buffer: float
    hysteresis: float
    fallback_recovery_time: float
    standstill_joint_speed: float
    standstill_time: float
    handover_position_tolerance: float
    gripper_open_threshold: float
    lost_hand_model: str
    active_hand: str
    hand_accel_max: float = 0.0
    hand_speed_max: float = 0.5
    hand_speed_error: float = 0.0
    arm_accel: float = 3.0
    hand_model: str = "joints"
    joint_radius: float = 0.015
    palm_radius: float = 0.04
    forearm_length: float = 0.25
    forearm_radius: float = 0.05
    joint_intrusion_distance: float = 0.02

    def __post_init__(self):
        if self.hand_model not in ("joints", "palm_sphere"):
            raise ValueError(f"ssm.hand_model must be joints or palm_sphere, not {self.hand_model!r}")
        if self.lost_hand_model not in ("reachable_set", "fallback"):
            raise ValueError(f"ssm.lost_hand_model must be reachable_set or fallback, not {self.lost_hand_model!r}")
        if self.active_hand not in ("both", "left", "right"):
            raise ValueError(f"ssm.active_hand must be both, left or right, not {self.active_hand!r}")


@dataclass(frozen=True)
class Region:
    x: tuple
    y: tuple
    z: tuple

    def contains(self, p):
        return all(lo <= v <= hi for v, (lo, hi) in zip(p, (self.x, self.y, self.z)))

    def clamp(self, p):
        return [min(max(v, lo), hi) for v, (lo, hi) in zip(p, (self.x, self.y, self.z))]


@dataclass(frozen=True)
class HandoverConfig:
    handover_radius: float
    release_dwell: float
    near_radius: float
    tug_gripper_speed: float
    taken_memory: float
    predict_horizon: float
    standoff: float
    pitch: float
    retreat_lift: float
    reachable_region: Region
    retreat_back: float = 0.05
    retreat_home: bool = False


@dataclass(frozen=True)
class StackingConfig:
    layers: tuple
    slot_gap: float
    origin: tuple
    yaw_deg: float
    zone: Region
    gone_time: float
    unseen_time: float
    preview: bool
    ready_standoff: float
    handover_from: str
    fixed_point: tuple

    def __post_init__(self):
        if self.handover_from not in ("hand", "fixed"):
            raise ValueError(f"stacking.handover_from must be hand or fixed, not {self.handover_from!r}")
        layers = list(self.layers)
        if not layers or any(n < 1 for n in layers) or any(b != a - 1 for a, b in zip(layers, layers[1:])):
            raise ValueError(f"stacking.layers must shrink by one per layer, like [3, 2, 1], not {layers}")


def _build(cls, data, where):
    names = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(names)
    missing = set(names) - set(data)
    if unknown or missing:
        raise KeyError(f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    kwargs = {}
    for name, f in names.items():
        value = data[name]
        if isinstance(f.type, type) and hasattr(f.type, "__dataclass_fields__"):
            value = _build(f.type, value, f"{where}.{name}")
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[name] = value
    return cls(**kwargs)


def _merge(base, overrides):
    out = dict(base)
    for k, v in (overrides or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load(name):
    return yaml.safe_load((CONFIG_DIR / name).read_text())


def load_hand_tracking_config(overrides=None):
    return _build(HandTrackingConfig, _merge(_load("hand_tracking.yaml"), overrides), "hand_tracking.yaml")


def load_ssm_config(overrides=None):
    return _build(SsmConfig, _merge(_load("supervisor.yaml")["ssm"], overrides), "supervisor.yaml:ssm")


def load_handover_config(overrides=None):
    return _build(HandoverConfig, _merge(_load("handover.yaml"), overrides), "handover.yaml")


def load_stacking_config(overrides=None):
    return _build(StackingConfig, _merge(_load("stacking.yaml"), overrides), "stacking.yaml")
