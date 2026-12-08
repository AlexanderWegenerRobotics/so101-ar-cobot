"""Builds one scenario from config/sim_handover.yaml: world, sim hand, simulated Quest stream, the node pipeline
(estimator nodes, supervisor, arm controller with the stopping model, task), scheduled operator commands and the
metrics collector."""
import copy
import math
from pathlib import Path

import yaml

import hardware
from interfaces.config import load_ssm_config
from interfaces.messages import OperatorCommand, TaskState, Topic
from sim.handover.arm import SimArmController
from sim.handover.hand_motion import SimHandDriver, make_motion
from sim.handover.harness import Harness
from sim.handover.metrics import MetricsCollector
from sim.handover.quest_stream import QuestStreamConfig, SimQuestStream

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "sim_handover.yaml"
SUPERVISOR_CONFIG = ROOT / "config" / "supervisor.yaml"
REPLACE = {"motion", "tracking", "estimator", "supervisor", "task", "commands", "other_hand"}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in REPLACE:
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_path(cfg, dotted, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_all(path=CONFIG):
    return yaml.safe_load(Path(path).read_text())


def scenario_names(path=CONFIG):
    return list(load_all(path)["scenarios"])


def scenario_config(name, overrides=None, path=CONFIG):
    """overrides: {"quest.latency_min": 0.05, ...} (values already parsed)."""
    data = load_all(path)
    if name not in data["scenarios"]:
        raise KeyError(f"unknown scenario {name!r}, have {list(data['scenarios'])}")
    cfg = merge(data["defaults"], data["scenarios"][name])
    for k, v in (overrides or {}).items():
        set_path(cfg, k, v)
    cfg["name"] = name
    return cfg


def auto_tag(world):
    """A cube the robot can pick for the handover: standard, inside the grasp ring, closest to the middle front."""
    cubes = [c for c in world.manifest["cubes"] if c["type"] == "standard" and not c.get("far")]
    if not cubes:
        raise RuntimeError("no standard cube in reach for the handover")
    return min(cubes, key=lambda c: abs(math.atan2(c["init_pos"][1], c["init_pos"][0])))["tag_id"]


def set_hand_collisions(world, mode):
    """all: as built (hands push everything, the arm too); cubes: hands only push cubes; none."""
    if mode in (True, "all"):
        return
    m = world.model
    cubes = {c["name"] for c in world.manifest["cubes"]}
    for g in range(m.ngeom):
        name = m.geom(g).name or ""
        if name.startswith("hand_"):
            m.geom_contype[g] = 2 if mode == "cubes" else 0
            m.geom_conaffinity[g] = 0
        elif mode == "cubes" and m.body(int(m.geom_bodyid[g])).name in cubes:
            m.geom_conaffinity[g] |= 2


class Scenario:
    def __init__(self, cfg, viewer=False, realtime=0.0):
        from sim.scene_builder import load_config
        from sim.world import SimWorld
        self.cfg = cfg
        scene = load_config(cfg["scene"]) if cfg.get("scene") else load_config()
        if cfg.get("layout_seed") is not None:
            scene["seed"] = int(cfg["layout_seed"])
        self.world = SimWorld(scene, realtime=False, viewer=False)
        self.world.reset()
        self.previous_world = hardware._shared_world
        hardware._shared_world = self.world
        self.world.start()
        set_hand_collisions(self.world, cfg.get("hand_collide", "none"))
        self.h = h = Harness(self.world, viewer=viewer, realtime=realtime)
        seed = int(cfg.get("seed", 0))
        hand = cfg["hand"]
        motion_cfg = dict(hand["motion"])
        if motion_cfg["kind"] == "agent":
            motion_cfg.setdefault("seed", seed)
        self.driver = SimHandDriver(h, make_motion(motion_cfg), side=hand["side"], yaw_deg=hand["yaw_deg"],
                                    tracking=cfg.get("tracking"), rate_hz=hand["rate_hz"], seed=seed + 1)
        quest = dict(cfg["quest"])
        quest.setdefault("seed", seed)
        self.stream = SimQuestStream(h, self.driver, QuestStreamConfig.from_dict(quest), side=hand["side"])
        self.other_driver = self.other_stream = None
        other = cfg.get("other_hand")
        if other:
            if other["side"] == hand["side"]:
                raise ValueError("other_hand needs the other side")
            self.other_driver = SimHandDriver(h, make_motion(dict(other["motion"])), side=other["side"],
                                              yaw_deg=other.get("yaw_deg", hand["yaw_deg"]),
                                              tracking=other.get("tracking"), rate_hz=hand["rate_hz"], seed=seed + 7)
            self.other_stream = SimQuestStream(h, self.other_driver, QuestStreamConfig.from_dict(
                {**quest, "seed": quest["seed"] + 100}), side=other["side"], answer_clock=False)
        if cfg.get("perception", True):
            h.make_node("perception.node:ObjectPublisher", {"source": "ground_truth"})
        for spec in cfg.get("estimator") or []:
            h.make_node(spec["node"], spec.get("params"), spec.get("rate_hz"))
        sup = cfg["supervisor"]
        self.supervisor = h.make_node(sup["node"], sup.get("params"), sup.get("rate_hz"))
        self.arm = h.add_node(SimArmController(bus_cfg=None, **(cfg.get("arm") or {})))
        h.physics_hooks.append(self.arm.robot.pump)
        task = cfg.get("task")
        self.task = h.make_node(task["node"], task.get("params"), task.get("rate_hz")) if task else None
        self.stream.start()
        if self.other_stream is not None:
            self.other_stream.start()
        sup_yaml = yaml.safe_load(SUPERVISOR_CONFIG.read_text())
        self.metrics = MetricsCollector(h, self.driver, self.stream, load_ssm_config(), sup_yaml["link_radius"])
        self.task_state = h.subscriber([Topic.TASK_STATE, Topic.HANDOVER_GOAL])
        self.sorting_done_t = None
        self.stacking_done_t = None
        self.handover_active = False
        self.handover_cleared_t = None
        self.task_row = None
        for c in cfg.get("commands") or []:
            self._schedule(c)

    def _schedule(self, c):
        c = dict(c)
        t = c.pop("t")
        if c.get("tag_id") == "auto":
            c["tag_id"] = auto_tag(self.world)
        self.h.at(t, lambda: self.h.bus.publish(Topic.OPERATOR_COMMAND, OperatorCommand(**c)))

    def _end_check(self):
        for topic, msg in self.task_state.drain():
            if topic == Topic.TASK_STATE and isinstance(msg, TaskState):
                if self.sorting_done_t is None and msg.objects and all(o.status == "done" for o in msg.objects):
                    self.sorting_done_t = self.h.now
                if self.stacking_done_t is None and (msg.stack or {}).get("done"):
                    self.stacking_done_t = self.h.now
            elif topic == Topic.HANDOVER_GOAL:
                if msg.active:
                    self.handover_active = True
                elif self.handover_active and self.handover_cleared_t is None:
                    self.handover_cleared_t = self.h.now
        end = self.cfg["end"]
        t_end = {"sorting_done": self.sorting_done_t, "handover_done": self.handover_cleared_t,
                 "stacking_done": self.stacking_done_t}.get(end)
        if t_end is not None and self.task_row is None:
            self.task_row = self._task_row(True)
        return t_end is not None and self.h.now >= t_end + self.cfg.get("end_settle", 1.0)

    def _task_row(self, completed):
        """The real task node's own metrics row (task/metrics.py) at this moment, None for a stand-in task."""
        metrics = getattr(self.task, "metrics", None)
        if metrics is None or not hasattr(metrics, "snapshot"):
            return None
        if not metrics.running:
            return metrics.last_row
        return metrics.snapshot(self.h.clock.time(), completed)

    def run(self):
        stopped = [False]
        self.h.every(10.0, lambda: stopped.__setitem__(0, self._end_check()), priority=4)
        try:
            self.h.run(float(self.cfg["duration"]), stop=lambda: stopped[0])
        finally:
            self.h.close()
            hardware._shared_world = self.previous_world
        end = self.cfg["end"]
        if end == "sorting_done":
            done_t = self.sorting_done_t
            completed = done_t is not None
            reason = "all cubes sorted" if completed else "timeout"
        elif end == "stacking_done":
            done_t = self.stacking_done_t
            completed = done_t is not None
            reason = "pyramid done" if completed else "timeout"
        elif end == "handover_done":
            done_t = self.handover_cleared_t
            released = "released" in self.driver.events
            completed = done_t is not None and released
            reason = "handover completed" if completed else \
                ("handover aborted" if done_t is not None else "timeout (no release)")
        else:
            done_t, completed, reason = None, True, "duration"
        end_t = done_t if done_t is not None else self.h.now
        task_row = self.task_row if done_t is not None else self._task_row(completed)
        summary = {"scenario": self.cfg["name"], "seed": self.cfg.get("seed", 0),
                   "supervisor": self.cfg["supervisor"]["node"],
                   **self.metrics.summary(end_t, completed, reason, task_row)}
        return summary


def parse_value(text):
    return yaml.safe_load(text)
