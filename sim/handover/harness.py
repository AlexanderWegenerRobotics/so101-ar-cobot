"""Deterministic lockstep runner for the whole loop in MuJoCo, faster than real time.

The real nodes (supervisor, controller, task, perception, and later the Kalman and latency nodes) run unchanged:
they are stepped from one event queue on a simulated clock instead of their own threads, and talk over an in-process
bus instead of ZeroMQ. `time.time` and `time.perf_counter` are patched to the sim clock while the harness runs, so
every stamp a node writes is in sim time, and `interfaces.bus.Publisher` / `Subscriber` are patched to the local bus
so a node that opens its own subscriber in `setup` still gets its messages.

Messages go through the same JSON encode / decode as on the real bus, one decoded copy per subscriber.
"""
import contextlib
import heapq
import importlib
import itertools
import json
import time
from collections import deque
from unittest import mock

from interfaces.bus import GROUND_TRUTH_PREFIX, GroundTruthAccessError
from interfaces.messages import decode, encode

EPOCH = 1_750_000_000.0


class SimClock:
    """PC clock of the simulation: `t` is sim seconds, `time()` what nodes see as `time.time()`."""

    def __init__(self, epoch=EPOCH):
        self.epoch = epoch
        self.t = 0.0

    def time(self):
        return self.epoch + self.t

    def perf_counter(self):
        return self.t

    def to_sim(self, stamp):
        return stamp - self.epoch


class LocalBus:
    def __init__(self, clock):
        self.clock = clock
        self.subscribers = []
        self.taps = []
        self.listeners = {}

    def publish(self, topic, msg):
        wire = json.dumps(encode(msg))
        for tap in self.taps:
            tap(topic, decode(json.loads(wire)))
        for fn in self.listeners.get(topic, []):
            fn(decode(json.loads(wire)))
        for sub in self.subscribers:
            if topic in sub.topics:
                sub.queue.append((topic, decode(json.loads(wire))))

    def tap(self, fn):
        """fn(topic, msg) for every message, used by the metrics recorder."""
        self.taps.append(fn)

    def listen(self, topic, fn):
        """fn(msg) right when a message on `topic` is published (the simulated Quest answers clock requests so)."""
        self.listeners.setdefault(topic, []).append(fn)


class LocalPublisher:
    def __init__(self, bus):
        self.bus = bus

    def publish(self, topic, msg):
        self.bus.publish(topic, msg)

    def close(self):
        pass


class LocalSubscriber:
    """Same interface as interfaces.bus.Subscriber."""

    def __init__(self, bus, topics, allow_ground_truth=False):
        self.bus = bus
        self.topics = [topics] if isinstance(topics, str) else list(topics)
        hidden = [t for t in self.topics if t.startswith(GROUND_TRUTH_PREFIX)]
        if hidden and not allow_ground_truth:
            raise GroundTruthAccessError(f"{hidden} is sim ground truth, not for algorithms")
        self.queue = deque()
        self._latest = {}
        self._stamps = {}
        bus.subscribers.append(self)

    def recv(self, timeout_ms=None):
        if not self.queue:
            return None
        topic, msg = self.queue.popleft()
        self._latest[topic] = msg
        self._stamps[topic] = self.bus.clock.time()
        return topic, msg

    def drain(self):
        out = []
        while self.queue:
            out.append(self.recv(0))
        return out

    def latest(self, topic, max_age=None):
        self.drain()
        if topic not in self._latest:
            return None
        if max_age is not None and self.bus.clock.time() - self._stamps[topic] > max_age:
            return None
        return self._latest[topic]

    def close(self):
        if self in self.bus.subscribers:
            self.bus.subscribers.remove(self)


def load_class(spec):
    module_name, cls_name = spec.split(":")
    return getattr(importlib.import_module(module_name), cls_name)


class Harness:
    """Event queue over sim time. Periodic tasks run at fixed rates (physics at the model timestep), one-shot
    events at given times. Tasks due at the same time run in the order they were added."""

    def __init__(self, world, viewer=False, realtime=0.0):
        self.world = world
        self.clock = SimClock()
        self.bus = LocalBus(self.clock)
        self.queue = []
        self.counter = itertools.count()
        self.physics_hooks = []
        self.nodes = []
        self.realtime = realtime
        self.viewer = None
        self.dt = float(world.model.opt.timestep)
        self.clock.t = float(world.data.time)
        self.every(1.0 / self.dt, self._physics, priority=0)
        if viewer:
            import mujoco.viewer
            from sim.scene_builder import SSM_SPHERE_GROUP
            self.viewer = mujoco.viewer.launch_passive(world.model, world.data)
            self.viewer.opt.geomgroup[SSM_SPHERE_GROUP] = 1
            self.every(30.0, self._sync_viewer, priority=3)

    @property
    def now(self):
        return self.clock.t

    def _push(self, t, priority, fn):
        heapq.heappush(self.queue, (t, priority, next(self.counter), fn))

    def at(self, t, fn, priority=1):
        """Run fn() once at sim time t (not before now)."""
        self._push(max(t, self.now), priority, fn)

    def every(self, rate_hz, fn, priority=2, start=None):
        period = 1.0 / rate_hz
        t0 = self.now if start is None else start
        k = itertools.count()

        def tick():
            fn()
            self._push(t0 + (next(k) + 1) * period, priority, tick)
        self._push(t0, priority, tick)

    def _physics(self):
        self.world.step(1)
        for hook in self.physics_hooks:
            hook()

    def _sync_viewer(self):
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    @contextlib.contextmanager
    def patched(self):
        bus = self.bus
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch("time.time", self.clock.time))
            stack.enter_context(mock.patch("time.perf_counter", self.clock.perf_counter))
            stack.enter_context(mock.patch("interfaces.bus.Publisher", lambda cfg=None: LocalPublisher(bus)))
            stack.enter_context(mock.patch(
                "interfaces.bus.Subscriber",
                lambda topics, cfg=None, allow_ground_truth=False: LocalSubscriber(bus, topics, allow_ground_truth)))
            yield

    def subscriber(self, topics):
        return LocalSubscriber(self.bus, topics)

    def publish(self, topic, msg):
        with self.patched():
            self.bus.publish(topic, msg)

    def add_node(self, node, rate_hz=None, start=None):
        """Wire a Node to the local bus, run its setup now and its step at rate_hz (default: its own rate after
        setup)."""
        node.pub = LocalPublisher(self.bus)
        if node.subscribe:
            node.sub = LocalSubscriber(self.bus, node.subscribe)
        with self.patched():
            node.setup()
        self.nodes.append(node)
        self.every(float(rate_hz or node.rate_hz), node.step, start=start)
        return node

    def make_node(self, spec, params=None, rate_hz=None):
        return self.add_node(load_class(spec)(bus_cfg=None, **(params or {})), rate_hz=rate_hz)

    def run(self, until, stop=None):
        """Advance to sim time `until`, or until stop() is true (checked after every event)."""
        wall0, sim0 = time.monotonic(), self.now
        with self.patched():
            while self.queue and self.queue[0][0] <= until + 1e-9:
                t, _, _, fn = heapq.heappop(self.queue)
                self.clock.t = t
                fn()
                if self.realtime > 0:
                    ahead = (t - sim0) / self.realtime - (time.monotonic() - wall0)
                    if ahead > 0.002:
                        time.sleep(ahead)
                if stop is not None and stop():
                    return True
            self.clock.t = max(self.clock.t, until)
        return False

    def close(self):
        with self.patched():
            for node in reversed(self.nodes):
                node.teardown()
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
