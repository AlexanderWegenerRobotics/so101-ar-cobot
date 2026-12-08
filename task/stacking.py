"""Collaborative stacking: the robot fetches every cube, the human builds a pyramid out of the robot's reach.

Pure logic for the task node, no bus:
- `pyramid_slots` / `Pyramid`: slot positions (bottom row along the stack's y axis, every upper cube centered on
  the two below it) and which slot is next (the first unfilled slot whose supports are filled). Placement is not
  verified, so slots fill in order as cubes are counted as placed.
- `best_order`: exact search (brute force) over the order of the remaining cubes, minimizing the robot's time with
  the allocator's time model: from where the robot is to the cube, pick, to the expected handover point, and from
  the end of the retreat to the next cube.
- `ready_point`: the get-ready spot for the hand next to the handover point.
- `ExitWatch`: a condition that must hold for `hold` seconds in a row (done detection per cube).
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Slot:
    index: int
    layer: int
    pos: np.ndarray
    supports: tuple


def pyramid_slots(layers, size, gap, origin, yaw_deg, table_z=0.0):
    """Slots bottom layer first, each layer left to right along the stack's y axis (base frame, cube centers)."""
    layers = [int(n) for n in layers]
    if any(b != a - 1 for a, b in zip(layers, layers[1:])):
        raise ValueError(f"layers must shrink by one per layer, not {layers}")
    yaw = math.radians(yaw_deg)
    axis = np.array([-math.sin(yaw), math.cos(yaw)])
    pitch = size + gap
    slots = []
    below = None
    for layer, n in enumerate(layers):
        first = len(slots)
        for j in range(n):
            xy = np.asarray(origin[:2], float) + axis * (j - (n - 1) / 2) * pitch
            pos = np.array([xy[0], xy[1], table_z + size / 2 + layer * size])
            supports = () if below is None else (below + j, below + j + 1)
            slots.append(Slot(len(slots), layer, pos, supports))
        below = first
    return slots


class Pyramid:
    def __init__(self, slots):
        self.slots = list(slots)
        self.filled = [False] * len(self.slots)

    @property
    def count(self):
        return sum(self.filled)

    @property
    def complete(self):
        return all(self.filled)

    def next_index(self):
        for s in self.slots:
            if not self.filled[s.index] and all(self.filled[i] for i in s.supports):
                return s.index
        return None

    def fill(self):
        i = self.next_index()
        if i is not None:
            self.filled[i] = True
        return i

    def reset(self):
        self.filled = [False] * len(self.slots)

    def state(self, size, yaw_deg, done):
        """The `TaskState.stack` dict (docs/interfaces.md)."""
        return {"slots": [[round(float(v), 4) for v in s.pos] for s in self.slots],
                "layers": [sum(1 for s in self.slots if s.layer == k) for k in range(self.slots[-1].layer + 1)]
                if self.slots else [], "size": size, "yaw_deg": yaw_deg, "filled": self.count,
                "next_slot": self.next_index(), "done": bool(done)}


def best_order(start, cubes, handover, after, travel, pick_time):
    """Exact search over every order of `cubes` ({tag: position}): the robot starts at `start`, fetches each cube
    (travel there, pick) and carries it to `handover`, and starts the next one from `after` (where the retreat ends).
    Returns (order, total seconds); ties go to the smaller tag sequence, so the result is deterministic."""
    tags = sorted(cubes)
    if not tags:
        return (), 0.0
    first = {t: travel(start, cubes[t]) for t in tags}
    later = {t: travel(after, cubes[t]) for t in tags}
    deliver = {t: pick_time + travel(cubes[t], handover) for t in tags}
    best = None
    for order in itertools.permutations(tags):
        total = first[order[0]] + sum(later[t] for t in order[1:]) + sum(deliver[t] for t in order)
        if best is None or total < best[1] - 1e-9:
            best = (order, total)
    return best


def ready_point(point, pan_axis, standoff):
    """`standoff` meters from the handover point away from the arm, along pan axis -> point, at the same height."""
    p = np.asarray(point, float).copy()
    d = p[:2] - np.asarray(pan_axis[:2], float)
    n = float(np.linalg.norm(d))
    if n > 1e-6:
        p[:2] += d / n * standoff
    return p


def retreat_end(point, pan_axis, lift, back):
    """Where the retreat after a handover ends: up by `lift` and `back` toward the pan axis (task/handover.py)."""
    p = np.asarray(point, float).copy()
    d = np.asarray(pan_axis[:2], float) - p[:2]
    n = float(np.linalg.norm(d))
    if n > 1e-6:
        p[:2] += d / n * min(back, n)
    p[2] += lift
    return p


class ExitWatch:
    """True once `update` has seen its condition hold for `hold` seconds in a row; `since` is when it began."""

    def __init__(self, hold):
        self.hold = hold
        self.since = None

    def update(self, now, condition):
        if not condition:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.hold
