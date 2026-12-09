"""Live check of the headset's robot frame: where the Quest puts your right index fingertip in the base frame,
against points whose base frame position is known.

    python -m tools.frame_check            next to python launch.py real_quest_nocubes (or any real_quest profile)

Touch a QR code center on the sheet (W1, W2, W3) or the gripper tip with the index fingertip and hold still. The
line shows the fingertip and its offset dx dy dz (mm) to the nearest reference. Offsets that stay the same at every
reference are the frame (QR calibration); offsets that only show at the gripper are the arm placement on the sheet.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from interfaces.bus import Subscriber
from interfaces.messages import Topic
ROOT = Path(__file__).resolve().parents[1]
MARKERS = ROOT / "config" / "world_markers.yaml"


def references():
    with open(MARKERS) as f:
        markers = yaml.safe_load(f)["markers"]
    return {m["name"]: np.array(m["pos"], dtype=float) for m in markers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="right")
    ap.add_argument("--joint", default="index_tip")
    ap.add_argument("--rate", type=float, default=4.0)
    args = ap.parse_args()
    refs = references()
    sub = Subscriber([Topic.HAND, Topic.ARM_STATE])
    tip, tool, last = None, None, 0.0
    while True:
        r = sub.recv(timeout_ms=200)
        if r is not None:
            topic, msg = r
            if topic == Topic.HAND and msg.side == args.side:
                tip = msg.joint(args.joint) if msg.tracked else None
            elif topic == Topic.ARM_STATE and msg.tool is not None:
                tool = np.array(msg.tool.pos, dtype=float)
        if time.time() - last < 1.0 / args.rate:
            continue
        last = time.time()
        if tip is None:
            print("hand not tracked (or held back until the QR frame is placed)")
            continue
        named = dict(refs)
        if tool is not None:
            named["gripper"] = tool
        name, ref = min(named.items(), key=lambda kv: np.linalg.norm(tip - kv[1]))
        d = (tip - ref) * 1000
        print(f"tip [{tip[0]:+.3f} {tip[1]:+.3f} {tip[2]:+.3f}] m   nearest {name:7s} dx {d[0]:+5.0f} dy {d[1]:+5.0f} "
              f"dz {d[2]:+5.0f} mm   |d| {np.linalg.norm(d):4.0f} mm")


if __name__ == "__main__":
    main()
