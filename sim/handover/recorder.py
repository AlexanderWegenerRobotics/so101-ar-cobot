"""Records the Quest hand stream on the PC side, for replay in sim (`hand.motion.kind: replay`).

Start the Quest profile (`cobot-launch quest`, which runs the bridge), then in a second terminal:

    python -m sim.handover.recorder                       until Ctrl+C, to recordings/hand_<time>.jsonl
    python -m sim.handover.recorder --seconds 30 --out recordings/reach.jsonl

One JSON object per line: {"t": PC receive time, "topic": ..., "msg": encoded message}. Records `hand` and, so the
recording also shows what the PC made of it, `hand/state` and `latency` when they are on the bus. recordings/ is
gitignored.
"""
import argparse
import json
import time
from pathlib import Path

from interfaces.bus import Subscriber, load_bus_config
from interfaces.messages import Topic, encode

ROOT = Path(__file__).resolve().parents[2]
TOPICS = [Topic.HAND, Topic.HAND_STATE, Topic.LATENCY]


class HandRecorder:
    def __init__(self, path, topics=None, sub=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w")
        self.sub = sub or Subscriber(topics or TOPICS, load_bus_config())
        self.count = 0

    def write(self, topic, msg):
        self.file.write(json.dumps({"t": time.time(), "topic": topic, "msg": encode(msg)}) + "\n")
        self.count += 1

    def poll(self, timeout_ms=100):
        r = self.sub.recv(timeout_ms)
        if r is not None:
            self.write(*r)
        return r

    def close(self):
        self.file.close()
        self.sub.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args(argv)
    out = args.out or ROOT / "recordings" / f"hand_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    rec = HandRecorder(out)
    print(f"recording {', '.join(TOPICS)} to {out}, Ctrl+C to stop")
    t0 = time.time()
    try:
        while args.seconds is None or time.time() - t0 < args.seconds:
            rec.poll()
    except KeyboardInterrupt:
        pass
    finally:
        rec.close()
    print(f"{rec.count} messages")


if __name__ == "__main__":
    main()
