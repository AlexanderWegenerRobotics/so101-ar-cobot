"""Drive the task node from a terminal, like the wrist menu does: python launch.py real_quest (or any profile with the
task node) must be running.

    python -m tools.task_cmd stacking        switch the scenario (sorting | stacking | handover)
    python -m tools.task_cmd start           Go
    python -m tools.task_cmd pause
    python -m tools.task_cmd stacking start  both, in that order

Sorting needs the two bins (AprilTags 1 and 2) in the table camera's view, stacking does not.
"""
import argparse
import time

from interfaces.bus import Publisher
from interfaces.messages import OperatorCommand, Topic

SCENARIOS = ("sorting", "stacking", "handover")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("commands", nargs="+", choices=SCENARIOS + ("start", "pause"))
    args = ap.parse_args()
    pub = Publisher()
    time.sleep(0.5)   # the broker drops messages from a publisher it has not seen yet
    for c in args.commands:
        msg = OperatorCommand("set_scenario", mode=c) if c in SCENARIOS else OperatorCommand(c)
        pub.publish(Topic.OPERATOR_COMMAND, msg)
        print(f"sent {msg.kind}{' ' + c if c in SCENARIOS else ''}")
        # a scenario switch sends the arm home and resets the trial, which ignores Go until it is done
        time.sleep(8.0 if c in SCENARIOS and c != args.commands[-1] else 0.5)
    pub.close()


if __name__ == "__main__":
    main()
