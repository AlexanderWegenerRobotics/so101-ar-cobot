"""Packets exactly as the Quest app (HandStreamer, CobotBridge) writes them decode on the PC side."""
import json

import pytest

from interfaces.messages import ClockSyncReply, HandSample, Topic
from interfaces.quest_bridge import decode_from_quest

JOINT = [0.25, -0.05, 0.12]

TRACKED_LINE = json.dumps({"topic": "hand", "msg": {
    "type": "HandSample", "side": "right", "source": "quest", "stamp": 1764715000.25, "seq": 42,
    "tracked": True, "joints": [JOINT] * 26, "pinch": 0.1, "ray_origin": JOINT, "ray_dir": [1.0, 0.0, 0.0],
    "position": JOINT, "velocity": [0.31, -0.02, 0.0], "quest_stamp": 12345.678901, "confidence": 1.0,
}}, separators=(",", ":"))

UNTRACKED_LINE = json.dumps({"topic": "hand", "msg": {
    "type": "HandSample", "side": "left", "source": "quest", "stamp": 1764715000.25, "seq": 43,
    "tracked": False, "joints": [], "position": None, "velocity": None, "quest_stamp": 12345.7,
    "confidence": 0.0,
}}, separators=(",", ":"))

FIRST_TRACKED_LINE = TRACKED_LINE.replace('"velocity":[0.31,-0.02,0.0]', '"velocity":null')

CLOCK_LINE = ('{"topic":"clock/reply","msg":{"type":"ClockSyncReply","seq":7,"pc_send":1764715000.1234567,'
              '"quest_recv":12345.678901,"quest_send":12345.679401}}')


def decode_line(line, t_recv):
    packet = json.loads(line)
    return packet["topic"], decode_from_quest(packet["topic"], packet["msg"], t_recv)


def test_tracked_hand_sample():
    topic, msg = decode_line(TRACKED_LINE, 1764715000.3)
    assert topic == Topic.HAND
    assert isinstance(msg, HandSample)
    assert msg.tracked and msg.side == "right"
    assert msg.position == JOINT
    assert msg.velocity == [0.31, -0.02, 0.0]
    assert msg.quest_stamp == 12345.678901
    assert msg.seq == 42
    assert msg.confidence == 1.0
    assert msg.recv_stamp == 1764715000.3
    assert len(msg.joints) == 26


def test_first_sample_after_reacquire_has_no_velocity():
    _, msg = decode_line(FIRST_TRACKED_LINE, 1.0)
    assert msg.tracked and msg.velocity is None and msg.position == JOINT


def test_untracked_hand_sample():
    _, msg = decode_line(UNTRACKED_LINE, 2.0)
    assert not msg.tracked
    assert msg.position is None and msg.velocity is None
    assert msg.seq == 43 and msg.confidence == 0.0
    assert msg.quest_stamp == 12345.7


def test_clock_reply():
    t4 = 1764715000.1334567
    topic, msg = decode_line(CLOCK_LINE, t4)
    assert topic == Topic.CLOCK_REPLY
    assert isinstance(msg, ClockSyncReply)
    assert msg.seq == 7 and msg.pc_recv == t4
    assert msg.rtt() == pytest.approx(0.010 - 0.0005, abs=1e-6)
    t1 = 1764715000.1234567
    expected = ((12345.678901 - t1) + (12345.679401 - t4)) / 2
    assert msg.offset() == pytest.approx(expected, abs=1e-6)


def test_pose_stamp_and_fingertips_from_the_quest():
    line = TRACKED_LINE.replace('"quest_stamp":12345.678901', '"quest_stamp":12345.678901,"quest_pose_stamp":12345.702')
    _, msg = decode_line(line, 1764715000.3)
    assert msg.quest_stamp == 12345.678901 and msg.quest_pose_stamp == 12345.702
    assert list(msg.joint("index_tip")) == JOINT and list(msg.joint("thumb_tip")) == JOINT
    _, old = decode_line(TRACKED_LINE, 1764715000.3)
    assert old.quest_pose_stamp is None
    _, lost = decode_line(UNTRACKED_LINE, 1764715000.3)
    assert lost.joint("index_tip") is None
