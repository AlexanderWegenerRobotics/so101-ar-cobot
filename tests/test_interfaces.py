import json
import logging
import socket
import time

import numpy as np
import pytest

from interfaces.config import (load_hand_tracking_config, load_handover_config, load_ssm_config)
from interfaces.messages import (ClockSyncReply, ClockSyncRequest, HandoverGoal, HandSample, HandState,
                                 LatencyReport, SafetyState, SpeedCommand, SupervisorMode, ToolTarget, decode,
                                 encode)
from interfaces.quest_bridge import Client, decode_from_quest, encode_line, stamped_at_send


def roundtrip(msg):
    return decode(json.loads(json.dumps(encode(msg))))


def test_hand_sample_roundtrip():
    msg = HandSample(side="right", tracked=True, joints=[[0.1, 0.2, 0.3]] * 26, position=[0.3, 0.0, 0.1],
                     velocity=[0.5, 0.0, 0.0], quest_stamp=1234.5, seq=17, confidence=0.9, recv_stamp=99.0)
    back = roundtrip(msg)
    assert isinstance(back, HandSample)
    assert back == msg


def test_hand_state_roundtrip_and_std():
    P = np.diag([0.01 ** 2, 0.02 ** 2, 0.03 ** 2, 0.1, 0.1, 0.1])
    msg = HandState(side="left", valid=True, position=[0.2, 0.1, 0.1], velocity=[0, 0, 0], covariance=P,
                    sample_age=0.04, recv_stamp=10.0, seq=3)
    back = roundtrip(msg)
    assert isinstance(back, HandState)
    assert np.allclose(back.covariance, P)
    assert back.position_std([1, 0, 0]) == pytest.approx(0.01)
    assert back.position_std([0, 0, 2]) == pytest.approx(0.03)
    assert back.position_std() == pytest.approx(0.03)
    assert HandState(side="left", valid=False).position_std() is None


def test_supervisor_mode_serializes_as_string():
    s = SafetyState.from_command(SpeedCommand(0.4, reason="closing"), mode=SupervisorMode.MONITORED_STOP,
                                 protective_distance=0.3, closing_speed=0.8, hand_stamp=5.0)
    d = json.loads(json.dumps(encode(s)))
    assert d["mode"] == "monitored_stop"
    back = decode(d)
    assert back.mode == SupervisorMode.MONITORED_STOP
    assert back.command == SpeedCommand(0.4, False, "closing")


def test_safety_state_old_payload_still_decodes():
    back = decode({"type": "SafetyState", "speed_scale": 1.0, "stop": False, "zone": "clear", "reason": "",
                   "min_distance": None, "raw_distance": None, "stamp": 1.0})
    assert back.mode == SupervisorMode.NORMAL
    assert back.fallback is False


def test_speed_command_clamps():
    assert SpeedCommand(1.7).speed_scale == 1.0
    assert SpeedCommand(-0.2).speed_scale == 0.0
    assert SpeedCommand(0.8, stop=True).speed_scale == 0.0


def test_latency_report_and_handover_goal_roundtrip():
    rep = LatencyReport(clock_offset=0.12, synced=True, rtt=0.008, comm_mean=0.02, comm_p95=0.03, comm_max=0.05,
                        processing_mean=0.005, processing_p95=0.008, processing_max=0.012, tracking_latency=0.03,
                        total_p95=0.068, budget=0.1, budget_exceeded=False, window=2.0, samples=120)
    assert roundtrip(rep) == rep
    goal = HandoverGoal("h1", ToolTarget([0.22, 0.05, 0.12], pitch=0.0), tag_id=11, side="right")
    back = roundtrip(goal)
    assert isinstance(back.target, ToolTarget)
    assert back == goal


def test_clock_sync_math():
    offset, d_out, d_back, hold = 1000.25, 0.006, 0.004, 0.002
    t1 = 50.0
    t2 = t1 + d_out + offset
    t3 = t2 + hold
    t4 = t3 - offset + d_back
    r = roundtrip(ClockSyncReply(seq=1, pc_send=t1, quest_recv=t2, quest_send=t3, pc_recv=t4))
    assert r.rtt() == pytest.approx(d_out + d_back)
    assert r.offset() == pytest.approx(offset + (d_out - d_back) / 2)


def test_bridge_decodes_hand_by_topic_and_stamps():
    legacy = {"type": "HandState", "side": "right", "tracked": True, "joints": [], "pinch": 0.0,
              "source": "quest", "stamp": 1.0}
    msg = decode_from_quest("hand", legacy, 42.0)
    assert isinstance(msg, HandSample)
    assert msg.recv_stamp == 42.0
    assert msg.seq is None and msg.position is None
    reply = decode_from_quest("clock/reply", {"type": "ClockSyncReply", "seq": 3, "pc_send": 1.0,
                                              "quest_recv": 2.0, "quest_send": 2.1}, 1.2)
    assert reply.pc_recv == 1.2


def test_bridge_stamps_clock_request_at_send():
    a, b = socket.socketpair()
    client = Client(a, ("test", 0), logging.getLogger("test"))
    try:
        req = ClockSyncRequest(seq=7, pc_send=0.0)
        t0 = time.time()
        client.send(stamped_at_send("clock/request", req))
        client.send(encode_line("safety", SafetyState(1.0)))
        b.settimeout(2.0)
        data = b""
        while data.count(b"\n") < 2:
            data += b.recv(65536)
        first, second = [json.loads(x) for x in data.splitlines()[:2]]
        assert first["topic"] == "clock/request"
        assert first["msg"]["seq"] == 7
        assert first["msg"]["pc_send"] >= t0
        assert second["topic"] == "safety"
    finally:
        client.close()
        b.close()


def test_config_files_match_dataclasses():
    ht = load_hand_tracking_config()
    assert ht.latency.budget > 0 and ht.kalman.meas_pos_std > 0
    ssm = load_ssm_config()
    assert 1.6 <= ssm.human_speed_fallback_far <= ssm.human_speed_fallback <= 2.0
    ho = load_handover_config()
    assert ho.reachable_region.contains(ho.reachable_region.clamp([1.0, -1.0, 0.0]))
    assert load_ssm_config({"sigma_factor": 2.0}).sigma_factor == 2.0


def test_config_rejects_unknown_keys():
    with pytest.raises(KeyError):
        load_ssm_config({"sigma_factr": 2.0})
    with pytest.raises(KeyError):
        load_hand_tracking_config({"kalman": {"typo": 1}})
