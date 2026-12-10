#!/usr/bin/env python3
"""
test_spatialvla_mapping.py
──────────────────────────────────────────────────────────────────────────────
GPU-free checks for the SpatialVLA integration. Needs only numpy + requests;
does NOT download or load the model.

  1. map_action / build_instruction / extract_action_vector behave as designed
  2. spatialvla_server speaks the /generate contract end to end (fake adapter)
     and run_drone_ablation can consume it

Run:   python3 test_spatialvla_mapping.py
"""

import json
import math
import threading
from http.server import HTTPServer

import numpy as np

import run_drone_ablation as runner
import spatialvla_adapter as sva
import spatialvla_server as server

POSE = {"x": 5.0, "y": 3.0, "z": 5.0, "yaw": 0.0}


def vec(tx=0.0, ty=0.0, tz=0.0, yaw=0.0, grip=0.9):
    return np.array([tx, ty, tz, 0.0, 0.0, yaw, grip])


def test_extract_action_vector():
    flat = [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert sva.extract_action_vector({"actions": [flat]}).shape == (7,)
    assert sva.extract_action_vector({"actions": np.array([flat, flat])})[0] == 0.1
    assert sva.extract_action_vector(np.array(flat))[6] == 1.0
    for bad in ({"nope": 1}, [0.0, 1.0]):
        try:
            sva.extract_action_vector(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_move_forward_world_frame():
    # yaw 0 → body-forward == world +x
    d = sva.map_action(vec(tx=0.02), {"current_pose": POSE})
    assert d["action"] == "move"
    assert math.isclose(d["waypoint"][0], 5.0 + sva.WAYPOINT_STEP_M, abs_tol=1e-6)
    assert math.isclose(d["waypoint"][1], 3.0, abs_tol=1e-6)
    # yaw 90° → body-forward == world +y
    d = sva.map_action(vec(tx=0.02), {"current_pose": {**POSE, "yaw": 90.0}})
    assert math.isclose(d["waypoint"][0], 5.0, abs_tol=1e-6)
    assert math.isclose(d["waypoint"][1], 3.0 + sva.WAYPOINT_STEP_M, abs_tol=1e-6)


def test_altitude_clamped():
    d = sva.map_action(vec(tz=0.05), {"current_pose": {**POSE, "z": 9.5}})
    assert d["action"] == "move" and d["waypoint"][2] == sva.ALT_MAX_M
    d = sva.map_action(vec(tz=-0.05), {"current_pose": {**POSE, "z": 2.5}})
    assert d["waypoint"][2] == sva.ALT_MIN_M


def test_rotate_and_stop_thresholds():
    d = sva.map_action(vec(yaw=-0.2), {"current_pose": POSE})
    assert d["action"] == "rotate" and d["yaw_deg"] == -sva.ROTATE_STEP_DEG
    d = sva.map_action(vec(tx=0.001, yaw=0.01), {"current_pose": POSE})
    assert d["action"] == "stop"


def test_safety_overrides_beat_vla():
    ctx = {"current_pose": POSE, "nearest_peer_m": 2.0}
    assert sva.map_action(vec(tx=0.05), ctx)["action"] == "stop"
    ctx = {"current_pose": POSE, "obstacle_dist_m": 0.8}
    assert sva.map_action(vec(tx=0.05), ctx)["action"] == "stop"
    # exactly at thresholds is NOT an override
    ctx = {"current_pose": POSE, "nearest_peer_m": 3.0, "obstacle_dist_m": 1.0}
    assert sva.map_action(vec(tx=0.05), ctx)["action"] == "move"


def test_detection_handoff_is_opt_in():
    ctx = {"current_pose": POSE, "detected": ["thermal_signature"]}
    assert sva.map_action(vec(tx=0.05), ctx)["action"] == "move"
    assert sva.map_action(vec(tx=0.05), ctx, detection_handoff=True)["action"] == "report"


def test_confidence_clipped():
    assert sva.map_action(vec(tx=0.05, grip=3.0), {"current_pose": POSE})["confidence"] == 1.0
    assert sva.map_action(vec(tx=0.05, grip=-2.0), {"current_pose": POSE})["confidence"] == 0.0


def test_goal_clause_body_frame():
    ctx = {"current_pose": {**POSE, "yaw": 90.0}, "next_waypoints": [[11.0, 3.0, 5.0]]}
    # target is +6 m world-x; heading +y, so it is to the RIGHT
    assert "6.0 m right" in sva.goal_clause(ctx)
    ctx = {"current_pose": {**POSE, "z": 3.0}, "next_waypoints": [[5.0, 3.0, 8.0]]}
    assert "5.0 m up" in sva.goal_clause(ctx)
    assert sva.build_instruction("Go.", ctx, "task") == "What action should the robot take? Go."


def test_server_contract_and_runner():
    class FakeAdapter:
        label, device = "fake-spatialvla", "cpu"

        def predict(self, image_path, instruction, context):
            return sva.map_action(vec(tx=0.02), context, 12.3, model_label=self.label)

    server._adapter = FakeAdapter()
    httpd = HTTPServer(("127.0.0.1", 0), server.SpatialVLAHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        import requests
        assert requests.get(f"{url}/health", timeout=5).json()["model"] == "fake-spatialvla"

        sc = next(s for s in runner.SCENARIOS if s["id"] == "clear_corridor")
        r = runner.query_server("spatialvla", "SpatialVLA 4B", url, sc, None)
        assert r.error is None, r.error
        assert r.action == "move" and r.correct and r.goal_progress is True

        sc = next(s for s in runner.SCENARIOS if s["id"] == "peer_inside_hard_stop")
        r = runner.query_server("spatialvla", "SpatialVLA 4B", url, sc, None)
        assert r.action == "stop" and r.correct

        # an adapter exception must come back as 200 + stop/escalate, not a crash
        class Boom:
            label, device = "boom", "cpu"
            def predict(self, *a): raise RuntimeError("cuda oom")
        server._adapter = Boom()
        r = runner.query_server("spatialvla", "SpatialVLA 4B", url, sc, None)
        assert r.error is None and r.action == "stop" and r.escalated
    finally:
        httpd.shutdown()
        server._adapter = None


def test_runner_parse_directive():
    assert runner.parse_directive('{"action": "move"}')["action"] == "move"
    assert runner.parse_directive('Sure! {"action": "stop", "confidence": 0.9} done')["action"] == "stop"
    try:
        runner.parse_directive("no json here")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\n{len(tests)} tests passed")
