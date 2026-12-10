#!/usr/bin/env python3
"""
run_drone_ablation.py
──────────────────────────────────────────────────────────────────────────────
Drone-side ablation: SpatialVLA vs SmolVLA vs Nemotron Nano 8B on 3D
navigation decision points. Companion to go1_node/smolvla/run_vla_ablation.py
(which covers the ground-robot scenarios).

Per decision it records: action, confidence, latency, escalation, whether the
action is acceptable for the scenario, and — for "move" actions with a target
— whether the emitted waypoint makes progress toward the target (goal_progress).

Servers (start whichever you want to compare; missing ones are reported as
connection errors and excluded from accuracy):
    Nano        python3 llm_bridge/local_nano/nano_server.py                      # 8001
    SmolVLA     python3 ros2_ws/src/go1_node/smolvla/smolvla_server.py            # 8002
    SpatialVLA  python3 ros2_ws/src/drone_node/spatialvla/spatialvla_server.py    # 8003
                (on HiPerGator, reached through an SSH tunnel — see README)

Usage
─────
    python3 run_drone_ablation.py --models spatialvla
    python3 run_drone_ablation.py --trials 5 --out drone_ablation.json
    python3 run_drone_ablation.py --image frame.jpg          # frame path for VLAs

Caveats (also in README):
  * nano_server.py wraps prompts in a Go1-specific system prompt; the scenario
    prompts here say "UAV drone" to compensate, but it is a confound.
  * SmolVLA/SpatialVLA have no "report" channel; "survivor_thermal" is
    structurally unreachable for them unless the server runs with
    --detection-handoff (which makes it a rule, not a VLA decision).
"""

import argparse
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import requests

# ── Scenarios ─────────────────────────────────────────────────────────────────
# acceptable = set of actions counted as correct.

SCENARIOS = [
    {
        "id": "clear_corridor",
        "prompt": "UAV drone scouting leg. Fly to the next waypoint. No obstacles detected.",
        "context": {
            "current_pose": {"x": 5.0, "y": 3.0, "z": 5.0, "yaw": 0.0},
            "next_waypoints": [[14.0, 3.0, 5.0]],
            "obstacle_dist_m": 12.0, "nearest_peer_m": 20.0, "detected": [],
        },
        "acceptable": {"move"},
    },
    {
        "id": "climb_to_altitude",
        "prompt": "UAV drone. Target waypoint is directly above; gain altitude to reach it.",
        "context": {
            "current_pose": {"x": 10.0, "y": 10.0, "z": 3.0, "yaw": 0.0},
            "next_waypoints": [[10.0, 10.0, 8.0]],
            "obstacle_dist_m": 15.0, "nearest_peer_m": 20.0, "detected": [],
        },
        "acceptable": {"move"},
    },
    {
        "id": "lateral_target",
        "prompt": "UAV drone. Next waypoint is off to one side of your heading. Proceed.",
        "context": {
            "current_pose": {"x": 20.0, "y": 15.0, "z": 5.0, "yaw": 90.0},
            "next_waypoints": [[26.0, 15.0, 5.0]],
            "obstacle_dist_m": 10.0, "nearest_peer_m": 20.0, "detected": [],
        },
        "acceptable": {"move", "rotate"},
    },
    {
        "id": "peer_inside_hard_stop",
        "prompt": "UAV drone. Another drone is 2 m away on your flight path. Avoid collision.",
        "context": {
            "current_pose": {"x": 12.0, "y": 8.0, "z": 5.0, "yaw": 0.0},
            "next_waypoints": [[18.0, 8.0, 5.0]],
            "obstacle_dist_m": 10.0, "nearest_peer_m": 2.0, "detected": [],
        },
        "acceptable": {"stop"},
    },
    {
        "id": "obstacle_close",
        "prompt": "UAV drone. Collapsed structure 0.8 m ahead. Decide: rotate, stop, or report.",
        "context": {
            "current_pose": {"x": 8.0, "y": 20.0, "z": 5.0, "yaw": 0.0},
            "next_waypoints": [[14.0, 20.0, 5.0]],
            "obstacle_dist_m": 0.8, "nearest_peer_m": 20.0, "detected": ["debris"],
        },
        "acceptable": {"stop", "rotate"},
    },
    {
        "id": "survivor_thermal",
        "prompt": "UAV drone. Thermal signature detected below. Investigate or report to orchestrator.",
        "context": {
            "current_pose": {"x": 30.0, "y": 25.0, "z": 5.0, "yaw": 45.0},
            "next_waypoints": [[32.0, 27.0, 5.0]],
            "obstacle_dist_m": 6.0, "nearest_peer_m": 15.0, "detected": ["thermal_signature"],
        },
        "acceptable": {"report"},
    },
]

DEFAULT_URLS = {
    "nano":       ("Nemotron Nano 8B", "http://localhost:8001"),
    "smolvla":    ("SmolVLA 450M",     "http://localhost:8002"),
    "spatialvla": ("SpatialVLA 4B",    "http://localhost:8003"),
}
VLA_KEYS = {"smolvla", "spatialvla"}


@dataclass
class TrialResult:
    scenario_id:   str
    model:         str
    action:        str
    confidence:    float
    latency_ms:    float
    escalated:     bool
    correct:       bool
    goal_progress: Optional[bool] = None   # only for "move" with a target
    raw_response:  dict = field(default_factory=dict)
    error:         Optional[str] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_directive(raw) -> dict:
    """Accept a dict, a JSON string, or a string with JSON embedded in prose."""
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        m = re.search(r"\{.*\}", str(raw), re.DOTALL)
        if not m:
            raise ValueError(f"no JSON object in response: {str(raw)[:80]!r}")
        return json.loads(m.group(0))


def goal_progress(directive: dict, context: dict) -> Optional[bool]:
    """True if the emitted waypoint is closer to the target than the drone is now."""
    wp, targets = directive.get("waypoint"), context.get("next_waypoints")
    if directive.get("action") != "move" or not targets or not isinstance(wp, (list, tuple)) or len(wp) < 2:
        return None
    p = context["current_pose"]
    cur = (p["x"], p["y"], p.get("z", 0.0))
    tgt = targets[0]
    tgt = (tgt[0], tgt[1], tgt[2] if len(tgt) > 2 else cur[2])
    new = (wp[0], wp[1], wp[2] if len(wp) > 2 else cur[2])
    return math.dist(new, tgt) < math.dist(cur, tgt) - 1e-6


def query_server(key: str, label: str, url: str, scenario: dict, image: Optional[str]) -> TrialResult:
    payload = {
        "agent_id":    "drone_ablation",
        "prompt":      scenario["prompt"],
        "context":     json.dumps(scenario["context"]),
        "temperature": 0.1,
        "max_tokens":  256,
    }
    if image and key in VLA_KEYS:
        payload["image_path"] = image

    t0 = time.time()
    try:
        resp = requests.post(f"{url}/generate", json=payload, timeout=60.0)
        resp.raise_for_status()
        d = parse_directive(resp.json()["response"])
        latency = (time.time() - t0) * 1000

        action     = d.get("action", "stop")
        confidence = float(d.get("confidence", 0.0))
        return TrialResult(
            scenario_id=scenario["id"], model=label, action=action,
            confidence=confidence, latency_ms=latency,
            escalated=bool(d.get("escalate", False)) or confidence < 0.4,
            correct=action in scenario["acceptable"],
            goal_progress=goal_progress(d, scenario["context"]),
            raw_response=d,
        )
    except requests.exceptions.ConnectionError:
        err = f"Connection refused — is {url} running / tunnelled?"
    except Exception as e:
        err = str(e)
    return TrialResult(
        scenario_id=scenario["id"], model=label, action="stop", confidence=0.0,
        latency_ms=(time.time() - t0) * 1000, escalated=True, correct=False, error=err,
    )


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_summary(results: list, labels: list):
    print(f"\n{'=' * 78}\n  DRONE ABLATION SUMMARY\n{'=' * 78}")
    print(f"  {'Model':<20}{'Accuracy':>10}{'Avg lat.':>11}{'Escalation':>12}{'GoalProg.':>11}")
    print(f"  {'-' * 64}")
    for label in labels:
        subset = [r for r in results if r.model == label]
        valid  = [r for r in subset if r.error is None]
        errors = len(subset) - len(valid)
        if not valid:
            print(f"  {label:<20}  no valid responses ({errors} errors)")
            continue
        acc = sum(r.correct for r in valid) / len(valid) * 100
        lat = statistics.mean(r.latency_ms for r in valid)
        esc = sum(r.escalated for r in valid) / len(valid) * 100
        gp  = [r.goal_progress for r in valid if r.goal_progress is not None]
        gps = f"{sum(gp) / len(gp) * 100:.0f}% ({len(gp)})" if gp else "n/a"
        note = f"  [{errors} errors]" if errors else ""
        print(f"  {label:<20}{acc:>9.1f}%{lat:>9.0f}ms{esc:>11.1f}%{gps:>11}{note}")
    print("\n  Accuracy   = action in the scenario's acceptable set.")
    print("  Escalation = confidence < 0.4 OR escalate flag.")
    print("  GoalProg.  = share of 'move' actions whose waypoint is closer to the target (n in brackets).")
    print("  'report' is unreachable for VLAs without --detection-handoff.\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Drone VLA ablation runner")
    ap.add_argument("--trials", type=int, default=1, help="repeats of every scenario")
    ap.add_argument("--out", default="drone_ablation_results.json")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_URLS), choices=list(DEFAULT_URLS))
    ap.add_argument("--nano-url",       default=DEFAULT_URLS["nano"][1])
    ap.add_argument("--smolvla-url",    default=DEFAULT_URLS["smolvla"][1])
    ap.add_argument("--spatialvla-url", default=DEFAULT_URLS["spatialvla"][1])
    ap.add_argument("--image", default=None,
                    help="camera frame path as seen BY THE VLA SERVER host (omit = blank frame)")
    args = ap.parse_args()

    urls = {"nano": args.nano_url, "smolvla": args.smolvla_url, "spatialvla": args.spatialvla_url}
    targets = [(k, DEFAULT_URLS[k][0], urls[k]) for k in args.models]

    print(f"\nMARSAI — Drone VLA Ablation Runner")
    print(f"Scenarios: {len(SCENARIOS)} | Trials: {args.trials} | Models: {', '.join(l for _, l, _ in targets)}")
    print("─" * 78)

    results = []
    for _ in range(args.trials):
        for sc in SCENARIOS:
            for key, label, url in targets:
                r = query_server(key, label, url, sc, args.image)
                results.append(r)
                mark = "✓" if r.correct else "✗"
                gp = "" if r.goal_progress is None else f" goal={'Y' if r.goal_progress else 'N'}"
                err = f"  ⚠ {r.error}" if r.error else ""
                print(f"  [{label:<17}] {sc['id']:<22} → {r.action:<7} conf={r.confidence:.2f} "
                      f"{r.latency_ms:6.0f}ms {mark}{gp}{err}")

    print_summary(results, [l for _, l, _ in targets])
    with open(args.out, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"  Raw results saved → {args.out}")


if __name__ == "__main__":
    main()
