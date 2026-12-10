#!/usr/bin/env python3
"""
spatialvla_adapter.py
──────────────────────────────────────────────────────────────────────────────
SpatialVLA inference adapter for MARSAI (drone-side VLA ablation).

SpatialVLA (IPEC-COMMUNITY/spatialvla-4b-224-pt, MIT licence) is a PaliGemma-2
based Vision-Language-Action model pretrained on Open X-Embodiment + RH20T. It
adds Ego3D position encoding and "adaptive action grids", so it reasons about
3D translation directly. That makes it a natural VLA baseline for the drone,
whose navigation is 3D waypoint following, whereas SmolVLA is the ground-robot
baseline.

Hardware target: one HiPerGator GPU (L4 24 GB is enough) (bfloat16 weights are ~8-9 GB). It does NOT
fit comfortably next to Ollama on the 4060 Ti, so run it on the cluster and
tunnel port 8003 back (see README.md).

Installation (once, in a Python >= 3.10 env):
    pip install "transformers>=4.47.0" torch torchvision accelerate pillow numpy

IMPORTANT — what is and is not verified
    The load / predict / decode calls follow the official model-card example:
        processor = AutoProcessor.from_pretrained(name, trust_remote_code=True)
        model     = AutoModel.from_pretrained(name, trust_remote_code=True,
                                              torch_dtype=torch.bfloat16).eval().cuda()
        inputs    = processor(images=[image], text=prompt, return_tensors="pt")
        out       = model.predict_action(inputs)
        actions   = processor.decode_actions(out, unnorm_key="bridge_orig/1.0.0")
    The mapping from the 7-DOF output to MARSAI directives below is OUR design
    and every threshold is an uncalibrated first guess. Run once with a real
    GPU, look at `vla_raw` in the responses, then tune the constants.

Action space (SpatialVLA output, 7 values):
    [dx, dy, dz, droll, dpitch, dyaw, gripper]
    Translation/rotation are per-step deltas (metres / radians) in the camera
    frame. We treat the drone camera as forward-facing: x forward, y left,
    z up (ROS REP-103 body frame, same as drone_node.py).

Directive schema (superset-compatible with nano_server.py):
    {"action": "move|rotate|stop|report", "waypoint": [x, y, z],
     "yaw_deg": float, "confidence": float, "reason": str,
     "vla_raw": [7 floats], "latency_ms": float, "model": str}
"""

import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL      = "IPEC-COMMUNITY/spatialvla-4b-224-pt"
DEFAULT_UNNORM_KEY = "bridge_orig/1.0.0"   # model-card example key

# ── Action → directive mapping constants (UNCALIBRATED — tune on real output) ─
TRANSLATION_EPS_M = 0.005   # |translation| below this counts as "no move"
YAW_EPS_RAD       = 0.05    # |dyaw| below this counts as "no rotate"
WAYPOINT_STEP_M   = 3.0     # length of emitted waypoint hop (dispatcher GRID_STEP)
ROTATE_STEP_DEG   = 30.0    # fixed discrete turn emitted for "rotate"
ALT_MIN_M         = 2.0     # waypoint altitude clamp
ALT_MAX_M         = 10.0
CRUISE_ALT_M      = 5.0     # drone_node.py default cruise_altitude

# ── Safety overrides (same spirit as the SmolVLA adapter's 0.3 m stop) ───────
OBSTACLE_STOP_M   = 1.0     # static obstacle closer than this → stop
PEER_HARD_STOP_M  = 3.0     # drone_avoidance.py hard_stop_radius

SURVIVOR_KEYWORDS = ("survivor", "thermal", "person", "human")

PROMPT_MODES = ("task", "task+goal")


# ── Pure helpers (no torch import — unit-testable anywhere) ──────────────────

def _pose(context: dict) -> tuple:
    p = context.get("current_pose") or {}
    return (
        float(p.get("x", 0.0)),
        float(p.get("y", 0.0)),
        float(p.get("z", CRUISE_ALT_M)),
        float(p.get("yaw", 0.0)),          # degrees, as in drone_node.py
    )


def goal_clause(context: dict) -> str:
    """Describe the first waypoint relative to the drone's body frame."""
    wps = context.get("next_waypoints") or []
    if not wps:
        return ""
    x, y, z, yaw = _pose(context)
    tx, ty = float(wps[0][0]), float(wps[0][1])
    tz = float(wps[0][2]) if len(wps[0]) > 2 else z
    dx, dy, dz = tx - x, ty - y, tz - z
    psi  = math.radians(yaw)
    fwd  =  dx * math.cos(psi) + dy * math.sin(psi)
    left = -dx * math.sin(psi) + dy * math.cos(psi)

    parts = []
    if abs(fwd) >= 0.5:
        parts.append(f"{abs(fwd):.1f} m {'forward' if fwd > 0 else 'backward'}")
    if abs(left) >= 0.5:
        parts.append(f"{abs(left):.1f} m {'left' if left > 0 else 'right'}")
    if abs(dz) >= 0.5:
        parts.append(f"{abs(dz):.1f} m {'up' if dz > 0 else 'down'}")
    if not parts:
        return " The target has been reached."
    return " The target is " + ", ".join(parts) + "."


def build_instruction(task: str, context: dict, mode: str = "task+goal") -> str:
    """
    Build the language prompt.

    mode="task"       : orchestrator text verbatim (parity with SmolVLA, which
                        also receives only the text + image).
    mode="task+goal"  : adds the body-frame goal clause (parity with the
                        information Nano gets through its context JSON).
    """
    if mode not in PROMPT_MODES:
        raise ValueError(f"prompt mode must be one of {PROMPT_MODES}, got {mode!r}")
    task = (task or "Navigate to the next waypoint safely.").strip()
    text = f"What action should the robot take? {task}"
    if mode == "task+goal":
        text += goal_clause(context)
    return text


def extract_action_vector(decoded) -> np.ndarray:
    """
    Normalise whatever decode_actions returned into a flat float vector of the
    first 7 values. Handles {"actions": ...}, ndarray, nested lists.
    """
    if isinstance(decoded, dict):
        for key in ("actions", "action"):
            if key in decoded:
                decoded = decoded[key]
                break
        else:
            raise ValueError(f"decode_actions dict has no 'actions' key: {list(decoded)}")
    arr = np.asarray(decoded, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr.reshape(-1, arr.shape[-1])[0]
    if arr.size < 7:
        raise ValueError(f"expected >= 7 action values, got shape {arr.shape}")
    return arr[:7]


def map_action(
    action_vec: np.ndarray,
    context: dict,
    latency_ms: float = 0.0,
    detection_handoff: bool = False,
    model_label: str = "spatialvla-4b-224-pt",
) -> dict:
    """Map a 7-DOF SpatialVLA action to a MARSAI drone directive."""
    x, y, z, yaw_deg = _pose(context)
    t        = np.asarray(action_vec[:3], dtype=np.float64)
    dyaw     = float(action_vec[5])
    gripper  = float(action_vec[6])
    t_norm   = float(np.linalg.norm(t))

    # Confidence proxy. The gripper channel is NOT a calibrated probability;
    # it is kept only for parity with the SmolVLA adapter. Treat as a signal
    # to be validated, not as a trustworthy escalation trigger.
    confidence = float(np.clip(gripper, 0.0, 1.0))

    base = {
        "waypoint":   [x, y, z],
        "yaw_deg":    0.0,
        "confidence": confidence,
        "vla_raw":    [float(v) for v in action_vec],
        "latency_ms": latency_ms,
        "model":      model_label,
    }

    obstacle_dist = float(context.get("obstacle_dist_m", float("inf")))
    nearest_peer  = float(context.get("nearest_peer_m",  float("inf")))

    # 1. Safety overrides — always win over the VLA.
    if nearest_peer < PEER_HARD_STOP_M:
        return {**base, "action": "stop",
                "reason": f"Peer drone at {nearest_peer:.2f} m < {PEER_HARD_STOP_M} m — safety stop"}
    if obstacle_dist < OBSTACLE_STOP_M:
        return {**base, "action": "stop",
                "reason": f"Obstacle at {obstacle_dist:.2f} m < {OBSTACLE_STOP_M} m — safety stop"}

    # 2. Optional rule-based hand-off: the VLA has no "report" output channel.
    if detection_handoff:
        detected = [str(d).lower() for d in (context.get("detected") or [])]
        if any(k in d for d in detected for k in SURVIVOR_KEYWORDS):
            return {**base, "action": "report",
                    "reason": f"Detection hand-off: {detected} (rule-based, not VLA output)"}

    # 3. Threshold rule on the VLA output.
    move_score   = t_norm / TRANSLATION_EPS_M
    rotate_score = abs(dyaw) / YAW_EPS_RAD

    if move_score < 1.0 and rotate_score < 1.0:
        return {**base, "action": "stop",
                "reason": f"VLA output below thresholds (|t|={t_norm:.4f} m, dyaw={dyaw:.3f} rad)"}

    if rotate_score > move_score:
        step = math.copysign(ROTATE_STEP_DEG, dyaw)
        return {**base, "action": "rotate", "yaw_deg": step,
                "reason": f"VLA yaw delta {dyaw:.3f} rad dominates (|t|={t_norm:.4f} m)"}

    # move: unit direction in the body frame → world frame → fixed-length hop
    u   = t / t_norm
    psi = math.radians(yaw_deg)
    wx  = x + WAYPOINT_STEP_M * (u[0] * math.cos(psi) - u[1] * math.sin(psi))
    wy  = y + WAYPOINT_STEP_M * (u[0] * math.sin(psi) + u[1] * math.cos(psi))
    wz  = float(np.clip(z + WAYPOINT_STEP_M * u[2], ALT_MIN_M, ALT_MAX_M))
    return {**base, "action": "move",
            "waypoint": [round(wx, 3), round(wy, 3), round(wz, 3)],
            "reason": f"VLA translation delta |t|={t_norm:.4f} m → {WAYPOINT_STEP_M:.1f} m hop"}


# ── Model wrapper ────────────────────────────────────────────────────────────

class SpatialVLAAdapter:
    """
    Parameters
    ----------
    device            : 'cuda' | 'cpu' | 'auto'
    dtype             : 'bfloat16' | 'float16' | 'float32' (cpu forces float32)
    model_name        : HuggingFace id (default IPEC-COMMUNITY/spatialvla-4b-224-pt)
    unnorm_key        : dataset key used to un-normalise actions
    prompt_mode       : 'task' | 'task+goal' (see build_instruction)
    detection_handoff : emit "report" on survivor detections (rule-based)
    warmup            : one dummy forward pass on init
    """

    def __init__(
        self,
        device: str = "auto",
        dtype: str = "bfloat16",
        model_name: str = DEFAULT_MODEL,
        unnorm_key: str = DEFAULT_UNNORM_KEY,
        prompt_mode: str = "task+goal",
        detection_handoff: bool = False,
        warmup: bool = True,
    ):
        import torch
        from transformers import AutoModel, AutoProcessor

        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"prompt_mode must be one of {PROMPT_MODES}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            dtype = "float32"          # bf16/fp16 on CPU is slow or unsupported
        torch_dtype = getattr(torch, dtype)

        self.device            = device
        self.model_name        = model_name
        self.unnorm_key        = unnorm_key
        self.prompt_mode       = prompt_mode
        self.detection_handoff = detection_handoff
        self.label             = model_name.split("/")[-1]
        self._torch            = torch

        logger.info(f"[SpatialVLA] Loading {model_name} on {device} ({dtype})…")
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = (
            AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch_dtype,
                                  low_cpu_mem_usage=True)  # job RAM is capped at 15 GB
            .eval()
            .to(device)
        )
        logger.info(f"[SpatialVLA] Loaded in {time.time() - t0:.1f}s")

        stats = getattr(self.processor, "statistics", None)
        if stats is not None:
            try:
                keys = list(stats.keys())
                logger.info(f"[SpatialVLA] Available unnorm_keys: {keys}")
                if unnorm_key not in keys:
                    logger.warning(
                        f"[SpatialVLA] unnorm_key {unnorm_key!r} not in available keys; "
                        f"pass --unnorm-key with one of {keys}"
                    )
            except Exception:
                pass

        if warmup:
            self._warmup()

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, image_path: Optional[str], task_instruction: str, context: dict) -> dict:
        prompt = build_instruction(task_instruction, context, self.prompt_mode)
        image  = self._load_image(image_path)

        t0 = time.time()
        with self._torch.no_grad():
            inputs  = self.processor(images=[image], text=prompt, return_tensors="pt")
            out     = self.model.predict_action(inputs)
            decoded = self.processor.decode_actions(out, unnorm_key=self.unnorm_key)
        latency_ms = (time.time() - t0) * 1000
        logger.debug(f"[SpatialVLA] inference {latency_ms:.1f} ms | prompt={prompt!r}")

        vec = extract_action_vector(decoded)
        return map_action(vec, context, latency_ms, self.detection_handoff, self.label)

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _load_image(image_path: Optional[str]):
        from PIL import Image
        if image_path and Path(image_path).exists():
            return Image.open(image_path).convert("RGB")
        # Blank frame → obs-less ablation mode (same as the SmolVLA adapter)
        return Image.new("RGB", (224, 224), color=(128, 128, 128))

    def _warmup(self):
        logger.info("[SpatialVLA] Running warmup pass…")
        try:
            self.predict(None, "warmup", {})
            logger.info("[SpatialVLA] Warmup complete.")
        except Exception as e:
            logger.warning(f"[SpatialVLA] Warmup failed (non-fatal): {e}")
