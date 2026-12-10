#!/usr/bin/env python3
"""
smolvla_adapter.py
──────────────────────────────────────────────────────────────────────────────
SmolVLA (450M) inference adapter for MARSAI.

SmolVLA is a compact Vision-Language-Action model from HuggingFace (~450M
params, ~2GB weights). We use it as the first VLA ablation baseline, replacing
the Nemotron Nano 8B LLM backbone for action generation on the Go1 ground
robots.

Hardware target: one CUDA GPU with >= 4 GB VRAM (HiPerGator L4, or the
local RTX 4060 Ti). ~450M params in float32 is ~2 GB.

Installation (run once, in its OWN environment; LeRobot needs Python >= 3.12
and transformers 5.x, which clashes with SpatialVLA's Python 3.10 / 4.47):
    conda create -n smolvla_env python=3.12 -y
    conda activate smolvla_env
    pip install "lerobot[smolvla]"

Model download (auto on first use, ~2 GB):
    'lerobot/smolvla_base' from the Hugging Face Hub, cached under $HF_HOME.

Inputs:
    The observation is built from policy.config.input_features at load time,
    so it always matches the checkpoint: every VISUAL feature (camera) gets the
    frame (or a blank gray frame), every STATE feature gets zeros (MARSAI has
    no arm joint state), and the instruction goes in "task". Inputs go through
    LeRobot's pretrained pre-processor (tokenise + normalise).

Action space mapping:
    smolvla_base was pretrained on arm datasets; its action is joint-space
    (the dimension is logged at startup). We map the NORMALISED action
    (roughly [-1, 1], before un-normalisation) to MARSAI's nav directives:
        action[0]        -> forward / back-off
        action[yaw_idx]  -> rotate   (index 5, or dim-2 if dim <= 6)
        action[-1]       -> confidence proxy (gripper channel)
    The un-normalised action is also returned (vla_unnorm) for inspection.

    The mapping is intentionally simple for the ablation baseline — the goal
    is to measure whether VLA-style visual grounding improves task success rate
    over the pure-LLM Nemotron baseline, not to get optimal VLA performance.

Usage:
    from smolvla_adapter import SmolVLAAdapter
    adapter = SmolVLAAdapter()
    directive = adapter.predict(obs_image_path, task_instruction, context)
"""

import json
import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ── Action dimension mapping ──────────────────────────────────────────────────
# Indices into the NORMALISED action vector. smolvla_base's action is
# joint-space, so these are arbitrary-but-fixed choices, not physical axes.
ACTION_X_IDX     = 0   # treated as forward component
ACTION_YAW_IDX   = 5   # treated as yaw (falls back to dim-2 if dim <= 6)
# confidence proxy = last channel (gripper on arm datasets)

FORWARD_THRESHOLD  = 0.1   # action[0] > threshold → "move"
ROTATE_THRESHOLD   = 0.15  # |action[5]| > threshold → "rotate"
CONF_SCALE         = 0.5   # gripper range [-1,1] → shift to [0,1] confidence


class SmolVLAAdapter:
    """
    Wraps the SmolVLA model for MARSAI nav directive generation.

    Parameters
    ----------
    device        : 'cuda' | 'cpu' | 'auto'  (auto selects cuda if available)
    dtype         : torch.float16 (default) or torch.float32
    model_name    : HuggingFace model id (default: lerobot/smolvla-base)
    warmup        : run a dummy forward pass on init to avoid first-call latency
    """

    def __init__(
        self,
        device: str = "auto",
        model_name: str = "lerobot/smolvla_base",
        warmup: bool = True,
    ):
        from lerobot.configs.types import FeatureType
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.label  = model_name.split("/")[-1]

        logger.info(f"[SmolVLA] Loading {model_name} on {device}…")
        t0 = time.time()
        self.policy = SmolVLAPolicy.from_pretrained(model_name).to(device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            model_name,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        logger.info(f"[SmolVLA] Loaded in {time.time()-t0:.1f}s")

        feats = self.policy.config.input_features
        self.image_feats = {k: tuple(f.shape) for k, f in feats.items() if f.type == FeatureType.VISUAL}
        self.state_feats = {k: tuple(f.shape) for k, f in feats.items() if f.type == FeatureType.STATE}
        act = [f for f in self.policy.config.output_features.values() if f.type == FeatureType.ACTION]
        self.action_dim = int(act[0].shape[0]) if act else None
        logger.info(f"[SmolVLA] Cameras: {self.image_feats}")
        logger.info(f"[SmolVLA] State:   {self.state_feats}")
        logger.info(f"[SmolVLA] Action dim: {self.action_dim}")

        if warmup:
            self._warmup()

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(
        self,
        image_path: Optional[str],
        task_instruction: str,
        context: dict,
    ) -> dict:
        """
        Generate a MARSAI nav directive from a camera frame + task description.

        image_path        : path to a camera frame (jpg/png) on THIS host; None
                            or missing -> blank gray frame
        task_instruction  : natural-language task description from orchestrator
        context           : dict with keys: current_pose, next_waypoints,
                            obstacle_dist_m, detected

        Returns a dict with keys: action, confidence, reason, vla_raw
        (normalised action), vla_unnorm, latency_ms.
        """
        obs = self._build_obs(image_path, task_instruction)
        t0  = time.time()

        with torch.inference_mode():
            # select_action keeps a queue of 50 future actions from one chunk;
            # reset so every decision point is answered fresh for ITS prompt.
            self.policy.reset()
            batch      = self.preprocess(obs)
            norm_act   = self.policy.select_action(batch)
            unnorm_act = self.postprocess(norm_act.clone())

        latency_ms = (time.time() - t0) * 1000
        logger.debug(f"[SmolVLA] Inference {latency_ms:.1f} ms")

        action_vec = norm_act.squeeze().detach().cpu().float().numpy()
        directive  = self._map_action(action_vec, context, latency_ms)
        directive["vla_unnorm"] = (
            torch.as_tensor(unnorm_act).squeeze().detach().cpu().float().numpy().tolist()
        )
        return directive

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build_obs(self, image_path: Optional[str], instruction: str) -> dict:
        """Observation dict keyed exactly as the checkpoint's input_features."""
        if image_path and Path(image_path).exists():
            img = Image.open(image_path).convert("RGB")
        else:
            img = Image.new("RGB", (224, 224), color=(128, 128, 128))

        obs = {}
        for key, shape in self.image_feats.items():
            h, w = (shape[1], shape[2]) if len(shape) == 3 else (224, 224)
            arr = np.array(img.resize((w, h)), dtype=np.float32) / 255.0
            obs[key] = torch.from_numpy(arr).permute(2, 0, 1).contiguous()   # (C,H,W) in [0,1]
        for key, shape in self.state_feats.items():
            obs[key] = torch.zeros(shape, dtype=torch.float32)
        obs["task"] = instruction
        return obs

    def _map_action(
        self, action_vec: np.ndarray, context: dict, latency_ms: float
    ) -> dict:
        """
        Map SmolVLA 7-DOF continuous action to a MARSAI nav directive.

        The mapping is a simple threshold rule — intentionally minimal for
        the ablation baseline. The key ablation question is whether VLA visual
        grounding changes *what* action is chosen, not whether the mapping is
        sophisticated.
        """
        action_vec = np.atleast_1d(action_vec)
        n       = len(action_vec)
        yaw_idx = ACTION_YAW_IDX if n > 6 else max(n - 2, 0)
        x_vel   = float(action_vec[ACTION_X_IDX]) if n > ACTION_X_IDX else 0.0
        yaw_vel = float(action_vec[yaw_idx])      if n > 1 else 0.0
        gripper = float(action_vec[-1])           if n > 0 else 0.0

        # Confidence proxy: shift gripper from [-1,1] to [0,1]
        confidence = float(np.clip((gripper + 1.0) * CONF_SCALE, 0.0, 1.0))

        obstacle_dist = float(context.get("obstacle_dist_m", float("inf")))

        # Obstacle override — always stop if too close regardless of VLA output
        if obstacle_dist < 0.3:
            return {
                "action":     "stop",
                "confidence": confidence,
                "reason":     f"Obstacle at {obstacle_dist:.2f} m — VLA overridden by safety stop",
                "vla_raw":    action_vec.tolist(),
                "latency_ms": latency_ms,
            }

        # Map to discrete action
        if abs(yaw_vel) > ROTATE_THRESHOLD and abs(yaw_vel) > abs(x_vel):
            action = "rotate"
            reason = f"VLA yaw component {yaw_vel:.2f} > threshold {ROTATE_THRESHOLD}"
        elif x_vel > FORWARD_THRESHOLD:
            action = "move"
            reason = f"VLA x component {x_vel:.2f} > threshold {FORWARD_THRESHOLD}"
        elif x_vel < -FORWARD_THRESHOLD:
            action = "stop"
            reason = f"VLA x component {x_vel:.2f} < -{FORWARD_THRESHOLD} (back-off signal)"
        else:
            action = "stop"
            reason = f"VLA output below thresholds (x={x_vel:.2f}, yaw={yaw_vel:.2f})"

        return {
            "action":     action,
            "confidence": confidence,
            "reason":     reason,
            "vla_raw":    action_vec.tolist(),
            "latency_ms": latency_ms,
        }

    def _warmup(self):
        """Dummy forward pass to compile kernels and avoid first-call latency spike."""
        logger.info("[SmolVLA] Running warmup pass…")
        try:
            out = self.predict(None, "warmup", {})
            logger.info(f"[SmolVLA] Warmup complete. Sample vla_raw: {out['vla_raw']}")
        except Exception:
            # A failed warmup means every /generate would fail too: stop here
            # with the traceback instead of serving a broken model.
            logger.error("[SmolVLA] Warmup FAILED — fix this before running trials.", exc_info=True)
            raise
