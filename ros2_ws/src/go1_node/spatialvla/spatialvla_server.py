#!/usr/bin/env python3
"""
spatialvla_server.py
──────────────────────────────────────────────────────────────────────────────
HTTP inference server for SpatialVLA — same /generate contract as
nano_server.py (port 8001) and smolvla_server.py (port 8002).

Port assignments:  Nano = 8001 | SmolVLA = 8002 | SpatialVLA = 8003

POST /generate
  Request (JSON):
    agent_id    : str  — which drone is asking
    prompt      : str  — task instruction from the orchestrator
    context     : str  — JSON string: {current_pose, next_waypoints,
                         obstacle_dist_m, nearest_peer_m, detected}
    image_path  : str  — optional camera frame readable BY THE SERVER HOST
    temperature, max_tokens — accepted and ignored (interface compatibility)

  Response (JSON):
    response    : str   — JSON-encoded directive (see spatialvla_adapter.py)
    agent_id    : str
    model       : str
    latency_ms  : float — server-side wall time for the whole request

GET /health → {"status": "ok", "model": "...", "device": "..."}

Launch (on the GPU node):
    python3 spatialvla_server.py --port 8003 --device auto

NOTE: image_path is resolved on the machine running THIS server. If the server
runs on HiPerGator and frames live on your PC, copy them over or omit the
field (blank-frame mode).
"""

import argparse
import json
import logging
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("spatialvla_server")

_adapter = None
_adapter_kwargs: dict = {}


def get_adapter():
    """Lazy-load so import / CUDA errors surface with a clear traceback."""
    global _adapter
    if _adapter is None:
        from spatialvla_adapter import SpatialVLAAdapter
        _adapter = SpatialVLAAdapter(**_adapter_kwargs)
    return _adapter


class SpatialVLAHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        logger.debug(fmt % args)

    def do_GET(self):
        if self.path == "/health":
            adapter = get_adapter()
            self._respond(200, {
                "status": "ok",
                "model":  adapter.label,
                "device": str(adapter.device),
            })
        else:
            self._respond(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/generate":
            self._respond(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as e:
            self._respond(400, {"error": f"bad JSON: {e}"})
            return

        agent_id    = req.get("agent_id", "unknown")
        instruction = req.get("prompt", "Navigate to the next waypoint safely.")
        image_path  = req.get("image_path")

        raw_ctx = req.get("context") or "{}"
        try:
            context = json.loads(raw_ctx) if isinstance(raw_ctx, str) else dict(raw_ctx)
        except (json.JSONDecodeError, TypeError, ValueError):
            context = {}

        logger.info(f"[SpatialVLA] /generate — agent={agent_id}")
        t0 = time.time()
        try:
            adapter   = get_adapter()
            directive = adapter.predict(image_path, instruction, context)
            model     = adapter.label
        except Exception as e:
            logger.error(f"[SpatialVLA] Inference error: {e}", exc_info=True)
            # Safe stop + escalate; 200 so the caller does not crash.
            directive = {
                "action":     "stop",
                "waypoint":   None,
                "yaw_deg":    0.0,
                "confidence": 0.0,
                "reason":     f"SpatialVLA inference error: {e}",
                "escalate":   True,
            }
            model = "spatialvla-error"

        self._respond(200, {
            "agent_id":   agent_id,
            "response":   json.dumps(directive),
            "model":      model,
            "latency_ms": (time.time() - t0) * 1000,
        })

    def _respond(self, code: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    p = argparse.ArgumentParser(description="SpatialVLA inference server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8003,
                   help="default 8003 (Nano 8001, SmolVLA 8002)")
    p.add_argument("--device", default="auto", help="'cuda', 'cpu' or 'auto'")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--model", default="IPEC-COMMUNITY/spatialvla-4b-224-pt")
    p.add_argument("--unnorm-key", default="bridge_orig/1.0.0",
                   help="action un-normalisation key (see startup log for valid keys)")
    p.add_argument("--prompt-mode", default="task+goal", choices=["task", "task+goal"],
                   help="'task' = orchestrator text only (SmolVLA parity)")
    p.add_argument("--detection-handoff", action="store_true",
                   help="emit 'report' on survivor detections via a rule (VLA has no report channel)")
    args = p.parse_args()

    _adapter_kwargs.update(
        device=args.device, dtype=args.dtype, model_name=args.model,
        unnorm_key=args.unnorm_key, prompt_mode=args.prompt_mode,
        detection_handoff=args.detection_handoff, warmup=True,
    )

    logger.info("[SpatialVLA] Pre-loading model (first run downloads ~8 GB)…")
    get_adapter()

    server = HTTPServer((args.host, args.port), SpatialVLAHandler)
    logger.info(f"[SpatialVLA] Listening on {args.host}:{args.port}")
    logger.info(f"[SpatialVLA] POST /generate  |  GET /health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("[SpatialVLA] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
