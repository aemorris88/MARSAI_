# SmolVLA Ablation Baseline — MARSAI

SmolVLA (450M params, ~2 GB weights) is the first VLA ablation baseline for the
MARSAI paper. It replaces Nemotron Nano 8B as the edge action model on the Go1
ground robots, allowing a direct comparison of:

- **LLM-only**: Nemotron Nano 8B via Ollama (8001)
- **VLA baseline**: SmolVLA 450M via lerobot (8002)

## Hardware requirements

| Component | Spec |
|---|---|
| GPU | RTX 4060 Ti 16 GB (or any CUDA GPU with ≥ 4 GB VRAM) |
| VRAM at fp16 | ~2 GB (fits alongside Ollama's Nano at ~6 GB) |
| CPU fallback | Supported but ~10–20× slower |

## Install (once)

LeRobot (0.7.x) needs **Python >= 3.12** and transformers 5.x, so SmolVLA gets its
own environment (it cannot share `spatialvla_env`, which is Python 3.10 / transformers 4.47).

```bash
module load conda                      # HiPerGator only
conda create -n smolvla_env python=3.12 -y
conda activate smolvla_env
pip install "lerobot[smolvla]"
python -c "import lerobot.policies.smolvla.modeling_smolvla; print('ok')"
```

The checkpoint `lerobot/smolvla_base` (~2 GB) downloads automatically on first start.

## Running on HiPerGator (drone ablation, same GPU as SpatialVLA)

```bash
sbatch ros2_ws/src/go1_node/smolvla/hipergator_smolvla.sh
squeue -u $USER                                   # wait for R
head -n 8 smolvla_<jobid>.log                     # node name
tail -f smolvla_<jobid>.log                       # wait for "Server listening on port 8002"
python3 ros2_ws/src/go1_node/spatialvla/run_drone_ablation.py --models smolvla --smolvla-url http://<node>:8002 --trials 5 --out drone_ablation_smolvla.json
```

cqu.fgcu has one GPU, so only one VLA job runs at a time.

## File overview

```
smolvla/
├── smolvla_adapter.py    # SmolVLA inference wrapper — action generation logic
├── smolvla_server.py     # HTTP server on port 8002 (same interface as nano_server)
├── run_vla_ablation.py   # Ablation trial runner: SmolVLA vs Nano side-by-side
└── README.md             # This file
```

## Running the SmolVLA server

```bash
# From the repo root:
python3 ros2_ws/src/go1_node/smolvla/smolvla_server.py --port 8002 --device auto
```

Health check:
```bash
curl http://localhost:8002/health
# → {"status": "ok", "model": "smolvla-base", "device": "cuda"}
```

## Switching go1_node to SmolVLA

The `go1_node` connects to whatever server `nano_url` points at.
Point it at port 8002 to use SmolVLA instead of Nano:

```bash
ros2 run go1_node go1_node --ros-args \
  -p agent_id:=go1_a \
  -p nano_url:=http://localhost:8002
```

No other code changes needed — the `/generate` interface is identical.

## Running the ablation comparison

Both servers must be up:

```bash
# Terminal 1 — Nano (baseline)
python3 llm_bridge/local_nano/nano_server.py --port 8001

# Terminal 2 — SmolVLA
python3 ros2_ws/src/go1_node/smolvla/smolvla_server.py --port 8002

# Terminal 3 — ablation runner
python3 ros2_ws/src/go1_node/smolvla/run_vla_ablation.py --trials 3
```

Results are printed as a comparison table and saved to `vla_ablation_results.json`.

## Action mapping

`smolvla_base` outputs a joint-space action for robot arms (its dimension is logged at
startup). We map the **normalised** action (roughly [-1, 1]) to MARSAI's nav directives.
The indices are fixed, arbitrary choices, not physical axes:

| SmolVLA output | Mapping |
|---|---|
| `action[0]` > 0.1 | → `"move"` |
| `action[5]` (or `action[dim-2]` if dim ≤ 6), \|·\| > 0.15 and > \|action[0]\| | → `"rotate"` |
| `action[-1]` (gripper) | → confidence proxy (shifted to [0,1]) |
| obstacle_dist_m < 0.3 | → `"stop"` (safety override regardless of VLA) |

This mapping is intentionally simple — the ablation question is whether VLA
visual grounding changes *what* action is chosen, not whether the mapping is optimal.

## Paper context

- SmolVLA serves as the **small VLA ablation** in Table 6 (projected configs)
- Compared against: full MARSAI (Nano 8B + RAG), no-RAG variant, cloud-only Super 49B
- Key expected finding: SmolVLA adds visual grounding but lacks the SAR-domain
  language understanding that Nano acquires through the RAG memory — expect
  higher escalation rate on novel terrain states
