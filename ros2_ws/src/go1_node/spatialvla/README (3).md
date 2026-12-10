# SpatialVLA Ablation Baseline (drone) — MARSAI

SpatialVLA (`IPEC-COMMUNITY/spatialvla-4b-224-pt`, ~4B params, MIT licence) is the
second VLA ablation baseline. SmolVLA covers the **Go1 ground robots**;
SpatialVLA covers the **drone**, because it was built around 3D translation
(Ego3D position encoding + adaptive action grids) and the drone's navigation is
3D waypoint following.

| Model | Role | Port | Where it runs |
|---|---|---|---|
| Nemotron Nano 8B | LLM baseline | 8001 | local, Ollama (4060 Ti) |
| SmolVLA 450M | ground VLA baseline | 8002 | local |
| **SpatialVLA 4B** | **drone VLA baseline** | **8003** | **HiPerGator A100 (tunnelled)** |

All three share the same `POST /generate` contract, so the ablation runner can hit them identically.

> The Hugging Face checkpoint is ~4B parameters (PaliGemma-2 3B backbone + SigLIP
> + depth/position modules). The paper and some write-ups call it "3B". Pick one
> and state it consistently in the paper.

## Files

```
spatialvla/
├── spatialvla_adapter.py       # model wrapper + 7-DOF → directive mapping
├── spatialvla_server.py        # HTTP server, port 8003
├── run_drone_ablation.py       # SpatialVLA vs SmolVLA vs Nano on 6 drone scenarios
├── hipergator_spatialvla.sh    # SLURM job (1x A100)
├── test_spatialvla_mapping.py  # GPU-free tests (no model download)
└── README.md
```

## 0. Check the code without a GPU (any machine)

```bash
pip install numpy requests
cd ros2_ws/src/drone_node/spatialvla
python3 test_spatialvla_mapping.py      # → "10 tests passed"
```

## 1. One-time setup on HiPerGator

```bash
ssh <gatorlink>@hpg.rc.ufl.edu
module load conda
conda create -n spatialvla_env python=3.10 -y
conda activate spatialvla_env
pip install "transformers>=4.47.0" torch torchvision accelerate pillow numpy
git clone https://github.com/aemorris88/MARSAI_.git     # or: git pull in your existing clone
```

SpatialVLA needs `transformers >= 4.47.0` and Python >= 3.10. The first start downloads ~8 GB.

### Edit the job script placeholders

The SLURM script has four lines marked `<-- replace` (group, QOS, email, HF cache path).
Open it with nano:

```bash
cd MARSAI_
nano ros2_ws/src/drone_node/spatialvla/hipergator_spatialvla.sh
```

Change `your_group`, `your_qos`, `your@email.ufl.edu` and
`/blue/your_group/your_username/hf_cache` to your real values (use the same
group/QOS you use in `submit_finetune.sh`). Save with **Ctrl+O**, press **Enter**,
exit with **Ctrl+X**.

## 2. Start the server and open the tunnel

```bash
sbatch ros2_ws/src/drone_node/spatialvla/hipergator_spatialvla.sh
squeue -u $USER                          # wait for state R
cat spatialvla_<jobid>.log               # prints the node name and the tunnel command
```

The log ends up showing a line like `ssh -N -L 8003:<node>:8003 <you>@hpg.rc.ufl.edu`.
Run **that line on your own PC** in a separate terminal and leave it open, then:

```bash
curl http://localhost:8003/health
# → {"status": "ok", "model": "spatialvla-4b-224-pt", "device": "cuda"}
```

## 3. Run the drone ablation

Start whichever other servers you want to compare (Nano 8001, SmolVLA 8002), then:

```bash
python3 ros2_ws/src/drone_node/spatialvla/run_drone_ablation.py --trials 5 --out drone_ablation.json
# only SpatialVLA:
python3 ros2_ws/src/drone_node/spatialvla/run_drone_ablation.py --models spatialvla
```

Metrics per model: accuracy (action in the scenario's acceptable set), mean
latency, escalation rate, and **goal progress** (share of `move` actions whose
waypoint is actually closer to the target — the check that exercises 3D reasoning,
e.g. `climb_to_altitude`).

## How the 7-DOF output becomes a directive

SpatialVLA outputs `[dx, dy, dz, droll, dpitch, dyaw, gripper]` per step. We treat the
drone camera as forward-facing (x forward, y left, z up).

| Condition (checked in this order) | Directive |
|---|---|
| nearest peer < 3 m, or obstacle < 1 m | `stop` (safety override, VLA ignored) |
| `--detection-handoff` and survivor/thermal detected | `report` (rule, not VLA) |
| `|t|` < 0.005 m and `|dyaw|` < 0.05 rad | `stop` |
| yaw score > translation score | `rotate` by ±30° |
| otherwise | `move`: 3 m hop along the unit direction, rotated into the world frame, altitude clamped to 2–10 m |

Prompt: `What action should the robot take? <orchestrator text> <goal clause>`, where the
goal clause is the next waypoint in body-frame words ("The target is 6.0 m right, 5.0 m up.").
`--prompt-mode task` drops the goal clause (information parity with SmolVLA, which only gets text + image).

## Read this before putting numbers in the paper

- **The model call path has not been run against real weights.** It follows the model-card
  example, and the mapping/server/runner are tested with a fake adapter, but nobody has run
  the 4B model on a GPU yet. On the first run, check the startup log for the list of valid
  `unnorm_key` values and pass the right one with `--unnorm-key` if `bridge_orig/1.0.0` is not in it.
- **All thresholds in the mapping table are uncalibrated guesses.** Look at `vla_raw` in the
  first responses and tune the constants at the top of `spatialvla_adapter.py`.
- **Zero-shot, manipulation-pretrained, mostly blank frames.** SpatialVLA was trained on arm
  data. With no camera frame (the default) it receives a gray image, so this baseline mostly
  measures what the language prompt alone elicits. Pass `--image` (a path on the *server*
  host) to test real frames.
- **Confidence is a proxy, not a probability.** It is the gripper channel clipped to [0,1], kept
  only for parity with the SmolVLA adapter. Escalation rates computed from it say nothing
  about calibration — relevant given Reviewer 3's point that verbalized confidence is poorly
  calibrated as an escalation trigger.
- **VLAs have no `report` output.** `survivor_thermal` is unreachable for SmolVLA/SpatialVLA
  unless the server runs with `--detection-handoff`, which turns it into a rule. Report both
  numbers (with and without) or exclude that scenario for the VLAs.
- **Nano confound.** `nano_server.py` wraps every prompt in a Go1-specific system prompt; the
  drone scenarios say "UAV drone" in the task text to compensate.
- **Not wired into ROS2.** `drone_node.py` follows waypoints and has no LLM/VLA client, so this
  ablation is standalone (decision-point level), not closed-loop in Webots.
