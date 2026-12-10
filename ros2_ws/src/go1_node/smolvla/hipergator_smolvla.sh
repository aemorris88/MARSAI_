#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# hipergator_smolvla.sh
# SLURM job: serve SmolVLA (lerobot/smolvla_base, 450M, ~2 GB VRAM) on one
# HiPerGator GPU, port 8002. Same hardware as the SpatialVLA job, so the two
# VLAs' latencies are comparable.
#
# Submit from the repo root on HiPerGator:
#   sbatch ros2_ws/src/go1_node/smolvla/hipergator_smolvla.sh
#
# cqu.fgcu has 1 GPU / 2 CPU / 15 GB in total: if the SpatialVLA job is still
# running, this one waits (PD) until it ends or you scancel it.
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=smolvla
#SBATCH --account=cqu.fgcu
#SBATCH --qos=cqu.fgcu
#SBATCH --gpus=1                      # lands on an L4 (24 GB) in hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=15G
#SBATCH --time=04:00:00
#SBATCH --output=smolvla_%j.log
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=aemorris6370@eagle.fgcu.edu

PORT=8002

BLUE_DIR=/blue/cqu.fgcu/${USER}
if [ -d "$BLUE_DIR" ]; then
    export HF_HOME=${BLUE_DIR}/hf_cache
else
    export HF_HOME=${HOME}/.cache/huggingface
    echo "NOTE: ${BLUE_DIR} not found, caching the model in ${HF_HOME} (home quota)."
fi
mkdir -p "$HF_HOME"

module load conda
conda activate smolvla_env             # Python 3.12 + lerobot[smolvla], see README

SERVER_DIR="${SLURM_SUBMIT_DIR}/ros2_ws/src/go1_node/smolvla"
cd "$SERVER_DIR" || { echo "Cannot find $SERVER_DIR. Submit from the MARSAI_ repo root."; exit 1; }

NODE=$(hostname)
echo "========================================================================"
echo "SmolVLA will listen on ${NODE}:${PORT}   (HF cache: ${HF_HOME})"
echo "From the login node, run the ablation with:"
echo "  --smolvla-url http://${NODE}:${PORT}"
echo "========================================================================"
nvidia-smi

python3 smolvla_server.py --port ${PORT} --device cuda
