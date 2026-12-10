#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# hipergator_spatialvla.sh
# SLURM job: serve SpatialVLA (4B, bf16, ~9 GB VRAM) on one HiPerGator GPU,
# port 8003.
#
# Submit from the repo root on HiPerGator:
#   sbatch ros2_ws/src/go1_node/spatialvla/hipergator_spatialvla.sh
#
# Then read the node name from the log (spatialvla_<jobid>.log) and tunnel it
# to your PC. The exact command is printed there.
#
# Sized for the cqu.fgcu investment: 2 CPU, 15 GB RAM, 1 GPU in total for the
# whole group. If another cqu.fgcu job is holding the GPU, this one waits
# (PENDING, reason QOSGrpGRES) until that job ends. There is no burst QOS for GPUs.
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=spatialvla
#SBATCH --account=cqu.fgcu
#SBATCH --qos=cqu.fgcu
#SBATCH --gpus=1                      # lands on an L4 (24 GB) in hpg-turin
##SBATCH --partition=hpg-rtx6000      # alternatives if L4s are full; remove one '#'
##SBATCH --partition=hpg-b200         #   (B200 is usually ~98% busy)
#SBATCH --cpus-per-task=2
#SBATCH --mem=15G
#SBATCH --time=04:00:00
#SBATCH --output=spatialvla_%j.log
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=aemorris6370@eagle.fgcu.edu

PORT=8003

# ── Model cache: keep the ~8 GB download in /blue if the folder exists ──────
BLUE_DIR=/blue/cqu.fgcu/${USER}
if [ -d "$BLUE_DIR" ]; then
    export HF_HOME=${BLUE_DIR}/hf_cache
else
    export HF_HOME=${HOME}/.cache/huggingface
    echo "NOTE: ${BLUE_DIR} not found, caching the model in ${HF_HOME} (home quota)."
fi
mkdir -p "$HF_HOME"

module load conda
conda activate spatialvla_env          # created once, see README.md

# sbatch copies the script, so resolve the repo from where you submitted
SERVER_DIR="${SLURM_SUBMIT_DIR}/ros2_ws/src/go1_node/spatialvla"
cd "$SERVER_DIR" || { echo "Cannot find $SERVER_DIR. Submit from the MARSAI_ repo root."; exit 1; }

NODE=$(hostname)
echo "========================================================================"
echo "SpatialVLA will listen on ${NODE}:${PORT}   (HF cache: ${HF_HOME})"
echo "On YOUR PC, open a tunnel (leave it running):"
echo "  ssh -N -L ${PORT}:${NODE}:${PORT} ${USER}@hpg.rc.ufl.edu"
echo "Then:  curl http://localhost:${PORT}/health"
echo "========================================================================"
nvidia-smi

# ── Launch (blocks until the job ends) ───────────────────────────────────────
python3 spatialvla_server.py --host 0.0.0.0 --port ${PORT} --device cuda --dtype bfloat16
