#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# hipergator_spatialvla.sh
# SLURM job: serve SpatialVLA (4B, bf16) on one HiPerGator A100 on port 8003.
#
# Submit from the repo directory on HiPerGator:
#   sbatch ros2_ws/src/drone_node/spatialvla/hipergator_spatialvla.sh
#
# Then read the node name from the log (spatialvla_<jobid>.log) and tunnel it
# to your PC — the exact command is printed there.
#
# BEFORE FIRST USE edit the three "replace" lines below (see README.md).
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=spatialvla
#SBATCH --account=your_group          # <-- replace with your HiPerGator group
#SBATCH --qos=your_qos                # <-- replace with your QOS
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=spatialvla_%j.log
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.ufl.edu   # <-- replace

# ── Paths / environment ──────────────────────────────────────────────────────
PORT=8003
# Keep the ~8 GB model download out of your home quota:
export HF_HOME=/blue/your_group/your_username/hf_cache   # <-- replace
mkdir -p "$HF_HOME"

module load conda
conda activate spatialvla_env          # created once, see README.md

# sbatch copies the script, so resolve the repo from where you submitted
SERVER_DIR="${SLURM_SUBMIT_DIR}/ros2_ws/src/drone_node/spatialvla"
cd "$SERVER_DIR" || { echo "Cannot find $SERVER_DIR — submit from the repo root"; exit 1; }

NODE=$(hostname)
echo "========================================================================"
echo "SpatialVLA will listen on ${NODE}:${PORT}"
echo "On YOUR PC, open a tunnel (leave it running):"
echo "  ssh -N -L ${PORT}:${NODE}:${PORT} ${USER}@hpg.rc.ufl.edu"
echo "Then:  curl http://localhost:${PORT}/health"
echo "========================================================================"
nvidia-smi

# ── Launch (blocks until the job ends) ───────────────────────────────────────
python3 spatialvla_server.py --host 0.0.0.0 --port ${PORT} --device cuda --dtype bfloat16
