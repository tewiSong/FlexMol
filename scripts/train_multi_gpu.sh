#!/bin/bash

#SBATCH --job-name=flexmol_stage1
#SBATCH --output=flexmol_stage1.%j.out
#SBATCH --error=flexmol_stage1.%j.err
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=250G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --constraint=v100|a100


# Multi-GPU Training Scripts for Molecular Pretraining (torchrun)
# Usage: ./scripts/train_multi_gpu.sh [stage] [num_gpus] [gpu_ids]
# Example: sbatch ./scripts/train_multi_gpu.sh stage1 4 0,1,2,3

set -e

STAGE=${1:-"stage1"}      # stage1, stage2a, stage2b
NUM_GPUS=${2:-1}          # Number of GPUs to use
GPU_IDS=${3:-"0"}         # GPU IDs (comma-separated)

echo "Starting training with $NUM_GPUS GPUs (IDs: $GPU_IDS)"

# Set GPU visibility
export CUDA_VISIBLE_DEVICES=$GPU_IDS

# Ensure Python loads fresh sources (no stale bytecode)
export PYTHONDONTWRITEBYTECODE=1
# Clean potential stale __pycache__
find mymol -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

# Initialize conda for non-interactive shell
# Try common conda installation paths
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/ibex/user/songt/miniconda3/etc/profile.d/conda.sh" ]; then
    source "/ibex/user/songt/miniconda3/etc/profile.d/conda.sh"
elif [ -f "/ibex/user/songt/anaconda3/etc/profile.d/conda.sh" ]; then
    source "/ibex/user/songt/anaconda3/etc/profile.d/conda.sh"
elif command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)"
else
    echo "Error: Could not find conda initialization script"
    exit 1
fi

conda activate /ibex/user/songt/conda_envs/flexmol

case $STAGE in
    "stage1")
        echo "Running Stage 1: Multi-modal pretraining (2D+3D) via torchrun"
        torchrun \
            --standalone \
            --nnodes=1 \
            --nproc_per_node=$NUM_GPUS \
            --master_port=29500 \
            mymol/pretrain_2d3d/pl_train.py
        ;;
    "stage2a")
        echo "Running Stage 2a: 2D-only pretraining via torchrun"
        torchrun \
            --standalone \
            --nnodes=1 \
            --nproc_per_node=$NUM_GPUS \
            --master_port=29501 \
            mymol/only2d/pl_train.py
        ;;
    "stage2b")
        echo "Running Stage 2b: 3D-only pretraining via torchrun"
        torchrun \
            --standalone \
            --nnodes=1 \
            --nproc_per_node=$NUM_GPUS \
            --master_port=29502 \
            mymol/only3d/pl_train.py
        ;;
    "finetune")
        echo "Running Finetuning via torchrun"
        torchrun \
            --standalone \
            --nnodes=1 \
            --nproc_per_node=$NUM_GPUS \
            --master_port=29503 \
            mymol/finetune/pl_finetune.py
        ;;
    *)
        echo "Unknown stage: $STAGE"
        echo "Available stages: stage1, stage2a, stage2b, finetune"
        exit 1
        ;;
esac

echo "Training completed successfully!"
