#!/bin/bash

# Multi-GPU Training Scripts for Molecular Pretraining
# Usage: ./scripts/train_multi_gpu.sh [stage] [num_gpus] [gpu_ids]
# Example: ./scripts/train_multi_gpu.sh stage1 4 0,1,2,3

set -e

STAGE=${1:-"stage1"}      # stage1, stage2a, stage2b
NUM_GPUS=${2:-1}          # Number of GPUs to use
GPU_IDS=${3:-"0"}         # GPU IDs (comma-separated)

echo "Starting training with $NUM_GPUS GPUs (IDs: $GPU_IDS)"

# Set GPU visibility
export CUDA_VISIBLE_DEVICES=$GPU_IDS

# Activate conda environment (multiple ways to handle different conda setups)
if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate plmymol
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate plmymol
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate plmymol
else
    echo "Warning: Could not find conda. Assuming environment is already activated."
fi

case $STAGE in
    "stage1")
        echo "Running Stage 1: Multi-modal pretraining (2D+3D)"
        if [ "$NUM_GPUS" -gt 1 ]; then
            python -m torch.distributed.launch \
                --nproc_per_node=$NUM_GPUS \
                --master_port=29500 \
                mymol/pretrain_2d3d/pl_train.py
        else
            python mymol/pretrain_2d3d/pl_train.py
        fi
        ;;
    "stage2a")
        echo "Running Stage 2a: 2D-only pretraining"
        if [ "$NUM_GPUS" -gt 1 ]; then
            python -m torch.distributed.launch \
                --nproc_per_node=$NUM_GPUS \
                --master_port=29501 \
                mymol/only2d/pl_train.py
        else
            python mymol/only2d/pl_train.py
        fi
        ;;
    "stage2b")
        echo "Running Stage 2b: 3D-only pretraining"
        if [ "$NUM_GPUS" -gt 1 ]; then
            python -m torch.distributed.launch \
                --nproc_per_node=$NUM_GPUS \
                --master_port=29502 \
                mymol/only3d/pl_train.py
        else
            python mymol/only3d/pl_train.py
        fi
        ;;
    "finetune")
        echo "Running Finetuning"
        if [ "$NUM_GPUS" -gt 1 ]; then
            python -m torch.distributed.launch \
                --nproc_per_node=$NUM_GPUS \
                --master_port=29503 \
                mymol/finetune/pl_finetune.py
        else
            python mymol/finetune/pl_finetune.py
        fi
        ;;
    *)
        echo "Unknown stage: $STAGE"
        echo "Available stages: stage1, stage2a, stage2b, finetune"
        exit 1
        ;;
esac

echo "Training completed successfully!"
