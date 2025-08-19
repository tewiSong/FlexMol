# Molecular Multi-Modal Pretraining with UniMol

This work presents a two-stage molecular pretraining approach. The first stage performs multi-modal molecular representation learning using paired 3D molecular and 2D molecular features from the PCQM4Mv2 dataset. The second stage uses single-modality data (3D-only or 2D-only subsets from Uni-Mol data) and leverages the decoder learned in the first stage to complete missing modalities.

The complete pretraining pipeline is illustrated in Figure2.

## Table of Contents

- [Dependencies](#dependencies)
- [Dataset Download](#dataset-download)
- [Data Preprocessing](#data-preprocessing)
- [Molecular Pretraining](#molecular-pretraining)
- [Molecular Property Prediction](#molecular-property-prediction)
- [Molecular Conformation Generation](#molecular-conformation-generation)
- [License](#license)

## Dependencies

Create a conda environment and install the required packages:

```bash
conda create -n plmymol python=3.8
conda activate plmymol
```

Install the following dependencies:

```bash
# Core dependencies
pip install torch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 --index-url https://download.pytorch.org/whl/cu117
pip install torch-geometric==2.6.1
pip install pytorch-lightning==1.9.0
pip install rdkit==2022.9.3
pip install cython==3.0.11
pip install omegaconf==2.2.1
pip install ogb==1.3.6
pip install scikit-learn==1.3.2
pip install pandas==2.0.3
pip install peft==0.13.2
pip install lmdb
pip install tensorboard
```

## Dataset Download

### PCQM4Mv2 Dataset

Download the PCQM4Mv2 dataset from OGB:

```bash
wget http://ogb-data.stanford.edu/data/lsc/pcqm4m-v2-train.sdf.tar.gz

# Verify download integrity
md5sum pcqm4m-v2-train.sdf.tar.gz # Expected: fd72bce606e7ddf36c2a832badeec6ab

# Extract the dataset
tar -xf pcqm4m-v2-train.sdf.tar.gz # Extracts pcqm4m-v2-train.sdf
```

### Uni-Mol Dataset

Download the complete Uni-Mol pretraining dataset:

```bash
wget https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/pretrain/ligands.tar.gz
tar -xf ligands.tar.gz
```

### Downstream Task Datasets

#### Molecule Conformation Generation
```bash
wget https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/finetune/conformation_generation.tar.gz
tar -xf conformation_generation.tar.gz
```

#### Molecule Property Prediction
```bash
wget https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/finetune/molecular_property_prediction.tar.gz
tar -xf molecular_property_prediction.tar.gz
```

## Data Preprocessing

### Step 1: Build Extensions

Build the required Cython extensions for data processing:

```bash
# Build Cython extensions
python setup.py build_ext --inplace
python setup_cython.py build_ext --inplace
```

### Step 2: Configure Dataset Paths

Update the dataset paths in `conf/dataset_paths.yml` according to your local setup:

```yaml
# Example configuration
dictionary_path: "/path/to/your/unimol_pretrain/dict.txt"
pcqm_data_path: "/path/to/your/pcqm_nf.lmdb"
unimol_2d_path: "/path/to/your/unimol_2d"
unimol_3d_path: "/path/to/your/unimol_3d_1m"
```

### Step 3: Preprocess Data

```bash
# Preprocess PCQM4Mv2 dataset
python process_pcqm.py
```

### Step 4: Test Setup

Validate your installation and configuration:

```bash
# Test all training stages
./scripts/test_training.sh all

# Test specific stage
./scripts/test_training.sh stage1
```

## Molecular Pretraining

The pretraining consists of two stages:

### Stage 1: Multi-modal Pretraining (2D+3D)

Train the model using both 2D and 3D molecular features:

#### Single GPU Training
```bash
CUDA_VISIBLE_DEVICES=0 python mymol/run_pcqm/pl_train.py
```

#### Multi-GPU Training (Distributed Data Parallel)
```bash
# 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 python mymol/run_pcqm/pl_train.py

# 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/run_pcqm/pl_train.py

# Using the provided script (recommended)
./scripts/train_multi_gpu.sh stage1 4 0,1,2,3

# All available GPUs (auto-detect)
python mymol/run_pcqm/pl_train.py
```

### Stage 2a: 2D-only Pretraining

Continue pretraining with 2D molecular features only:

#### Single GPU Training
```bash
CUDA_VISIBLE_DEVICES=0 python mymol/only2d/pl_train.py
```

#### Multi-GPU Training
```bash
# 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 python mymol/only2d/pl_train.py

# 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/only2d/pl_train.py

# Using the provided script (recommended)
./scripts/train_multi_gpu.sh stage2a 4 0,1,2,3

# All available GPUs (auto-detect)
python mymol/only2d/pl_train.py
```

### Stage 2b: 3D-only Pretraining

Continue pretraining with 3D molecular features only:

#### Single GPU Training
```bash
CUDA_VISIBLE_DEVICES=0 python mymol/only3d/pl_train.py
```

#### Multi-GPU Training
```bash
# 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 python mymol/only3d/pl_train.py

# 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/only3d/pl_train.py

# Using the provided script (recommended)
./scripts/train_multi_gpu.sh stage2b 4 0,1,2,3

# All available GPUs (auto-detect)
python mymol/only3d/pl_train.py
```

### Training Configuration

The training automatically configures the following:
- **Strategy**: `ddp_find_unused_parameters_true` for distributed training
- **Precision**: Mixed precision (FP16) for GPU training, FP32 for CPU
- **Device Detection**: Automatic GPU detection
- **Gradient Clipping**: L2 norm clipping with max value 1.0

## Molecular Property Prediction

Fine-tune the pretrained model for downstream molecular property prediction tasks:

### Single GPU Finetuning
```bash
CUDA_VISIBLE_DEVICES=0 python mymol/finetune/pl_finetune.py
```

### Multi-GPU Finetuning
```bash
# 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 python mymol/finetune/pl_finetune.py

# 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/finetune/pl_finetune.py

# Using the provided script (recommended)
./scripts/train_multi_gpu.sh finetune 4 0,1,2,3

# All available GPUs (auto-detect)
python mymol/finetune/pl_finetune.py
```

## Molecular Conformation Generation

Perform molecular conformation generation using the pretrained model:

### Step 1: Generate Initial RDKit Conformations

Generate initial conformations for inference:

```bash
mode="gen_data"
nthreads=20  # Number of threads
reference_file="./conformation_generation/qm9/test_data_200.pkl"  # Reference file path
output_dir="./conformation_generation/qm9"  # Output directory

python ./mymol/utils/conf_gen_cal_metrics.py \
    --mode $mode \
    --nthreads $nthreads \
    --reference-file $reference_file \
    --output-dir $output_dir
```

### Step 2: Fine-tune for Conformation Generation

Fine-tune the pretrained model on the conformation generation task:

```bash
python mymol/generation/pl_gen.py
```

### Step 3: Calculate Evaluation Metrics

Evaluate the generated conformations:

```bash
mode="cal_metrics"
threshold=0.5  # Threshold for metrics calculation (0.5 for QM9, 1.25 for drugs)
nthreads=20  # Number of threads
predict_file="/path/to/your/inference/results.pkl"  # Generated conformations file
reference_file="/path/to/your/reference/data.pkl"  # Reference conformations file

python mymol/utils/conf_gen_cal_metrics.py \
    --mode $mode \
    --threshold $threshold \
    --nthreads $nthreads \
    --predict-file $predict_file \
    --reference-file $reference_file
```

## Usage Examples

### Example 1: Complete Pretraining Pipeline

```bash
# Step 1: Multi-modal pretraining
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/run_pcqm/pl_train.py

# Step 2: 2D-only continuation
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/only2d/pl_train.py

# Step 3: 3D-only continuation  
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/only3d/pl_train.py

# Or use the provided script for all stages
./scripts/train_multi_gpu.sh stage1 4 0,1,2,3
./scripts/train_multi_gpu.sh stage2a 4 0,1,2,3
./scripts/train_multi_gpu.sh stage2b 4 0,1,2,3
```

### Example 2: Property Prediction Workflow

```bash
# Fine-tune on molecular property prediction
CUDA_VISIBLE_DEVICES=0,1 python mymol/finetune/pl_finetune.py

# Or use the script
./scripts/train_multi_gpu.sh finetune 2 0,1
```

### Example 3: Conformation Generation Workflow

```bash
# Generate conformations
python mymol/generation/pl_gen.py

# Evaluate results
python mymol/utils/conf_gen_cal_metrics.py \
    --mode cal_metrics \
    --threshold 0.5 \
    --nthreads 20 \
    --predict-file results.pkl \
    --reference-file reference.pkl
```

## Configuration

The training behavior can be customized through configuration files located in the `conf/` directory. Key parameters include:

- **Batch size**: Adjust `batch_size` for your GPU memory
- **Learning rate**: Modify `learning_rate` and `lr_scheduler` settings
- **Model architecture**: Configure `encoder_layers`, `embed_dim`, etc.
- **Training epochs**: Set `max_epochs` for training duration

## Performance Notes

- **Memory Requirements**: 
  - Single GPU: ~16GB VRAM recommended
  - Multi-GPU: 8GB+ VRAM per GPU
- **Training Time**: 
  - Stage 1: ~2-3 days on 4x RTX 3090
  - Stage 2: ~1-2 days per modality on 4x RTX 3090
- **Recommended Setup**: 
  - Use mixed precision (FP16) to reduce memory usage
  - Enable gradient checkpointing for larger models

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or enable gradient checkpointing
2. **DDP Issues**: Ensure all GPUs are visible and properly configured
3. **Data Loading**: Verify dataset paths and preprocessing completion

### Multi-GPU Training Details

The project uses PyTorch Lightning with Distributed Data Parallel (DDP) for multi-GPU training. The implementation includes:

- **Automatic GPU Detection**: Uses `devices="auto"` to detect available GPUs
- **DDP Strategy**: Uses `ddp_find_unused_parameters_true` for handling unused parameters
- **Mixed Precision**: Automatically enables FP16 for GPU training
- **Gradient Clipping**: L2 norm clipping with max value 1.0

#### Alternative Multi-GPU Launch Method

For more control over distributed training, you can use PyTorch's distributed launcher:

```bash
# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export MASTER_ADDR="localhost"
export MASTER_PORT="29500"

# Launch with torch.distributed
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    --master_port=29500 \
    mymol/run_pcqm/pl_train.py
```

#### Troubleshooting Multi-GPU Issues

1. **NCCL Backend Issues**: Set environment variables:
   ```bash
   export NCCL_DEBUG=INFO
   export NCCL_SOCKET_IFNAME=eth0  # Replace with your network interface
   ```

2. **Port Conflicts**: Change the master port:
   ```bash
   export MASTER_PORT="29501"  # Use a different port
   ```

3. **Memory Issues**: Reduce batch size or enable gradient checkpointing in config files

4. **Network Issues**: Ensure all GPUs are on the same node and accessible

## Citation

If you use this work, please cite:

```bibtex
@article{your_paper,
    title={Molecular Multi-Modal Pretraining with UniMol},
    author={Your Name},
    journal={Your Journal},
    year={2024}
}
```

## License

This project is built upon [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) and [Transformer-M](https://github.com/lsj2408/Transformer-M). Please refer to their respective licenses for usage terms.

## Acknowledgments

We thank the authors of Uni-Mol and Transformer-M for their foundational work and open-source contributions to the molecular modeling community.