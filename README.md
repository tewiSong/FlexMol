这个工作是一个两阶段的分子预训练工作，第一阶段的预训练使用PCQM4Mv2数据集中成对的3d分子和2d分子特征进行多模态分子表征学习，第二阶段使用3d-only（Uni-Mol数据的子集）或2d-only (Uni-Mol数据的子集)单模态数据，利用第一阶段学习的decoder对缺失模态进行补全。
整个预训练流程如[cikm-paper-main.png](Figure2) 所示。



Dependencies
------------
 - rdkit==2022.9.3
 - cython==3.0.11
 - torch==1.13.1 
 - torch-geometric==2.6.1
 - pytorch-lightning==1.9.0 
 - omegaconf==2.2.1 
 - ogb==1.3.6 
 - scikit-learn==1.3.2
 - pandas==2.0.3
 - peft==0.13.2
 - lmdb
 - tensorboard

**✨ New**: This project now uses **pure PyTorch + PyTorch Lightning** implementation without external framework dependencies. The `unicore` dependency has been removed in favor of native PyTorch components.

 Dataset Download
---------------------
- [PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/)

```bash
wget http://ogb-data.stanford.edu/data/lsc/pcqm4m-v2-train.sdf.tar.gz

md5sum pcqm4m-v2-train.sdf.tar.gz # fd72bce606e7ddf36c2a832badeec6ab

tar -xf pcqm4m-v2-train.sdf.tar.gz # extracted pcqm4m-v2-train.sdf
```
Uni-Mol (whole)
```
wget https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/pretrain/ligands.tar.gz
```

Molecule Conformation Generation
```
wget https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/finetune/conformation_generation.tar.gz
```

Molecule Property Prediction
```
wget  https://bioos-hermite-beijing.tos-cn-beijing.volces.com/unimol_data/finetune/molecular_property_prediction.tar.gz
```
Data Pre-process
---------------------
```bash
python setup.py build_ext --inplace
python setup_cython.py build_ext --inplace
python process_pcqm.py
```


Molecular Pretraining
---------------------

### Single GPU Training
```bash
# Stage 1: Multi-modal pretraining
CUDA_VISIBLE_DEVICES=0 python mymol/run_pcqm/pl_train.py

# Stage 2a: 2D-only pretraining
CUDA_VISIBLE_DEVICES=0 python mymol/only2d/pl_train.py

# Stage 2b: 3D-only pretraining
CUDA_VISIBLE_DEVICES=0 python mymol/only3d/pl_train.py
```

### Multi-GPU Training (Distributed Data Parallel)
```bash
# 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 python mymol/run_pcqm/pl_train.py
CUDA_VISIBLE_DEVICES=0,1 python mymol/only2d/pl_train.py
CUDA_VISIBLE_DEVICES=0,1 python mymol/only3d/pl_train.py

# 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/run_pcqm/pl_train.py
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/only2d/pl_train.py
CUDA_VISIBLE_DEVICES=0,1,2,3 python mymol/only3d/pl_train.py

# All available GPUs
python mymol/run_pcqm/pl_train.py
python mymol/only2d/pl_train.py
python mymol/only3d/pl_train.py
```

**Note**: The training scripts automatically detect available GPUs and use PyTorch Lightning's `ddp_find_unused_parameters_true` strategy for distributed training with mixed precision (FP16).


Molecular Property Prediction
------------------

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

# All available GPUs
python mymol/finetune/pl_finetune.py
```

Molecular conformation generation
------------------


1. Generate initial RDKit conformations for inference: 

- Run this command, 

```bash
mode="gen_data"
nthreads=20  # Num of threads
reference_file="./conformation_generation/qm9/test_data_200.pkl"  # Your reference file dir
output_dir="./conformation_generation/qm9"  # Generated initial data dir

python ./unimol/utils/conf_gen_cal_metrics.py --mode $mode --nthreads $nthreads --reference-file $reference_file --output-dir $output_dir

```
2. Finetune Uni-Mol pretrained model on the training set of the conformation generation task: 

```bash
python mymol/generation/pl_gen.py

```

3. Calculate metrics on the results of inference: 

- Run this command
```bash

mode="cal_metrics"
threshold=0.5  # Threshold for cal metrics, 0.5 for qm9, 1.25 for drugs
nthreads=20  # Num of threads
predict_file="/home/stw/plMyMol/tb_logs/generation/qm9/version_37/save_confgen_test.out.pkl"  # Your inference file dir
reference_file="/home/stw/dataset/conformation_generation/qm9/test_data_200.pkl"  # Your reference file dir

python mymol/utils/conf_gen_cal_metrics.py --mode $mode --threshold $threshold --nthreads $nthreads --predict-file $predict_file --reference-file $reference_file
```


License
-------
This project is built upon [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) and [Transformer-M](https://github.com/lsj2408/Transformer-M)

