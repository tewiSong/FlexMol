
Dependencies
------------
 - [Uni-Core](https://github.com/deepmodeling/Uni-Core), check its [Installation Documentation](https://github.com/deepmodeling/Uni-Core#installation).
 - rdkit==2022.9.3, install via `pip install rdkit-pypi==2022.9.3`
 - unicore==0.0.1 
 - cython==3.0.11
 - torch==1.13.1 
 - torch-geometric==2.6.1
 - pytorch-lightning==1.9.0 
 - omegaconf==2.2.1 
 - ogb==1.3.6 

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

```bash
export PYTHONPATH=$PWD
python mymol/run_pcqm/pl_train.py
```


Molecular Property Prediction
------------------

```bash
export PYTHONPATH=$PWD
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

