import torch
import pytorch_lightning as pl
from torch.optim import Adam
import logging
import os
import sys
import os.path as osp
import random

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from flexmol.models import FlexMolModel
from flexmol.finetune import FinetuneLightningModule
from flexmol.finetune.load_data_finetune import load_dataset
from flexmol.data.flexmol_datasets import Dictionary
import logging

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from flexmol.losses import FinetuneSmoothMAELoss, FinetuneMSELoss, FinetuneCrossEntropyLoss, MultiTaskBCELoss
from peft import LoraConfig, get_peft_model

import yaml
import os.path as osp

class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __repr__(self):
        return str(self.__dict__)


class Cfg:
    def __init__(self, file_name):
        file_path = osp.join('conf', file_name)
        with open(file_path, "r") as f:
            conf = yaml.safe_load(f)
            self.pretrain_args = DictToObject(conf.get('pretrain_args', {}))
            self.finetune_args = DictToObject(conf.get('finetune_args', {}))

task_metainfo = {
    'esol': {'mean': -3.0501019503546094, 'std': 2.096441210089345, 'target_name': 'logSolubility'},
    'freesolv': {'mean': -3.8030062305295944, 'std': 3.8478201171088138, 'target_name': 'freesolv'},
    'lipo': {'mean': 2.186336, 'std': 1.203004, 'target_name': 'lipo'},
    'qm7dft': {'mean': -1544.8360893118609, 'std': 222.8902092792289, 'target_name': 'u0_atom'},
    'qm8dft': {
        'mean': [0.22008500524052105, 0.24892658759891675, 0.02289283121913152, 0.043164444107224746, 0.21669716560818883, 0.24225989336408812, 0.020287111373358993, 0.03312609817084387, 0.21681478862847584, 0.24463634931699113, 0.02345177178004201, 0.03730141834205415],
        'std': [0.043832862248693226, 0.03452326954549232, 0.053401140662012285, 0.0730556474716259, 0.04788020599385645, 0.040309670766319, 0.05117163534626215, 0.06030064428723054, 0.04458294838213221, 0.03597696243350195, 0.05786865052149905, 0.06692733477994665],
        'target_name': ['E1-CC2', 'E2-CC2', 'f1-CC2', 'f2-CC2', 'E1-PBE0', 'E2-PBE0', 'f1-PBE0', 'f2-PBE0', 'E1-CAM', 'E2-CAM', 'f1-CAM', 'f2-CAM']
    },
    'qm9dft': {
        'mean': [-0.23997669940621352, 0.011123767412331285, 0.2511003712141015],
        'std': [0.02213143402267657, 0.046936069870866196, 0.04751888787058615],
        'target_name': ['homo', 'lumo', 'gap'],
    },
}
def main():
    seed = random.randint(0, 1000000)
    pl.seed_everything(seed)

    cfg = Cfg("run.yml")
    cfg.finetune_args.seed = seed  

    logger = TensorBoardLogger('tb_logs/finetune', name=cfg.finetune_args.task_name)
    cfg.finetune_args.log_path = f'logs/finetune/{cfg.finetune_args.task_name}/version_{logger.version}'
    os.makedirs(cfg.finetune_args.log_path, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s:%(name)s:%(message)s',
        handlers=[
            logging.FileHandler(cfg.finetune_args.log_path+'/finetune.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    dictionary = Dictionary.load(cfg.finetune_args.dictionary_path)
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)

    # Standard hydrogen removal logic
    only_polar = getattr(cfg.finetune_args, 'only_polar', 0)
    if only_polar > 0:
        cfg.finetune_args.remove_polar_hydrogen = True
    elif only_polar < 0:
        cfg.finetune_args.remove_polar_hydrogen = False
    else:
        cfg.finetune_args.remove_hydrogen = True
        cfg.finetune_args.remove_polar_hydrogen = True

    # Define task types strictly aligned with origin_pl_finetune.py
    classification_tasks = ['bbbp', 'bace', 'clintox', 'tox21', 'toxcast', 'sider', 'hiv', 'pcba', 'muv']
    regression_tasks = ['qm7dft', 'qm8dft', 'qm9dft', 'esol', 'freesolv', 'lipo']
    
    is_classification = cfg.finetune_args.task_name in classification_tasks

    # 1. Initialize Standard Backbone
    my_model = FlexMolModel(cfg.finetune_args, dictionary)
    
    # ROOT CAUSE FIX: Register classification head for finetune task
    num_classes = getattr(cfg.finetune_args, 'num_classes', 1)
    my_model.register_classification_head(
        cfg.finetune_args.task_name, 
        num_classes=num_classes
    )

    # 2. Load Pretrained Weights and Log Matching
    logging.info('Loading model parameters %s...' % cfg.finetune_args.model_path)
    try:
        pretrained_state_dict = torch.load(cfg.finetune_args.model_path)['state_dict']
        model_state_dict = my_model.state_dict()
        modified_pretrained_params = {}
        for key, value in pretrained_state_dict.items():
            new_key = key.replace('model.', '')
            new_key = new_key.replace('mlp_2d.', 'mlp_2d.model.')
            new_key = new_key.replace('mlp_3d.', 'mlp_3d.model.')   
            modified_pretrained_params[new_key] = value
        
        logging.info(f'pretrained_state_dict: {modified_pretrained_params.keys()}')
        logging.info(f'finetune_model_state_dict: {model_state_dict.keys()}')
        
        unmatched_params = set(modified_pretrained_params.keys()) - set(model_state_dict.keys())
        if unmatched_params:
            logging.info(f'finetune param not in pretrained_state_dict: {unmatched_params}')

        matched_params = {k: v for k, v in modified_pretrained_params.items() if k in model_state_dict}
        for k, v in matched_params.items():
            logging.info(f'matched params: {k}, shape: {v.shape}')
        
        missing_params = set(model_state_dict.keys()) - set(modified_pretrained_params.keys())
        if missing_params:
            logging.info(f'pretrained_state_dict param not in finetune_dict: {missing_params}')

        # Filter out mismatched sizes to prevent the whole loading from failing
        matched_params_filtered = {}
        for k, v in modified_pretrained_params.items():
            if k in model_state_dict:
                if v.shape == model_state_dict[k].shape:
                    matched_params_filtered[k] = v
                else:
                    logging.warning(f'Size mismatch for {k}: {v.shape} vs {model_state_dict[k].shape}. Skipping.')

        my_model.load_state_dict(matched_params_filtered, strict=False)
        logging.info('Successfully loaded matched pretrained weights.')
    except Exception as e:
        logging.error(f'Error when loading pretrain model: {e}')

    if not cfg.finetune_args.use_lora:
        for name, param in my_model.named_parameters():
            if "decoder_2dto3d" in name:
                param.requires_grad = False

    # 3. Apply LoRA for Fine-tuning with correct task type
    if cfg.finetune_args.use_lora:
        logging.info(f"Using LoRA for {('classification' if is_classification else 'regression')} fine-tuning...")
        lora_rank = getattr(cfg.finetune_args, 'lora_rank', 64)
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
            lora_dropout=0.1,
            use_dora=True, 
            bias="none",
            task_type=None, # Use None for custom models with manual heads
        )
        lora_model = get_peft_model(my_model, lora_config)
        lora_model.print_trainable_parameters()
    else:
        lora_model = my_model

    # Set up Loss strictly aligned
    if cfg.finetune_args.task_name in ['bbbp', 'bace', 'hiv']:
        finetune_loss = FinetuneCrossEntropyLoss()
    elif cfg.finetune_args.task_name in ['clintox', 'tox21', 'toxcast', 'sider', 'pcba', 'muv']:
        finetune_loss = MultiTaskBCELoss(cfg.finetune_args)
    else:
        # Regression Logic
        mean_task = task_metainfo[cfg.finetune_args.task_name]['mean']
        std_task = task_metainfo[cfg.finetune_args.task_name]['std']
        if cfg.finetune_args.task_name in ['qm7dft', 'qm8dft', 'qm9dft']:
            finetune_loss = FinetuneSmoothMAELoss(mean=mean_task, std=std_task, args=cfg.finetune_args)
        else:
            finetune_loss = FinetuneMSELoss(mean=mean_task, std=std_task, args=cfg.finetune_args)

    # 4. Load Dataset (automatically handles 2D/3D based on input LMDB)
    lmdb_data_train = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='train', args=cfg.finetune_args)
    lmdb_data_valid = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='valid', args=cfg.finetune_args)
    lmdb_data_test = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='test', args=cfg.finetune_args)

    lightning_module = FinetuneLightningModule(
        lora_model, finetune_loss, lmdb_data_train, lmdb_data_valid, lmdb_data_test, 
        dictionary=dictionary, task_name=cfg.finetune_args.task_name, args=cfg.finetune_args
    )

    # 5. Fixed Checkpoint Callback mode logic
    if is_classification:
        # For classification, higher is usually better for 'res' (e.g. AUC)
        monitor_mode = 'min' if cfg.finetune_args.save_metric == 'loss' else 'max'
    else:
        # For regression, lower is always better (MAE/RMSE)
        monitor_mode = 'min'
    
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss' if cfg.finetune_args.save_metric == 'loss' else 'val_res',
        mode=monitor_mode,
        save_top_k=1, verbose=True, filename='best-checkpoint'
    )

    trainer = pl.Trainer(
        max_epochs=cfg.finetune_args.epoch,
        accelerator='gpu',
        devices="auto", # Use "auto" to correctly detect GPUs in distributed environments
        strategy="ddp_find_unused_parameters_true",
        callbacks=[checkpoint_callback, LearningRateMonitor(logging_interval='step')],
        logger=logger,
        precision="16-mixed",
        val_check_interval=cfg.finetune_args.val_check_interval,
        num_sanity_val_steps=0,
        gradient_clip_val=1.0, # Aligned with origin
    )
    
    trainer.fit(lightning_module)
    trainer.test(ckpt_path='best')

if __name__ == '__main__':
    main()
