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

from mymol.models import UniMolModel
# from mymol.models import UniMolModelDecoderTF
# from mymol.models import UniMolModelDecoderAR

from mymol.finetune import FinetuneLightningModule
from mymol.finetune.load_data_finetune import load_dataset
# Use native PyTorch Dictionary
from mymol.data.pytorch_datasets import Dictionary
import logging

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from mymol.losses import FinetuneSmoothMAELoss, FinetuneMSELoss, FinetuneCrossEntropyLoss, MultiTaskBCELoss
from peft import LoraConfig, get_peft_model

# import multiprocessing as mp
# mp.set_start_method("fork")

import yaml
import os.path as osp

class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

    def __repr__(self):
        return str(self.__dict__)


class Cfg:
    def __init__(self, file_name):
        file_path = osp.join('conf', file_name)
        with open(file_path, "r") as f:
            conf = yaml.safe_load(f)
            # self.model_args = DictToObject(conf.get('model_args', {}))
            # self.run_args = DictToObject(conf.get('run_args', {}))
            # self.dataset_args = DictToObject(conf.get('dataset_args', {}))
            self.pretrain_args = DictToObject(conf.get('pretrain_args', {}))
            self.finetune_args = DictToObject(conf.get('finetune_args', {}))

task_metainfo = {
    "esol": {
        "mean": -3.0501019503546094,
        "std": 2.096441210089345,
        "target_name": "logSolubility",
    },
    "freesolv": {
        "mean": -3.8030062305295944,
        "std": 3.8478201171088138,
        "target_name": "freesolv",
    },
    "lipo": {"mean": 2.186336, "std": 1.203004, "target_name": "lipo"},
    "qm7dft": {
        "mean": -1544.8360893118609,
        "std": 222.8902092792289,
        "target_name": "u0_atom",
    },
    "qm8dft": {
        "mean": [
            0.22008500524052105,
            0.24892658759891675,
            0.02289283121913152,
            0.043164444107224746,
            0.21669716560818883,
            0.24225989336408812,
            0.020287111373358993,
            0.03312609817084387,
            0.21681478862847584,
            0.24463634931699113,
            0.02345177178004201,
            0.03730141834205415,
        ],
        "std": [
            0.043832862248693226,
            0.03452326954549232,
            0.053401140662012285,
            0.0730556474716259,
            0.04788020599385645,
            0.040309670766319,
            0.05117163534626215,
            0.06030064428723054,
            0.04458294838213221,
            0.03597696243350195,
            0.05786865052149905,
            0.06692733477994665,
        ],
        "target_name": [
            "E1-CC2",
            "E2-CC2",
            "f1-CC2",
            "f2-CC2",
            "E1-PBE0",
            "E2-PBE0",
            "f1-PBE0",
            "f2-PBE0",
            "E1-CAM",
            "E2-CAM",
            "f1-CAM",
            "f2-CAM",
        ],
    },
    # "qm9dft": {
    #     "mean": [-0.23997669940621352, 0.011123767412331285, 0.2511003712141015],
    #     "std": [0.02213143402267657, 0.046936069870866196, 0.04751888787058615],
    #     "target_name": ["homo", "lumo", "gap"],
    # },
    # (removed 3-target qm9dft entry to avoid conflicts)
    "qm9dft": {
        "mean" : [
            0.763239,     # mu: Debye
            21.740,       # alpha: Bohr^3
        -0.2755,       # homo: Hartree
            0.0648,       # lumo: Hartree
            0.3403,       # gap: Hartree
        13.2,          # r2: Bohr^2
            0.1859,       # zpve: Hartree
        -383.6          # U0: Hartree
        ],

        "std" : [
            0.747422,     # mu
            7.947,        # alpha
            0.0818,       # homo
            0.1049,       # lumo
            0.1401,       # gap
            5.3,          # r2
            0.0183,       # zpve
            45.6           # U0
            ],
        "target_name": ["mu", "alpha", "homo","lumo","gap","r2","zpve","U0"],
    },
    # 3-target variant commonly used: [homo, lumo, gap]
    "qm9dft_three": {
        "mean": [0.7654, -0.2762, 0.0598],
        "std": [0.7492, 0.0740, 0.0610],
        "target_name": ["homo", "lumo", "gap"],
    },
}





def main():
    seed = random.randint(0, 1000000)
    pl.seed_everything(seed)

    cfg = Cfg("run.yml")
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.finetune_args.device_id)
    cfg.finetune_args.seed = seed  

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed


    dictionary = Dictionary.load(cfg.finetune_args.dictionary_path)
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    if cfg.finetune_args.only_polar > 0:
        cfg.finetune_args.remove_polar_hydrogen = True
    elif cfg.finetune_args.only_polar < 0:
        cfg.finetune_args.remove_polar_hydrogen = False
    else:
        cfg.finetune_args.remove_hydrogen = True
        cfg.finetune_args.remove_polar_hydrogen = True



    logger = TensorBoardLogger('tb_logs/finetune', name=cfg.finetune_args.task_name)
    cfg.finetune_args.log_path = f'logs/finetune/{cfg.finetune_args.task_name}/version_{logger.version}'
    os.makedirs(cfg.finetune_args.log_path, exist_ok=True)
    logging.basicConfig(filename=cfg.finetune_args.log_path+'/finetune.log', level=logging.INFO)

    # Load datasets first to infer target dimension from data
    if not getattr(cfg.finetune_args, 'train_with_3d', True):
        print('Error: This simplified pipeline expects train_with_3d=True and LMDB inputs. Please update conf/run.yml.')
        return
    lmdb_data_train = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='train', args=cfg.finetune_args)
    lmdb_data_valid = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='valid', args=cfg.finetune_args)
    lmdb_data_test = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='test', args=cfg.finetune_args)

    # Infer num_classes from one batch if it mismatches config
    from torch.utils.data import DataLoader
    from mymol.finetune.load_data_finetune import collate_fn as _collate
    try:
        _peek = next(iter(DataLoader(
            lmdb_data_train,
            batch_size=min(2, max(1, int(getattr(cfg.finetune_args, 'batch_size', 32)))) ,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda b: _collate(b, dictionary),
        )))
        inferred_dim = int(_peek['target']['finetune_target'].size(1))
    except Exception as e:
        inferred_dim = cfg.finetune_args.num_classes
        logging.error(f"Failed to infer target dim from data: {e}")
    if inferred_dim != cfg.finetune_args.num_classes:
        logging.info(f"Adjusting num_classes from {cfg.finetune_args.num_classes} to {inferred_dim} based on dataset")
        cfg.finetune_args.num_classes = inferred_dim

    # Set model mode and build model with correct num_classes
    cfg.finetune_args.model_mode = "finetune"
    my_model = UniMolModel(cfg.finetune_args, dictionary)
    # Log model implementation path to ensure the intended module is used
    import inspect
    try:
        impl_path = inspect.getsourcefile(UniMolModel)
    except Exception:
        impl_path = str(UniMolModel)
    logging.info(f"UniMolModel implementation: {impl_path}")
    logging.info('Loading model parameters %s...' % cfg.finetune_args.model_path)

    classification_task = ['bbbp', 'bace', 'clintox', 'tox21', 'toxcast', 'sider', 'hiv', 'pcba',  'muv']
    regression_task = ['qm7dft', 'qm8dft','qm9dft', 'esol','freesolv','lipo']



    try:
        pretrained_state_dict = torch.load(cfg.finetune_args.model_path)['state_dict']
        model_state_dict = my_model.state_dict()
        modified_pretrained_params = {}
        for key, value in pretrained_state_dict.items():
            new_key = key.replace('model.', '')
            # new_key = new_key.replace('mlp_2d.model.', 'mlp_2d.')
            # new_key = new_key.replace('mlp_3d.model.', 'mlp_3d.')
            new_key = new_key.replace('mlp_2d.', 'mlp_2d.model.')
            new_key = new_key.replace('mlp_3d.', 'mlp_3d.model.')   
            modified_pretrained_params[new_key] = value
            # logging.info(f"原始: {key} -> 修改后: {new_key}")
        
        # modified_pretrained_params_finetune = {}
        # for key, value in model_state_dict.items():
        #     new_key = key.replace('mlp_2d.model.', 'mlp_2d.')
        #     new_key = new_key.replace('mlp_3d.model.', 'mlp_3d.')
        #     modified_pretrained_params_finetune[new_key] = value
        #     logging.info(f"origin: {key} -> modfied: {new_key}")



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

        # 加载状态字典
        my_model.load_state_dict(modified_pretrained_params, strict=False)
    except Exception as e:
        logging.error(f'Error when loading pretrain model: {e}')

    if not cfg.finetune_args.use_lora:
        for name, param in my_model.named_parameters():
            if "decoder_2dto3d" in name:
                param.requires_grad = False

     # ############### Lora ####################### #
    if cfg.finetune_args.use_lora:
        if cfg.finetune_args.task_name in classification_task:
            lora_task_type = 'classification'
        else:
            lora_task_type = 'regression'

        lora_config = LoraConfig(
            r=cfg.finetune_args.lora_rank,  # Low-rank size
            lora_alpha=cfg.finetune_args.lora_rank*2,  # LoRA scaling factor
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            # target_modules=["q_proj", "k_proj", "v_proj", "fc"],
            lora_dropout=0.1,  # Dropout during fine-tuning
            use_dora=True,
            bias="none",
            task_type = lora_task_type
        )

        lora_model = get_peft_model(my_model, lora_config)

        for name, param in lora_model.named_parameters():
            if "classification_heads" or "mlp_2d" or "gbf_proj" in name:
                param.requires_grad = True
            if name == 'base_model.model.classification_heads.bbbp.out_proj.lora_A.default.weight':
                param.requires_grad = False
            if name == 'base_model.model.classification_heads.bbbp.out_proj.lora_B.default.weight':
                param.requires_grad = False
            if "decoder_2dto3d" in name:
                param.requires_grad = False



        for name, param in lora_model.named_parameters():
            if param.requires_grad:
                logging.info(f"Trainable parameter: {name}")

     # ############### Lora ####################### #

    # frozen_params = []
    # for param in lora_model.parameters():
    #     if not param.requires_grad: 
    #         frozen_params.append(name)

    # # 打印被冻结的参数
    # logging.info("冻结的参数如下：")
    # for param in frozen_params:
    #     print(param)


    if cfg.finetune_args.task_name in ['bbbp', 'bace', 'hiv']:
        # finetune_loss = MultiTaskBCELoss(cfg.finetune_args)
        finetune_loss = FinetuneCrossEntropyLoss()

    elif cfg.finetune_args.task_name in ['clintox', 'tox21', 'toxcast', 'sider', 'pcba',  'muv']:
            finetune_loss = MultiTaskBCELoss(cfg.finetune_args)
            # finetune_loss = FinetuneCrossEntropyLoss()
    else:

        # Select proper mean/std for the task
        if cfg.finetune_args.task_name == 'qm9dft':
            # Use 3-target stats when dataset provides 3 targets; else 8-target
            if getattr(cfg.finetune_args, 'num_classes', 0) == 3:
                mean_task = task_metainfo['qm9dft_three']["mean"]
                std_task = task_metainfo['qm9dft_three']["std"]
            else:
                mean_task = task_metainfo['qm9dft']["mean"]
                std_task = task_metainfo['qm9dft']["std"]
        else:
            mean_task = task_metainfo[cfg.finetune_args.task_name]["mean"]
            std_task = task_metainfo[cfg.finetune_args.task_name]["std"]
        # Align mean/std length to inferred num_classes to avoid shape mismatch
        if isinstance(mean_task, list) and len(mean_task) != cfg.finetune_args.num_classes:
            logging.info(
                f"Adjusting mean/std length from {len(mean_task)} to {cfg.finetune_args.num_classes} to match dataset"
            )
            mean_task = mean_task[: cfg.finetune_args.num_classes]
            std_task = std_task[: cfg.finetune_args.num_classes]

        if cfg.finetune_args.task_name in ['qm7dft', 'qm8dft','qm9dft']:
            metric = "valid_agg_mae"
            finetune_loss = FinetuneSmoothMAELoss(mean=mean_task, std=std_task, args=cfg.finetune_args)
        elif cfg.finetune_args.task_name in ['esol','freesolv','lipo']:
            metric = 'valid_agg_rmse'
            finetune_loss = FinetuneMSELoss(mean=mean_task, std=std_task, args=cfg.finetune_args)

    # Datasets already loaded above

    if not cfg.finetune_args.use_lora:
        lightning_module = FinetuneLightningModule(my_model, finetune_loss, lmdb_data_train, lmdb_data_valid, lmdb_data_test, dictionary=dictionary, task_name=cfg.finetune_args.task_name, args=cfg.finetune_args)
    else:
        lightning_module = FinetuneLightningModule(lora_model, finetune_loss, lmdb_data_train, lmdb_data_valid, lmdb_data_test, dictionary=dictionary, task_name=cfg.finetune_args.task_name, args=cfg.finetune_args)
    
     

    

    lr_monitor = LearningRateMonitor(logging_interval='step')
    if cfg.finetune_args.task_name in classification_task:
        if cfg.finetune_args.save_metric == 'loss':
            checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )
        else:
            checkpoint_callback = ModelCheckpoint(
                monitor='val_res',
                mode='max',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )
        trainer = pl.Trainer(
            max_epochs=cfg.finetune_args.epoch,
            accelerator='gpu',
            val_check_interval=cfg.finetune_args.val_check_interval,
            callbacks=[checkpoint_callback, lr_monitor],
            logger=logger,
            strategy="ddp_find_unused_parameters_true",  # Updated for PyTorch Lightning 2.x
            devices="auto",  # Auto-detect available devices
            num_nodes=1,
            gradient_clip_val=1.0,
            precision="16-mixed",  # Mixed precision for faster training
            num_sanity_val_steps=0,
        )
    else:
        if cfg.finetune_args.save_metric == 'loss':
            checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )
        else:
            # For regression, use mean MAE we log as 'val_mae_mean'
            checkpoint_callback = ModelCheckpoint(
                monitor='val_mae_mean',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )
        trainer = pl.Trainer(
            max_epochs=cfg.finetune_args.epoch,
            accelerator='gpu',
            callbacks=[checkpoint_callback, lr_monitor],
            val_check_interval=cfg.finetune_args.val_check_interval,
            logger=logger,
            strategy="ddp_find_unused_parameters_true",  # Updated for PyTorch Lightning 2.x
            devices="auto",  # Auto-detect available devices
            num_nodes=1,
            gradient_clip_val=1.0,
            precision="16-mixed",  # Mixed precision for faster training
            num_sanity_val_steps=0,
        )
    
    
    trainer.fit(lightning_module)
    trainer.test()

    # best_checkpoints = trainer.checkpoint_callback.best_k_models
    # for checkpoint_path in best_checkpoints:
    #     model = lora_model.load_from_checkpoint(checkpoint_path)
    #     trainer.test(model)

if __name__ == '__main__':
    main()
