import pytorch_lightning as pl
import logging
import os
import sys

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Multi-GPU training: CUDA_VISIBLE_DEVICES should be set externally  
# os.environ["CUDA_VISIBLE_DEVICES"] = "7" 
import yaml
import random

from flexmol.data.load_data import load_3d_dataset
from conf_parser import Cfg
from flexmol.models import FlexMolModel
from flexmol.losses import FlexMolLoss3D
from flexmol.only3d import LightningModule3D
from flexmol.data.flexmol_datasets import Dictionary

from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
import torch



# import multiprocessing as mp
# mp.set_start_method("fork")
# mp.set_start_method("spawn")


class SaveConfigCallback(Callback):
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        config = pl_module.hparams
        with open('conf/run,yml', "w") as file:
            yaml.safe_dump(config, file)


class CustomModelCheckpoint(Callback):
    def __init__(self, save_every_epoch_after=8, logger_version=0):
        super().__init__()
        self.save_every_epoch_after = save_every_epoch_after
        self.best_train_loss = float('inf')
        self.save_path = f'logs/pretrain_3d/unimol2m/version_{logger_version}/checkpoint/'

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if epoch >= self.save_every_epoch_after:
            trainer.save_checkpoint(f"{self.save_path}model_epoch_{epoch}.ckpt")

        if pl_module.trainer.sanity_checking:
            return

        train_loss = trainer.callback_metrics['train_loss'].item()
        if train_loss < self.best_train_loss:
            self.best_train_loss = train_loss
            trainer.save_checkpoint(f"{self.save_path}best_train_loss_model.ckpt")

def main():
    seed = random.randint(0, 10000)
    pl.seed_everything(seed)

    cfg = Cfg("run.yml")
    cfg.pretrain_3d_args.seed = seed 

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed

    dictionary = Dictionary.load(cfg.pretrain_3d_args.dictionary_path)
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    
    if cfg.pretrain_3d_args.only_polar > 0:
        cfg.pretrain_3d_args.remove_polar_hydrogen = True
    elif cfg.pretrain_3d_args.only_polar < 0:
        cfg.pretrain_3d_args.remove_polar_hydrogen = False
    else:
        cfg.pretrain_3d_args.remove_hydrogen = True
        cfg.pretrain_3d_args.remove_polar_hydrogen = True

    # Set model mode for unified model
    cfg.pretrain_3d_args.model_mode = "pretrain_3d_only"
    my_model = FlexMolModel(cfg.pretrain_3d_args, dictionary)
    loss_fn = FlexMolLoss3D(dictionary, cfg.pretrain_3d_args.seed, cfg.pretrain_3d_args)


    logger = TensorBoardLogger('tb_logs', name=cfg.pretrain_3d_args.dataset_name)
    cfg.pretrain_3d_args.log_path = f'logs/pretrain_3d/{cfg.pretrain_3d_args.dataset_name}/version_{logger.version}'
    os.makedirs(cfg.pretrain_3d_args.log_path, exist_ok=True)
    logging.basicConfig(filename=cfg.pretrain_3d_args.log_path+'/pretrain.log', level=logging.INFO)


    

    try:
        pretrained_state_dict = torch.load(cfg.pretrain_3d_args.pretrain_model_path)['state_dict']
        model_state_dict = my_model.state_dict()
        modified_pretrained_params = {}
        
        for key, value in pretrained_state_dict.items():
            new_key = key.replace('model.', '')
            # new_key = new_key.replace('mlp_2d.model.', 'mlp_2d.')
            # new_key = new_key.replace('mlp_3d.model.', 'mlp_3d.')
            new_key = new_key.replace('mlp_2d.', 'mlp_2d.model.')
            new_key = new_key.replace('mlp_3d.', 'mlp_3d.model.')   
            modified_pretrained_params[new_key] = value


        my_model.decoder_2dto3d_copy.load_state_dict(my_model.decoder_2dto3d.state_dict())
        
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

    for name, param in my_model.named_parameters():
        if "decoder_2dto3d" in name:
            param.requires_grad = False
        if "mlp_3d" in name:
            param.requires_grad = False
        if "encoder_2d" in name:
            param.requires_grad = False
        if "spd_proj" in name:
            param.requires_grad = False
        if "edge_encoder" in name:
            param.requires_grad = False
        if "edge_dis_encoder" in name:
            param.requires_grad = False
        if "stp_head" in name:
            param.requires_grad = False

    for name, param in my_model.named_parameters():
        if param.requires_grad:
            logging.info(f"Trainable parameter: {name}")



    lmdb_data_train = load_3d_dataset(dictionary, mask_idx, 'train', cfg.pretrain_3d_args)
    lmdb_data_valid = load_3d_dataset(dictionary, mask_idx, 'valid', cfg.pretrain_3d_args)
    lightning_module = LightningModule3D(my_model, loss_fn, lmdb_data_train, lmdb_data_valid, dictionary=dictionary, args=cfg.pretrain_3d_args)

        

    cfg.pretrain_3d_args.log_path = f'log/version_{logger.version}/{cfg.pretrain_3d_args.dataset_name}'
    # set_logger(cfg.pretrain_3d_args)
    lr_monitor = LearningRateMonitor(logging_interval='step')
    # config_callback = SaveConfigCallback()
    
    
    # checkpoint_callback = CustomModelCheckpoint(save_every_epoch_after=8, logger_version=logger.version)
    checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            ) 
    trainer = pl.Trainer(
        max_epochs=cfg.pretrain_3d_args.epoch,
        gradient_clip_val=1.0,
        gradient_clip_algorithm='norm',
        accelerator='gpu',
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        strategy="ddp_find_unused_parameters_true",
        devices="auto",  # Use "auto" to correctly detect GPUs in distributed environments
        precision="16-mixed",  # Mixed precision for faster training
        num_sanity_val_steps=0,
    )

    
    trainer.fit(lightning_module)

if __name__ == '__main__':
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    main()
