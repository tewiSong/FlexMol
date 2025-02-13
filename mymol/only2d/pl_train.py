import pytorch_lightning as pl
import logging
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1,3,4" 
import yaml
import random

from mymol.only2d import load_2d_dataset
# from mymol.only2d import load_data_token_only
from mymol.models import UniMolModel
from mymol.losses import UniMolLoss2D
from mymol.only2d import MyLightningModule

from mymol.only2d import MyLightningWOValidModule
from unicore.data import Dictionary
from mymol.run import Cfg

from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
import torch



import multiprocessing as mp
# mp.set_start_method("fork")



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
        self.save_path = f'logs/pretrain_2d/unimol2d/version_{logger_version}/checkpoint/'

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
    cfg.pretrain_2d_args.seed = seed 

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed

    dictionary = Dictionary.load('/home/skl/stw/dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    
    if cfg.pretrain_2d_args.only_polar > 0:
        cfg.pretrain_2d_args.remove_polar_hydrogen = True
    elif cfg.pretrain_2d_args.only_polar < 0:
        cfg.pretrain_2d_args.remove_polar_hydrogen = False
    else:
        cfg.pretrain_2d_args.remove_hydrogen = True
        cfg.pretrain_2d_args.remove_polar_hydrogen = True

    my_model = UniMolModel(cfg.pretrain_2d_args, dictionary)
    loss_fn = UniMolLoss2D(dictionary, cfg.pretrain_2d_args.seed, cfg.pretrain_2d_args)


    logger = TensorBoardLogger('tb_logs', name=cfg.pretrain_2d_args.dataset_name)
    cfg.pretrain_2d_args.log_path = f'logs/pretrain_2d/{cfg.pretrain_2d_args.dataset_name}/version_{logger.version}'
    os.makedirs(cfg.pretrain_2d_args.log_path, exist_ok=True)
    logging.basicConfig(filename=cfg.pretrain_2d_args.log_path+'/pretrain.log', level=logging.INFO)


    

    try:
        pretrained_state_dict = torch.load(cfg.pretrain_2d_args.pretrain_model_path)['state_dict']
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
        
        
        logging.info(f'pretrained_state_dict: {modified_pretrained_params.keys()}')

        logging.info(f'2d_model_state_dict: {model_state_dict.keys()}')

        # my_model.decoder_2dto3d_copy.load_state_dict(my_model.decoder_2dto3d.state_dict())
        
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
        if "decoder_3dto2d" in name:
            param.requires_grad = False
        if "gbf" in name:
            param.requires_grad = False
        if "mlp_2d" in name:
            param.requires_grad = False
        if "encoder_3d" in name:
            param.requires_grad = False

        if "decoder_2dto3d_copy" in name:
            param.requires_grad = False
        if "ln_attn_3d" in name:
            param.requires_grad = False
        if "ln_attn_2d" in name:
            param.requires_grad = False
        
        if "embed_tokens_3d" in name:
            param.requires_grad = False

    for name, param in my_model.named_parameters():
        if param.requires_grad:
            logging.info(f"Trainable parameter: {name}")

    if cfg.pretrain_2d_args.do_valid:
 

        lmdb_data_train = load_2d_dataset(dictionary, mask_idx, 'train', cfg.pretrain_2d_args)
        lmdb_data_valid = load_2d_dataset(dictionary, mask_idx, 'valid', cfg.pretrain_2d_args)
        lightning_module = MyLightningModule(my_model, loss_fn, lmdb_data_train, lmdb_data_valid, dictionary=dictionary, args=cfg.pretrain_2d_args)

        last_checkpoint_callback = ModelCheckpoint(
            save_last=True,  # 保存最后一个 epoch 的模型
            verbose=True,
            filename='{epoch}-last-checkpoint'  # 为最后一个 epoch 的模型文件命名
        )
        checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            ) 
    else:
        lmdb_data_train = load_2d_dataset(dictionary, mask_idx, 'train', cfg.pretrain_2d_args)
        lightning_module = MyLightningWOValidModule(my_model, loss_fn, lmdb_data_train, dictionary=dictionary, args=cfg.pretrain_2d_args)

        # checkpoint_callback = ModelCheckpoint(
        #         monitor='train_loss',
        #         mode='min',
        #         save_top_k=1,
        #         verbose=True,
        #         filename='best-checkpoint'
        #     ) 
        # last_checkpoint_callback = ModelCheckpoint(
        #     save_last=True,  # 保存最后一个 epoch 的模型
        #     verbose=True,
        #     filename='{epoch}-last-checkpoint'  # 为最后一个 epoch 的模型文件命名
        # )
          

        checkpoint_callback = ModelCheckpoint(
                monitor='train_loss',
                mode='min',
                verbose=True,
                filename='{epoch}-{step}',    # 文件命名格式
                every_n_epochs=1,             # 每个epoch保存一次
                save_top_k=-1,  
            ) 

        

    cfg.pretrain_2d_args.log_path = f'log/version_{logger.version}/{cfg.pretrain_2d_args.dataset_name}'
    # set_logger(cfg.pretrain_2d_args)
    lr_monitor = LearningRateMonitor(logging_interval='step')
    # config_callback = SaveConfigCallback()
    
    
    # checkpoint_callback = CustomModelCheckpoint(save_every_epoch_after=8, logger_version=logger.version)
    # checkpoint_callback = ModelCheckpoint(
    #             monitor='val_loss',
    #             mode='min',
    #             save_top_k=1,
    #             verbose=True,
    #             filename='best-checkpoint'
    #         ) 
    trainer = pl.Trainer(
        max_epochs=cfg.pretrain_2d_args.epoch,
        gradient_clip_val=1.0,
        gradient_clip_algorithm='norm',
        accelerator=cfg.pretrain_2d_args.device,
        # accelerator='cpu',
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        strategy="ddp",
        gpus=3,
        num_nodes=1
    )

    
    trainer.fit(lightning_module)

if __name__ == '__main__':
    mp.set_start_method("spawn")
    main()