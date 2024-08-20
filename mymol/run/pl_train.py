import torch
import pytorch_lightning as pl
from torch.optim import Adam
import logging
import os
import os.path as osp
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3" 
import yaml
import datetime
import random

import torch.optim as optim
from mymol.run import load_dataset, load_pcqm_dataset, collate_fn, Cfg
from mymol.models import UniMolModel
from mymol.losses import UniMolLoss
from mymol.run import MyLightningModule
from mymol.run import MyLightningWOValidModule
from unicore.data import Dictionary

from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor



# import multiprocessing as mp
# mp.set_start_method("fork")
# mp.set_start_method("spawn")


class SaveConfigCallback(Callback):
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        config = pl_module.hparams
        with open('conf/run,yml', "w") as file:
            yaml.safe_dump(config, file)

def set_logger(args):
    """
    Write logs to checkpoint and console
    """
    if args.do_train:
        log_file = os.path.join(args.log_path or args.init_checkpoint, 'train.log')
    else:
        log_file = os.path.join(args.log_path or args.init_checkpoint, 'test.log')

    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_file,
        filemode='w+'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)



def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    seed = random.randint(0, 1000000)
    pl.seed_everything(seed)

    cfg = Cfg("run.yml")
    cfg.pretrain_args.seed = seed 

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed


    # Initialize dataset
    # data_dir = osp.join('data', cfg.pretrain_args.dataset)
    # processed_path = osp.join(data_dir, 'processed')
    dictionary = Dictionary.load('../dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    
    if cfg.pretrain_args.only_polar > 0:
        cfg.pretrain_args.remove_polar_hydrogen = True
    elif cfg.pretrain_args.only_polar < 0:
        cfg.pretrain_args.remove_polar_hydrogen = False
    else:
        cfg.pretrain_args.remove_hydrogen = True
        cfg.pretrain_args.remove_polar_hydrogen = True

    my_model = UniMolModel(cfg.pretrain_args, dictionary)
    loss_fn = UniMolLoss(dictionary, cfg.pretrain_args.seed, cfg.pretrain_args)

    # state_dict_2d_expert = torch.load(cfg.pretrain_args.init_2d_expert_path)
    # matched_state_dict= {k: v for k, v in state_dict_2d_expert.items() if k in my_model.encoder_2d.state_dict() and v.size() == my_model.encoder_2d.state_dict()[k].size()}
    # my_model.encoder_2d.state_dict().update(matched_state_dict)
    # my_model.encoder_2d.load_state_dict(my_model.encoder_2d.state_dict())

    # state_dict_3d_expert = torch.load(cfg.pretrain_args.init_3d_expert_path)
    # matched_state_dict= {k: v for k, v in state_dict_3d_expert.items() if k in my_model.encoder_3d.state_dict() and v.size() == my_model.encoder_3d.state_dict()[k].size()}
    # my_model.encoder_3d.state_dict().update(matched_state_dict)
    # my_model.encoder_3d.load_state_dict(my_model.encoder_3d.state_dict())

    if cfg.pretrain_args.dataset_name == 'unimol':
        lmdb_data_train = load_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
        lmdb_data_valid = load_dataset(dictionary, mask_idx, 'valid', cfg.pretrain_args)
        lightning_module = MyLightningModule(my_model, loss_fn, lmdb_data_train, lmdb_data_valid, lr=cfg.pretrain_args.learning_rate, batch_size=cfg.pretrain_args.batch_size, dictionary=dictionary, warm_up_steps=cfg.pretrain_args.warm_up_steps, cool_down_rate=cfg.pretrain_args.cooldown_rate)

    elif cfg.pretrain_args.dataset_name == 'pcqm':
        lmdb_data_train = load_pcqm_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
        lightning_module = MyLightningWOValidModule(my_model, loss_fn, lmdb_data_train, dictionary=dictionary, args=cfg.pretrain_args)

        

    logging.info(f'[Training] Seed: {seed}')
    logging.info('Model Parameter Configuration:')
    for name, param in my_model.named_parameters():
        logging.info('my_model %s: %s, require_grad = %s' % (name, str(param.size()), str(param.requires_grad)))
    logging.info('#Parameters: %s' % count_parameters(my_model))

    

    if cfg.pretrain_args.init_checkpoint:
        logger = TensorBoardLogger('tb_logs', name='my_mol', version=13)
        lr_monitor = LearningRateMonitor(logging_interval='step')
        checkpoint_callback = ModelCheckpoint(
            monitor='val_loss',
            dirpath='./tb_logs/my_mol/version_13/checkpoints',
            mode='min',
            save_top_k=1,
            verbose=True,
            filename='best-checkpoint'
        )
       
        logging.info('init checkpoint')
        trainer = pl.Trainer(
            max_epochs=10,
            accelerator='gpu',
            resume_from_checkpoint=cfg.pretrain_args.init_checkpoint,
            val_check_interval=cfg.pretrain_args.val_check_interval,
            callbacks=[checkpoint_callback, lr_monitor],
            logger=logger,
            strategy="ddp"
        )

    else:
        logger = TensorBoardLogger('tb_logs', name=cfg.pretrain_args.dataset_name)
        cfg.pretrain_args.log_path = f'log/version_{logger.version}/{cfg.pretrain_args.dataset_name}'
        set_logger(cfg.pretrain_args)
        lr_monitor = LearningRateMonitor(logging_interval='step')
        # config_callback = SaveConfigCallback()
        if cfg.pretrain_args.dataset_name == 'unimol':
            checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            ) 
            trainer = pl.Trainer(
                max_epochs=cfg.pretrain_args.epoch,
                gradient_clip_val=1.0,
                gradient_clip_algorithm='norm',
                accelerator='gpu',
                val_check_interval=cfg.pretrain_args.val_check_interval,
                callbacks=[checkpoint_callback, lr_monitor],
                logger=logger,
                strategy="ddp"
            )
        elif cfg.pretrain_args.dataset_name == 'pcqm':
            checkpoint_callback = ModelCheckpoint(
                monitor='train_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )
            trainer = pl.Trainer(
                max_epochs=cfg.pretrain_args.epoch,
                gradient_clip_val=1.0,
                gradient_clip_algorithm='norm',
                accelerator=cfg.pretrain_args.device,
                callbacks=[checkpoint_callback, lr_monitor],
                logger=logger,
                strategy="ddp",
                gpus=2,
                num_nodes=1
            )

    
    trainer.fit(lightning_module)

if __name__ == '__main__':
    main()

