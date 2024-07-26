import torch
import pytorch_lightning as pl
from torch.optim import Adam
import logging
import os
import os.path as osp
import sys
sys.path.append('/home/stw/plMyMol')
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2" 
import json
import datetime
import random
import numpy as np
from tqdm import tqdm
# from MyMol.mymol.run.utils import Cfg
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from mymol.models import UniMolModel
import torch.optim as optim
from mymol.run import load_dataset, load_pcqm_dataset, collate_fn, Cfg
from mymol.losses import UniMolLoss
from mymol.run import MyLightningModule
from mymol.run import MyLightningWOValidModule
from unicore.data import Dictionary

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor


import multiprocessing as mp
mp.set_start_method("fork")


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


def save_model(model, optimizer, save_variable_list, pretrain_args, argparse_dict):
    """
    Save the parameters of the model and the optimizer,
    as well as some other variables such as step and learning_rate
    """
    with open(os.path.join(pretrain_args.log_path, 'config.json'), 'w') as fjson:
        json.dump(argparse_dict, fjson)

    torch.save({
        **save_variable_list,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()},
        os.path.join(pretrain_args.save_path, 'checkpoint.pt')
    )




def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    seed = random.randint(0, 1000000)
    seed_torch(seed)

    cfg = Cfg("run.yml")
    cfg.pretrain_args.seed = seed
    cfg.pretrain_args.seed = seed
    # cuda setting
    # device = torch.device('cuda:' + str(cfg.pretrain_args.gpu)) if torch.cuda.is_available() else torch.device('cpu')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        # torch.cuda.set_device(cfg.pretrain_args.gpu)
    # cfg.pretrain_args.device = device

    current_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    cfg.pretrain_args.save_path = f'tensorboard/{current_time}/{cfg.pretrain_args.dataset_name}'
    cfg.pretrain_args.log_path = f'log/{current_time}/{cfg.pretrain_args.dataset_name}'

    if not osp.isdir(cfg.pretrain_args.save_path):
        os.makedirs(cfg.pretrain_args.save_path)
    if not osp.isdir(cfg.pretrain_args.log_path):
        os.makedirs(cfg.pretrain_args.log_path)

    set_logger(cfg.pretrain_args)
    summary_writer = SummaryWriter(log_dir=cfg.pretrain_args.save_path)

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed


    # Initialize dataset
    # data_dir = osp.join('data', cfg.pretrain_args.dataset)
    # processed_path = osp.join(data_dir, 'processed')
    dictionary = Dictionary.load('/home/stw/dataset/unimol_pretrain/dict.txt')
    

    # add mask token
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

    if cfg.pretrain_args.dataset_name == 'unimol':
        lmdb_data_train = load_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
        lmdb_data_valid = load_dataset(dictionary, mask_idx, 'valid', cfg.pretrain_args)
        lightning_module = MyLightningModule(my_model, loss_fn, lmdb_data_train, lmdb_data_valid, lr=cfg.pretrain_args.learning_rate, batch_size=cfg.pretrain_args.batch_size, dictionary=dictionary, warm_up_steps=cfg.pretrain_args.warm_up_steps, cool_down_rate=cfg.pretrain_args.cooldown_rate)

    elif cfg.pretrain_args.dataset_name == 'pcqm':
        lmdb_data_train = load_pcqm_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
        lightning_module = MyLightningWOValidModule(my_model, loss_fn, lmdb_data_train, lr=cfg.pretrain_args.learning_rate, batch_size=cfg.pretrain_args.batch_size, dictionary=dictionary, warm_up_steps=cfg.pretrain_args.warm_up_steps, cool_down_rate=cfg.pretrain_args.cooldown_rate)

        

    
    
        
    # my_model = my_model.to(device)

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
        lr_monitor = LearningRateMonitor(logging_interval='step')
        if cfg.pretrain_args.dataset_name == 'unimol':
            checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )
            trainer = pl.Trainer(
                max_epochs=20,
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
                max_epochs=20,
                accelerator='gpu',
                callbacks=[checkpoint_callback, lr_monitor],
                logger=logger,
                strategy="ddp"
            )


    


    
    trainer.fit(lightning_module)

if __name__ == '__main__':
    main()

