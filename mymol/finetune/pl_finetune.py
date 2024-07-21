import torch
import pytorch_lightning as pl
from torch.optim import Adam
import logging
import os
import os.path as osp
import sys
sys.path.append('/home/stw/plMyMol')
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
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
from unicore.data import Dictionary

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

import multiprocessing as mp
mp.set_start_method("fork")

from pytorch_lightning.metrics.functional import accuracy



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


def save_model(model, optimizer, save_variable_list, run_args, argparse_dict):
    """
    Save the parameters of the model and the optimizer,
    as well as some other variables such as step and learning_rate
    """
    with open(os.path.join(run_args.log_path, 'config.json'), 'w') as fjson:
        json.dump(argparse_dict, fjson)

    torch.save({
        **save_variable_list,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()},
        os.path.join(run_args.save_path, 'checkpoint.pt')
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
    cfg.run_args.seed = seed
    cfg.dataset_args.seed = seed
    # cuda setting
    # device = torch.device('cuda:' + str(cfg.run_args.gpu)) if torch.cuda.is_available() else torch.device('cpu')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        # torch.cuda.set_device(cfg.run_args.gpu)
    # cfg.run_args.device = device

    current_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    cfg.run_args.save_path = f'tensorboard/{current_time}/{cfg.dataset_args.dataset_name}'
    cfg.run_args.log_path = f'log/{current_time}/{cfg.dataset_args.dataset_name}'

    if not osp.isdir(cfg.run_args.save_path):
        os.makedirs(cfg.run_args.save_path)
    if not osp.isdir(cfg.run_args.log_path):
        os.makedirs(cfg.run_args.log_path)

    set_logger(cfg.run_args)
    summary_writer = SummaryWriter(log_dir=cfg.run_args.save_path)

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed


    # Initialize dataset
    # data_dir = osp.join('data', cfg.run_args.dataset)
    # processed_path = osp.join(data_dir, 'processed')
    dictionary = Dictionary.load('/home/stw/dataset/unimol_pretrain/dict.txt')
    

    # add mask token
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    if cfg.run_args.only_polar > 0:
        cfg.dataset_args.remove_polar_hydrogen = True
    elif cfg.run_args.only_polar < 0:
        cfg.dataset_args.remove_polar_hydrogen = False
    else:
        cfg.dataset_args.remove_hydrogen = True
        cfg.dataset_args.remove_polar_hydrogen = True

    if cfg.dataset_args.dataset_name == 'unimol':
        lmdb_data_train = load_dataset(dictionary, mask_idx, 'train', cfg.dataset_args)
        lmdb_data_valid = load_dataset(dictionary, mask_idx, 'valid', cfg.dataset_args)
    elif cfg.dataset_args.dataset_name == 'pcqm':
        lmdb_data_train = load_pcqm_dataset(dictionary, mask_idx, 'train', cfg.dataset_args)
        lmdb_data_valid = load_pcqm_dataset(dictionary, mask_idx, 'valid', cfg.dataset_args)
        

    my_model = UniMolModel(cfg.model_args, dictionary)
    loss_fn = UniMolLoss(dictionary, cfg.run_args.seed, cfg.model_args)
    lightning_module = MyLightningModule(my_model, loss_fn, lmdb_data_train, lmdb_data_valid, lr=cfg.run_args.learning_rate, batch_size=cfg.run_args.batch_size, dictionary=dictionary, warm_up_steps=cfg.run_args.warm_up_steps, cool_down_rate=cfg.run_args.cool_down_rate)

        
    # my_model = my_model.to(device)

    logging.info(f'[Training] Seed: {seed}')
    logging.info('Model Parameter Configuration:')
    for name, param in my_model.named_parameters():
        logging.info('my_model %s: %s, require_grad = %s' % (name, str(param.size()), str(param.requires_grad)))
    logging.info('#Parameters: %s' % count_parameters(my_model))

    

    if cfg.run_args.init_checkpoint:
        logger = TensorBoardLogger('tb_logs', name='my_mol', version=13)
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
            resume_from_checkpoint=cfg.run_args.init_checkpoint,
            val_check_interval=cfg.run_args.val_check_interval,
            callbacks=[checkpoint_callback],
            logger=logger,
            strategy="ddp"
        )

    else:
        logger = TensorBoardLogger('tb_logs', name=cfg.dataset_args.dataset_name)
        checkpoint_callback = ModelCheckpoint(
            monitor='val_loss',
            mode='min',
            save_top_k=1,
            verbose=True,
            filename='best-checkpoint'
        )
        trainer = pl.Trainer(
            max_epochs=10,
            accelerator='gpu',
            val_check_interval=cfg.run_args.val_check_interval,
            callbacks=[checkpoint_callback],
            logger=logger,
            strategy="ddp"
        )

    


    
    trainer.fit(lightning_module)

if __name__ == '__main__':
    main()

