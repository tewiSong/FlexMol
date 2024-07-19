import logging
import os
import os.path as osp
import sys
sys.path.append('/home/stw/MyMol')
import json
import datetime
import torch
import random
import numpy as np
from tqdm import tqdm
# from MyMol.mymol.run.utils import Cfg
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from mymol.models import UniMolModel
import torch.optim as optim
from mymol.run import load_dataset, collate_fn, Cfg
from mymol.losses import UniMolLoss

# import multiprocessing as mp
# mp.set_start_method('spawn')

from unicore.data import Dictionary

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


if __name__ == '__main__':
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
    
    


    my_model = UniMolModel(cfg.model_args, dictionary)
    my_model = my_model.to(device)

    logging.info(f'[Training] Seed: {seed}')
    logging.info('Model Parameter Configuration:')
    for name, param in my_model.named_parameters():
        logging.info('my_model %s: %s, require_grad = %s' % (name, str(param.size()), str(param.requires_grad)))
    logging.info('#Parameters: %s' % count_parameters(my_model))

    if cfg.run_args.do_validate:
        lmdb_data_valid = load_dataset(dictionary, mask_idx, 'valid', cfg.dataset_args)
        dataloader_valid = DataLoader(lmdb_data_valid, batch_size=cfg.run_args.eval_batch_size, shuffle=False, num_workers=0 if device == 'cpu' else cfg.run_args.num_workers, collate_fn=lambda batch: collate_fn(batch, dictionary,device))


    if cfg.run_args.do_train:
        # Set training configuration
        lmdb_data_train = load_dataset(dictionary, mask_idx, 'train', cfg.dataset_args)
        
        current_learning_rate = cfg.run_args.learning_rate
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, my_model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=current_learning_rate)
        if cfg.run_args.warm_up_steps:
            warm_up_steps = cfg.run_args.warm_up_steps
        else:
            warm_up_steps = cfg.run_args.max_steps // 2

        init_step = 0
        if cfg.run_args.init_checkpoint:
            # Restore model from checkpoint directory
            # manually set in yml
            logging.info('Loading checkpoint %s...' % cfg.run_args.init_checkpoint)
            checkpoint = torch.load(os.path.join(cfg.run_args.init_checkpoint, 'checkpoint.pt'))
            init_step = checkpoint['step']
            my_model.load_state_dict(checkpoint['model_state_dict'])
            current_learning_rate = checkpoint['current_learning_rate']
            warm_up_steps = checkpoint['warm_up_steps']
            cooldown_rate = checkpoint['cooldown_rate']
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        else:
            logging.info('Randomly Initializing Model...')
            init_step = 0
        step = init_step

        # Set valid dataloader as it would be evaluated during training
        logging.info('initial learning rate: %s' % current_learning_rate)

        # Training Loop
        best_metrics = 0.0
        global_step = 0
        dataloader = DataLoader(lmdb_data_train, batch_size=cfg.run_args.batch_size, shuffle=True, num_workers=0 if device == 'cpu' else cfg.run_args.num_workers, collate_fn=lambda batch: collate_fn(batch, dictionary,device))
        unimol_loss = UniMolLoss(dictionary, cfg.run_args.seed, cfg.model_args)
        num_epochs = cfg.run_args.epoch
        for eph in range(num_epochs):
            
            training_loss = 0.0
            training_logs = []
            min_valid_loss = 1000000.0
            logging_outputs = []
            if global_step >= cfg.run_args.max_steps:
                break
    
            for batch in tqdm(dataloader, desc=f"Training Epoch {eph}/{num_epochs}", unit="batch"):
                my_model.train()
                masked_tokens = batch['target']["tokens_target"].ne(dictionary.pad())
                outputs = my_model(**batch['net_input'], encoder_masked_tokens=masked_tokens)
                loss, other_signal, logging_output = unimol_loss(outputs, batch, masked_tokens)
                training_logs.append(loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                summary_writer.add_scalar(f'train/loss_step', loss, global_step)

                if cfg.run_args.do_validate and global_step % cfg.run_args.valid_steps == 0 and global_step > 0:
                    logging.info(f'[Evaluating] Evaluating on Valid Dataset...')
                    logging.info(f'[Evaluating] Epoch {eph}, step {global_step}:')

                    my_model.eval()
                    loss_list_valid = []
                    with torch.no_grad():
                        for sample in tqdm(dataloader_valid, desc=f"Validating", unit="batch"):
                            masked_tokens_valid = sample['target']["tokens_target"].ne(dictionary.pad())
                            outputs_valid = my_model(**sample['net_input'], encoder_masked_tokens=masked_tokens_valid)
                            eval_loss, other_signal, logging_output_valid = unimol_loss(outputs_valid, sample, masked_tokens_valid)
                            loss_list_valid.append(eval_loss.cpu().detach().numpy().tolist())
                            summary_writer.add_scalar(f'validate/eval_loss', eval_loss, global_step)
                    loss_mean_valid = np.mean(loss_list_valid)
                    logging.info(f"[Evaluating] Average loss: {loss_mean_valid}")

                    if loss_mean_valid < min_valid_loss:
                        save_variable_list = {
                            'step': global_step,
                            'current_learning_rate': current_learning_rate,
                            'warm_up_steps': warm_up_steps,
                            'cooldown_rate': cfg.run_args.cooldown_rate
                        }
                        logging.info(f'[Training] Save model at step {global_step} epoch {eph}')
                        save_model(my_model, optimizer, save_variable_list, cfg.run_args, hparam_dict)
                        min_valid_loss = loss_mean_valid               

                if global_step >= warm_up_steps:
                    current_learning_rate = current_learning_rate / 10
                    logging.info(f'[Training] Change learning_rate to {current_learning_rate} at step {global_step}')
                    # optimizer = torch.optim.Adam(
                    #     filter(lambda p: p.requires_grad, my_model.parameters()),
                    #     lr=current_learning_rate
                    # )
                    optimizer = optim.Adam(filter(lambda p: p.requires_grad, my_model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      lr=current_learning_rate)
                    warm_up_steps = warm_up_steps * cfg.run_args.cooldown_rate

                if global_step >= cfg.run_args.max_steps:
                    break
                global_step += 1

            epoch_loss = sum([loss for loss in training_logs]) / len(training_logs)
            logging.info(f'[Training] Average train loss at step {global_step} is {epoch_loss}:')
            summary_writer.add_scalar('train/loss_epoch', epoch_loss, eph)
    

        summary_writer.close()
        logging.info('Training Completed!')
      
            
            