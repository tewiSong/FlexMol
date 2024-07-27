import logging
import os
import os.path as osp
import sys
sys.path.append('/home/stw/MyMol')
os.environ["CUDA_VISIBLE_DEVICES"] = "2" 
import json
import datetime
import torch
import random
import numpy as np
from tqdm import tqdm
import math
# from MyMol.mymol.run.utils import Cfg
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from mymol.models import UniMolModel
import torch.optim as optim
from mymol.finetune import load_dataset, collate_fn, Cfg
from mymol.losses import FinetuneSmoothMAELoss, FinetuneMSELoss, FinetuneCrossEntropyLoss, MultiTaskBCELoss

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
    "qm9dft": {
        "mean": [-0.23997669940621352, 0.011123767412331285, 0.2511003712141015],
        "std": [0.02213143402267657, 0.046936069870866196, 0.04751888787058615],
        "target_name": ["homo", "lumo", "gap"],
    },
}

def valid_epoch(model, loss_fn,  dataloader, classification_head_name, split):
    my_model.eval()
    logging_outputs = []
    with torch.no_grad():
        loss_list_valid = []
                        
        for sample in tqdm(dataloader, desc=f"Validating", unit="batch"):
            outputs_valid = model(**sample['net_input'], classification_head_name=classification_head_name)
            loss, sample_size, logging_output = loss_fn(output=outputs_valid[0], sample=sample, is_training=False)

            eval_loss= loss_fn.compute_loss(sample=sample, net_output=outputs_valid[0])
            # loss_list_valid.append(eval_loss.cpu().detach().numpy().tolist())
            loss_list_valid.append(logging_output)
            summary_writer.add_scalar(f'validate/eval_loss', eval_loss, global_step)
        # loss_mean_valid = np.mean(loss_list_valid)
        # logging.info(f"[Evaluating] Average loss: {loss_mean_valid}")
        agg_mae = loss_fn.reduce_metrics(loss_list_valid, split, cfg.finetune_args.conf_size)
        logging.info(f"{split} agg_mae: {agg_mae:.5f}")
    return agg_mae

# def reduce_metrics(logging_outputs, split="valid", conf_size=11):
#     loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
#     sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
#     loss_avg = loss_sum / sample_size / math.log(2)
#     print(f"{split} loss: {loss_avg:.4f}")

#     if "valid" in split or "test" in split:
#         num_task = logging_outputs[0]['predict'].shape[-1]

#         y_true = torch.cat([log['target'] for log in logging_outputs], dim=0)
#         y_pred = torch.cat([log['predict'] for log in logging_outputs], dim=0)

#         y_true = y_true.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
#         y_pred = y_pred.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
        
#         agg_mae = np.abs(y_pred - y_true).mean(axis=0).mean(axis=0)
#         logging.info(f"{split} agg_mae: {agg_mae:.4f}")
#         return agg_mae
# def reduce_metrics(logging_outputs, split="valid", conf_size=11):
#     loss_sum = sum(log['loss'].float().cpu() for log in logging_outputs)
#     sample_size = sum(log['sample_size'] for log in logging_outputs)
#     loss_avg = loss_sum / sample_size / math.log(2)
#     print(f"{split} loss: {loss_avg:.4f}")

#     if "valid" in split or "test" in split:
#         num_task = logging_outputs[0]['predict'].shape[-1]

#         y_true = torch.cat([log['target'] for log in logging_outputs], dim=0)
#         y_pred = torch.cat([log['predict'] for log in logging_outputs], dim=0)

#         y_true = y_true.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
#         y_pred = y_pred.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
        
#         agg_mae = np.abs(y_pred - y_true).mean(axis=0).mean(axis=0)
#         logging.info(f"{split} agg_mae: {agg_mae:.4f}")
#         return agg_mae



if __name__ == '__main__':
    seed = random.randint(0, 1000000)
    seed_torch(seed)

    cfg = Cfg("run.yml")
    cfg.finetune_args.seed = seed
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(cfg.finetune_args.device)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    current_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    cfg.finetune_args.save_path = f'tensorboard/{current_time}/{cfg.finetune_args.task_name}'
    cfg.finetune_args.log_path = f'log/{current_time}/{cfg.finetune_args.task_name}'

    if not osp.isdir(cfg.finetune_args.save_path):
        os.makedirs(cfg.finetune_args.save_path)
    if not osp.isdir(cfg.finetune_args.log_path):
        os.makedirs(cfg.finetune_args.log_path)

    set_logger(cfg.finetune_args)
    summary_writer = SummaryWriter(log_dir=cfg.finetune_args.save_path)

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed


    # Initialize dataset
    # data_dir = osp.join('data', cfg.finetune_args.dataset)
    # processed_path = osp.join(data_dir, 'processed')
    dictionary = Dictionary.load('/home/stw/dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    if cfg.finetune_args.only_polar > 0:
        cfg.finetune_args.remove_polar_hydrogen = True
    elif cfg.finetune_args.only_polar < 0:
        cfg.finetune_args.remove_polar_hydrogen = False
    else:
        cfg.finetune_args.remove_hydrogen = True
        cfg.finetune_args.remove_polar_hydrogen = True

    my_model = UniMolModel(cfg.finetune_args, dictionary)
    my_model = my_model.to(device)

    logging.info('Loading model parameters %s...' % cfg.finetune_args.model_path)
    # checkpoint = torch.load(cfg.finetune_args.model_path)
    # my_model.load_state_dict(checkpoint['model_state_dict'])

    pretrained_state_dict = torch.load(cfg.finetune_args.model_path)
    model_state_dict = my_model.state_dict()
    matched_state_dict = {k: v for k, v in pretrained_state_dict.items() if k in model_state_dict and v.size() == model_state_dict[k].size()}
    model_state_dict.update(matched_state_dict)
    my_model.load_state_dict(model_state_dict)

    classification_task = ['bbbp', 'bace', 'hiv', 'clintox', 'tox21', 'toxcast', 'sider', 'hiv', 'pcba',  'muv']
    regression_task = ['qm7dft', 'qm8dft','qm9dft', 'esol','freesolv','lipo']


    if cfg.finetune_args.task_name in ['bbbp', 'bace', 'hiv']:
        finetune_loss = FinetuneCrossEntropyLoss()

    elif cfg.finetune_args.task_name in ['clintox', 'tox21', 'toxcast', 'sider', 'hiv', 'pcba',  'muv']:
            finetune_loss = MultiTaskBCELoss(cfg.finetune_args)
    else:

        mean_task = task_metainfo[cfg.finetune_args.task_name]["mean"]
        std_task = task_metainfo[cfg.finetune_args.task_name]["std"]

        if cfg.finetune_args.task_name in ['qm7dft', 'qm8dft','qm9dft']:
            metric = "valid_agg_mae"
            finetune_loss = FinetuneSmoothMAELoss(mean=mean_task, std=std_task, args=cfg.finetune_args)
        elif cfg.finetune_args.task_name in ['esol','freesolv','lipo']:
            metric = 'valid_agg_rmse'
            finetune_loss = FinetuneMSELoss(mean=mean_task, std=std_task, args=cfg.finetune_args)
        # else:
        #     metric = 'valid_agg_auc'
            
        # For BBBP, BACE and HIV, we set `loss_func=finetune_cross_entropy`.
        # For ClinTox, Tox21, ToxCast, SIDER, HIV, PCBA and MUV, we set `loss_func=multi_task_BCE`.
        


    if cfg.finetune_args.do_train:
        # Set training configuration
        lmdb_data_train = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='train', args=cfg.finetune_args)
        lmdb_data_valid = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='valid', args=cfg.finetune_args)

        dataloader = DataLoader(lmdb_data_train, batch_size=cfg.finetune_args.batch_size, shuffle=True, num_workers=0 if device == 'cpu' else cfg.finetune_args.num_workers, collate_fn=lambda batch: collate_fn(batch, dictionary,device))
        dataloader_valid = DataLoader(lmdb_data_valid, batch_size=cfg.finetune_args.eval_batch_size, shuffle=False, num_workers=0 if device == 'cpu' else cfg.finetune_args.num_workers, collate_fn=lambda batch: collate_fn(batch, dictionary,device))
        
        current_learning_rate = cfg.finetune_args.learning_rate
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, my_model.parameters()), 
                      betas=(0.9, 0.99), 
                            eps=1e-6, 
                            weight_decay=0.0, 
                            lr=current_learning_rate)
        if cfg.finetune_args.warm_up_steps:
            warm_up_steps = cfg.finetune_args.warm_up_steps
        else:
            warm_up_steps = cfg.finetune_args.max_steps // 2

        init_step = 0
        if cfg.finetune_args.init_checkpoint:
            # Restore model from checkpoint directory
            # manually set in yml
            logging.info('Loading checkpoint %s...' % cfg.finetune_args.init_checkpoint)
            checkpoint = torch.load(os.path.join(cfg.finetune_args.init_checkpoint, 'checkpoint.pt'))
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
        best_metrics = 0.0  # valid_agg_mae for pm9
        global_step = 0
        
        
        # task_name = cfg.finetune_args.task_name
        min_valid_agg_mae = 1000000.0
        max_metric = 0.0

        num_epochs = cfg.finetune_args.epoch
        for eph in range(num_epochs):
            training_loss = 0.0
            training_logs = []
            
            logging_outputs = []
            if global_step >= cfg.finetune_args.max_steps:
                break
    
            for batch in tqdm(dataloader, desc=f"Training Epoch {eph}/{num_epochs}", unit="batch"):
                my_model.train()
                outputs = my_model(**batch['net_input'], classification_head_name=cfg.finetune_args.task_name)
                loss, sample_size, logging_output = finetune_loss(output=outputs[0], sample=batch, is_training=True)

                loss = finetune_loss.compute_loss(net_output=outputs[0], sample=batch, reduce=True)
                # training_loss += loss
                training_logs.append(loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                summary_writer.add_scalar(f'train/loss_step', loss, global_step)

                if global_step % cfg.finetune_args.valid_steps == 0:
                    logging.info(f'[Evaluating] Evaluating on Valid Dataset...')
                    logging.info(f'[Evaluating] Epoch {eph}, step {global_step}:')
                    valid_result = valid_epoch(model=my_model, loss_fn=finetune_loss, dataloader=dataloader_valid, classification_head_name=cfg.finetune_args.task_name, split='valid')
                    if cfg.finetune_args.task_name in regression_task:
                        if valid_result < min_valid_agg_mae:
                            save_variable_list = {
                                'step': global_step,
                                'current_learning_rate': current_learning_rate,
                                'warm_up_steps': warm_up_steps,
                                'cooldown_rate': cfg.finetune_args.cooldown_rate
                            }
                            logging.info(f'[Training] Save model at step {global_step} epoch {eph}')
                            save_model(my_model, optimizer, save_variable_list, cfg.finetune_args, hparam_dict)
                            min_valid_agg_mae = valid_result
                    else:
                        if valid_result > max_metric:
                            save_variable_list = {
                                'step': global_step,
                                'current_learning_rate': current_learning_rate,
                                'warm_up_steps': warm_up_steps,
                                'cooldown_rate': cfg.finetune_args.cooldown_rate
                            }
                            logging.info(f'[Training] Save model at step {global_step} epoch {eph}')
                            save_model(my_model, optimizer, save_variable_list, cfg.finetune_args, hparam_dict)
                            max_metric = valid_result
                    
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
                    warm_up_steps = warm_up_steps * cfg.finetune_args.cooldown_rate

                if global_step >= cfg.finetune_args.max_steps:
                    break
                global_step += 1

            epoch_loss = sum([loss for loss in training_logs]) / len(training_logs)
            logging.info(f'[Training] Average train loss at step {global_step} is {epoch_loss}:')
            summary_writer.add_scalar('train/loss_epoch', epoch_loss, eph)

        
        summary_writer.close()
      
    if cfg.finetune_args.do_test:
        lmdb_data_test = load_dataset(dictionary, task=cfg.finetune_args.task_name, split='test', args=cfg.finetune_args)
        checkpoint = torch.load(cfg.finetune_args.save_path  + '/checkpoint.pt')
        my_model.load_state_dict(checkpoint['model_state_dict'])
        dataloader = DataLoader(lmdb_data_test, batch_size=cfg.finetune_args.eval_batch_size, shuffle=False, num_workers=0 if device == 'cpu' else cfg.finetune_args.num_workers, collate_fn=lambda batch: collate_fn(batch, dictionary,device))
        teat_metric = valid_epoch(model=my_model, loss_fn=finetune_loss, dataloader=dataloader, classification_head_name=cfg.finetune_args.task_name, split='test')
        logging.info(f'[Test] test_result: {teat_metric}')
        logging.info(f'[Test] save model at: {cfg.finetune_args.save_path}')
        logging.info(f'[Test] use pretrain model: {cfg.finetune_args.model_path}')
                    
            