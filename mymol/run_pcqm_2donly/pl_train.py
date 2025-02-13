import pytorch_lightning as pl
import logging
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3" 
import yaml
import random

from mymol.run_pcqm import load_pcqm_dataset, Cfg
from mymol.models import UniMolModel
from mymol.losses import UniMolLoss2D
# from mymol.run_pcqm import MyLightningModule
from mymol.run_pcqm_2donly import MyLightningWOValidModule
from unicore.data import Dictionary

from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
import torch



import multiprocessing as mp
# mp.set_start_method("fork")
# mp.set_start_method("spawn")


class SaveModelAtEpoch(Callback):
    def __init__(self, epoch):
        super().__init__()
        self.epoch = epoch

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch == self.epoch:
            # Save model after the specified epoch
            filename = f'checkpoint-epoch-{self.epoch + 1}.ckpt'  # Epochs are zero-indexed
            trainer.save_checkpoint(filename)
            print(f'Saved checkpoint at epoch {self.epoch + 1}')

class SaveConfigCallback(Callback):
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        config = pl_module.hparams
        with open('conf/run,yml', "w") as file:
            yaml.safe_dump(config, file)


class CustomModelCheckpoint(Callback):
    def __init__(self, save_every_epoch_after=8):
        super().__init__()
        self.save_every_epoch_after = save_every_epoch_after
        self.best_train_loss = float('inf')

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if epoch >= self.save_every_epoch_after:
            trainer.save_checkpoint(f"model_epoch_{epoch}.ckpt")

        if pl_module.trainer.sanity_checking:
            return

        train_loss = trainer.callback_metrics['train_loss'].item()
        if train_loss < self.best_train_loss:
            self.best_train_loss = train_loss
            trainer.save_checkpoint("best_train_loss_model.ckpt")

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
    dictionary = Dictionary.load('/home/skl/stw/dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    
    if cfg.pretrain_args.only_polar > 0:
        cfg.pretrain_args.remove_polar_hydrogen = True
    elif cfg.pretrain_args.only_polar < 0:
        cfg.pretrain_args.remove_polar_hydrogen = False
    else:
        cfg.pretrain_args.remove_hydrogen = True
        cfg.pretrain_args.remove_polar_hydrogen = True

    my_model = UniMolModel(cfg.pretrain_args, dictionary)
    loss_fn = UniMolLoss2D(dictionary, cfg.pretrain_args.seed, cfg.pretrain_args)

    # state_dict_2d_expert = torch.load(cfg.pretrain_args.init_2d_expert_path)
    # matched_state_dict= {k: v for k, v in state_dict_2d_expert.items() if k in my_model.encoder_2d.state_dict() and v.size() == my_model.encoder_2d.state_dict()[k].size()}
    # my_model.encoder_2d.state_dict().update(matched_state_dict)
    # my_model.encoder_2d.load_state_dict(my_model.encoder_2d.state_dict())

    # state_dict_3d_expert = torch.load(cfg.pretrain_args.init_3d_expert_path)
    # matched_state_dict= {k: v for k, v in state_dict_3d_expert.items() if k in my_model.encoder_3d.state_dict() and v.size() == my_model.encoder_3d.state_dict()[k].size()}
    # my_model.encoder_3d.state_dict().update(matched_state_dict)
    # my_model.encoder_3d.load_state_dict(my_model.encoder_3d.state_dict())

    logger = TensorBoardLogger('tb_logs', name=cfg.pretrain_args.dataset_name)
    cfg.pretrain_args.log_path = f'logs/pretrain/{cfg.pretrain_args.dataset_name}/version_{logger.version}'
    os.makedirs(cfg.pretrain_args.log_path, exist_ok=True)
    logging.basicConfig(filename=cfg.pretrain_args.log_path+'/pretrain.log', level=logging.INFO)


    

    try:
        logging.info('Loading model parameters %s...' % cfg.pretrain_args.init_2d_expert_path)
        state_dict_2d_expert = torch.load(cfg.pretrain_args.init_2d_expert_path)['state_dict']
        model_state_dict = my_model.state_dict()
        modified_2d_expert_params = {}
        for key, value in state_dict_2d_expert.items():
            new_key = key.replace('model.', '')
            modified_2d_expert_params[new_key] = value
        logging.info(f'2d_param_keys: {modified_2d_expert_params.keys()}')

        logging.info(f'encoder_2d_keys: {model_state_dict.keys()}')

        # matched_params = {k: v for k, v in modified_2d_expert_params.items() if k in model_state_dict}
        matched_params = {k: v for k, v in modified_2d_expert_params.items() if k in model_state_dict and v.size() == model_state_dict[k].size()}
        for k, v in matched_params.items():
            logging.info(f'matched params: {k}, shape: {v.shape}')
        
        my_model.encoder_2d.state_dict().update(matched_params)
    except Exception as e:
        logging.error(f'Error when loading 2d model: {e}')

    try:
        logging.info('Loading model parameters %s...' % cfg.pretrain_args.init_3d_expert_path)
        state_dict_3d_expert = torch.load(cfg.pretrain_args.init_3d_expert_path)['state_dict']
        model_state_dict = my_model.state_dict()
        modified_3d_expert_params = {}
        for key, value in state_dict_3d_expert.items():
            new_key = key.replace('model.', '')
            modified_3d_expert_params[new_key] = value

        # matched_params = {k: v for k, v in modified_2d_expert_params.items() if k in model_state_dict}
        matched_params = {k: v for k, v in modified_3d_expert_params.items() if k in model_state_dict and v.size() == model_state_dict[k].size()}
        for k, v in matched_params.items():
            logging.info(f'matched params: {k}, shape: {v.shape}')
        
        my_model.encoder_3d.state_dict().update(matched_params)
    except Exception as e:
        logging.error(f'Error when loading 3d model: {e}')


    if cfg.pretrain_args.do_valid is True:
        lmdb_data_train = load_pcqm_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
        lmdb_data_valid = load_pcqm_dataset(dictionary, mask_idx, 'valid', cfg.pretrain_args)
        lightning_module = MyLightningModule(my_model, loss_fn, lmdb_data_train, lmdb_data_valid,  dictionary=dictionary, args=cfg.pretrain_args)

    else:
        lmdb_data_train = load_pcqm_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
        lightning_module = MyLightningWOValidModule(my_model, loss_fn, lmdb_data_train, dictionary=dictionary, args=cfg.pretrain_args)

        


    

    if cfg.pretrain_args.init_checkpoint:
        # logger = TensorBoardLogger('tb_logs', name='my_mol', version=13)
        # lr_monitor = LearningRateMonitor(logging_interval='step')
        # checkpoint_callback = ModelCheckpoint(
        #     monitor='val_loss',
        #     dirpath='./tb_logs/my_mol/version_13/checkpoints',
        #     mode='min',
        #     save_top_k=1,
        #     verbose=True,
        #     filename='best-checkpoint'
        # )
       
        logging.info(f"Resuming training from checkpoint: {cfg.pretrain_args.init_checkpoint}")
        # Load the checkpoint during Trainer initialization
        lr_monitor = LearningRateMonitor(logging_interval='step')
        checkpoint_callback = ModelCheckpoint(
            monitor='val_loss',  # or 'train_loss' based on your monitoring metrics
            dirpath='/home/stw/plMyMol/tb_logs/pcqm2m/version_6/checkpoints',
            mode='min',
            save_top_k=1,
            verbose=True,
            filename='best-checkpoint'
        )
        logging.info('inited checkpoint')
        trainer = pl.Trainer(
            max_epochs=10,
            accelerator='gpu',
            resume_from_checkpoint='/home/stw/plMyMol/tb_logs/pcqm2m/version_6/checkpoints/best-checkpoint.ckpt',
            val_check_interval=cfg.pretrain_args.val_check_interval,
            callbacks=[checkpoint_callback, lr_monitor],
            logger=logger,
            strategy="ddp"
        )

    else:
        
        cfg.pretrain_args.log_path = f'log/version_{logger.version}/{cfg.pretrain_args.dataset_name}'
        # set_logger(cfg.pretrain_args)
        lr_monitor = LearningRateMonitor(logging_interval='step')
        # config_callback = SaveConfigCallback()

        # checkpoint_callback = CustomModelCheckpoint(save_every_epoch_after=8)
        if cfg.pretrain_args.do_valid is True:
            # checkpoint_callback = ModelCheckpoint(
            #     monitor='val_loss',
            #     mode='min',
            #     save_top_k=1,
            #     verbose=True,
            #     filename='best-checkpoint'
            # ) 
            checkpoint_callback_best = ModelCheckpoint(
                monitor='val_loss',
                mode='min',
                save_top_k=1,
                verbose=True,
                filename='best-checkpoint'
            )

            # Callback to save the last model at the end of training
            checkpoint_callback_last = ModelCheckpoint(
                save_last=True,
                verbose=True,
                filename='last-checkpoint'
            )
            trainer = pl.Trainer(
                max_epochs=cfg.pretrain_args.epoch,
                gradient_clip_val=1.0,
                gradient_clip_algorithm='norm',
                accelerator=cfg.pretrain_args.device,
                # accelerator='cpu',
                callbacks=[checkpoint_callback_best, checkpoint_callback_last, lr_monitor],
                logger=logger,
                strategy="ddp",
                gpus=2,
                num_nodes=1
            )


        else:
            checkpoint_callback_best = ModelCheckpoint(
                    monitor='train_loss',
                    mode='min',
                    save_top_k=1,
                    verbose=True,
                    filename='best-checkpoint'
                ) 
            checkpoint_callback_last = ModelCheckpoint(
                save_last=True,
                verbose=True,
                filename='last-checkpoint'
            )
            # checkpoint_callback_at_epoch_6 = SaveModelAtEpoch(6)
            trainer = pl.Trainer(
                max_epochs=cfg.pretrain_args.epoch,
                gradient_clip_val=1.0,
                gradient_clip_algorithm='norm',
                accelerator=cfg.pretrain_args.device,
                # accelerator='cpu',
                callbacks=[checkpoint_callback_best, checkpoint_callback_last, lr_monitor],
                logger=logger,
                strategy="ddp",
                gpus=2,
                num_nodes=1
            )

    
    trainer.fit(lightning_module)

if __name__ == '__main__':
    mp.set_start_method("spawn")
    main()

