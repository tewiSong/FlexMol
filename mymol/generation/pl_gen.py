import torch
import pytorch_lightning as pl
import logging
import os
import os.path as osp
import random
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
from mymol.models import UnimolConfGModel
# from mymol.models import UniMolModelDecoderTF
# from mymol.models import UniMolModelDecoderAR

from mymol.generation import load_dataset
# from mymol.generation import load_dataset_2d3d

from mymol.generation import GenLightningModule
from unicore.data import Dictionary
import logging

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from mymol.losses import MolConfGLoss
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
            self.generation_args = DictToObject(conf.get('generation_args', {}))



def main():
    seed = random.randint(0, 1000000)
    pl.seed_everything(seed)

    cfg = Cfg("run.yml")
    cfg.generation_args.seed = seed

    

    hparam_dict = {}
    for group, hparam in cfg.__dict__.items():
        hparam_dict.update(hparam.__dict__)
    hparam_dict['seed'] = seed


    dictionary = Dictionary.load('../dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    if cfg.generation_args.only_polar > 0:
        cfg.generation_args.remove_polar_hydrogen = True
    elif cfg.generation_args.only_polar < 0:
        cfg.generation_args.remove_polar_hydrogen = False
    else:
        cfg.generation_args.remove_hydrogen = True
        cfg.generation_args.remove_polar_hydrogen = True



    logger = TensorBoardLogger('tb_logs/generation', name=cfg.generation_args.gen_task_name)
    cfg.generation_args.log_path = f'logs/generation/{cfg.generation_args.gen_task_name}/version_{logger.version}'
    os.makedirs(cfg.generation_args.log_path, exist_ok=True)
    logging.basicConfig(filename=cfg.generation_args.log_path+'/generation.log', level=logging.INFO)

    my_model = UnimolConfGModel(cfg.generation_args, dictionary)
    logging.info('Loading model parameters %s...' % cfg.generation_args.model_path)


    try:
        pretrained_state_dict = torch.load(cfg.generation_args.model_path)['state_dict']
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

        # 加载状态字典
        my_model.load_state_dict(modified_pretrained_params, strict=False)
    except Exception as e:
        logging.error(f'Error when loading pretrain model: {e}')

    # for name, param in my_model.named_parameters():
    #     if "decoder_2dto3d" in name:
    #         param.requires_grad = False

     # ############### Lora ####################### #
    # if cfg.generation_args.task_name in classification_task:
    #     lora_task_type = 'classification'
    # else:
    #     lora_task_type = 'regression'

    # lora_config = LoraConfig(
    #     r=64,  # Low-rank size
    #     lora_alpha=128,  # LoRA scaling factor
    #     target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    #     # target_modules=["q_proj", "k_proj", "v_proj", "fc"],
    #     lora_dropout=0.1,  # Dropout during fine-tuning
    #     bias="none",
    #     task_type = lora_task_type
    # )

    # lora_model = get_peft_model(my_model, lora_config)

    # for name, param in lora_model.named_parameters():
    #     if "classification_heads" or "mlp_2d" or "gbf_proj" in name:
    #         param.requires_grad = True
    #     if name == 'base_model.model.classification_heads.bbbp.out_proj.lora_A.default.weight':
    #         param.requires_grad = False
    #     if name == 'base_model.model.classification_heads.bbbp.out_proj.lora_B.default.weight':
    #         param.requires_grad = False
    #     if "decoder_2dto3d" in name:
    #         param.requires_grad = False



    # for name, param in lora_model.named_parameters():
    #     if param.requires_grad:
    #         logging.info(f"Trainable parameter: {name}")
    # ############### Lora ####################### #

 

    generative_loss = MolConfGLoss(dictionary, cfg.generation_args)

    # Set training configuration
    if cfg.generation_args.train_with_2d and cfg.generation_args.train_with_3d:
        lmdb_data_train = load_dataset_2d3d(dictionary, split='train', args=cfg.generation_args)
        lmdb_data_valid = load_dataset_2d3d(dictionary, split='valid', args=cfg.generation_args)
        lmdb_data_test = load_dataset_2d3d(dictionary, split='test', args=cfg.generation_args)
     
    else:
        lmdb_data_train = load_dataset(dictionary, split='train', args=cfg.generation_args)
        lmdb_data_valid = load_dataset(dictionary, split='valid', args=cfg.generation_args)
        lmdb_data_test = load_dataset(dictionary, split='test', args=cfg.generation_args)
     

    save_path = f'tb_logs/generation/{cfg.generation_args.gen_task_name}/version_{logger.version}'
    lightning_module = GenLightningModule(my_model, generative_loss, save_path, lmdb_data_train, lmdb_data_valid, lmdb_data_test, dictionary=dictionary, args=cfg.generation_args)

    

    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        verbose=True,
        filename='best-checkpoint'
    )
    trainer = pl.Trainer(
        max_epochs=cfg.generation_args.epoch,
        accelerator='gpu',
        callbacks=[checkpoint_callback, lr_monitor],
        val_check_interval=cfg.generation_args.val_check_interval,
        logger=logger,
        # strategy="ddp"
        gpus=1,  # 使用单个GPU
        num_nodes=1,
        gradient_clip_val=1.0
    )
    
    
    trainer.fit(lightning_module)
    trainer.test()

if __name__ == '__main__':
    main()