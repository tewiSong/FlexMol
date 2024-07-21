import pytorch_lightning as pl
from torch.optim import Adam
import logging
import os
import os.path as osp
import sys
sys.path.append('/home/stw/plMyMol')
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

import math
from sklearn.metrics import mean_absolute_error


import torch.optim.lr_scheduler as lr_scheduler

class WarmUpCoolDownScheduler(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warm_up_steps, cool_down_rate, last_epoch=-1):
        self.warm_up_steps = warm_up_steps
        self.cool_down_rate = cool_down_rate
        super(WarmUpCoolDownScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warm_up_steps:
            return [base_lr * (self.last_epoch + 1) / self.warm_up_steps for base_lr in self.base_lrs]
        else:
            return [base_lr * (self.cool_down_rate ** (self.last_epoch - self.warm_up_steps)) for base_lr in self.base_lrs]

class MyLightningModule(pl.LightningModule):
    def __init__(self, model, loss_fn, train_dataset, val_dataset, lr=1e-3, batch_size=32, dictionary=None, warm_up_steps=10000, cool_down_rate=1.4):
        super(MyLightningModule, self).__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.lr = lr
        self.batch_size = batch_size
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.dictionary = dictionary
        self.warm_up_steps = warm_up_steps
        self.cool_down_rate = cool_down_rate

    def forward(self, classification_heads, **x):
        return self.model(**x['net_input'], classification_heads=classification_heads)

    def training_step(self, batch, batch_idx, classification_heads):
        # outputs = self(**batch, masked_tokens)
        outputs = self(classification_heads=classification_heads, **batch)
        loss = self.loss_fn.compute_loss(batch, net_output=outputs)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx, classification_heads):
        outputs = self(classification_heads=classification_heads, **batch)
        val_loss = self.loss_fn.compute_loss(batch, net_output=outputs)
        self.log('val_loss', val_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

    def training_epoch_end(self, outputs):
        self.reduce_metrics(outputs, split="train")

    def validation_epoch_end(self, outputs):
        self.reduce_metrics(outputs, split="valid")

    def reduce_metrics(self, logging_outputs, split="valid"):
        # Aggregate logging outputs from data parallel training
        loss_sum = sum(log.get("loss", 0).item() for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        loss_avg = loss_sum / sample_size / math.log(2)
        self.log(f'{split}_loss', loss_avg, prog_bar=True)

        if "valid" in split or "test" in split:
            y_true = torch.cat([log.get("target") for log in logging_outputs], dim=0)
            y_pred = torch.cat([log.get("predict") for log in logging_outputs], dim=0)
            
            y_true = y_true.view(-1, self.conf_size, self.num_task).cpu().numpy().mean(axis=1)
            y_pred = y_pred.view(-1, self.conf_size, self.num_task).cpu().numpy().mean(axis=1)
            
            agg_mae = mean_absolute_error(y_true, y_pred, multioutput='raw_values').mean()
            self.log(f'{split}_agg_mae', agg_mae, prog_bar=True)

    def configure_optimizers(self):
        # return Adam(self.parameters(), lr=self.lr)
        optimizer = Adam(filter(lambda p: p.requires_grad, self.model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=self.lr,
                      max_grad_norm=1.0)
        scheduler = WarmUpCoolDownScheduler(optimizer, warm_up_steps=self.warm_up_steps, cool_down_rate=self.cool_down_rate)
        return [optimizer], [scheduler]
        
    def train_dataloader(self):
        dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        return dataloader

    def val_dataloader(self):
        dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        return dataloader
    

