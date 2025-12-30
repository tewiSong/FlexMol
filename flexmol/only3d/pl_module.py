import pytorch_lightning as pl
from torch.optim import AdamW


from torch.utils.data import DataLoader

from flexmol.data import load_3d_dataset, collate_2d3d_fn



import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler

class PolynomialDecayLR(_LRScheduler):
    def __init__(self, optimizer, max_iters, end_learning_rate=0.0, power=1.0, last_epoch=-1):
        self.max_iters = max_iters
        self.end_learning_rate = end_learning_rate
        self.power = power
        super(PolynomialDecayLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch > self.max_iters:
            return [self.end_learning_rate for _ in self.base_lrs]
        
        decay = (1 - self.last_epoch / self.max_iters) ** self.power
        return [(base_lr - self.end_learning_rate) * decay + self.end_learning_rate for base_lr in self.base_lrs]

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

class LightningModule3D(pl.LightningModule):
    def __init__(self, model, loss_fn, train_dataset, val_dataset, dictionary, args):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.lr = args.lr
        self.batch_size = args.batch_size
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.dictionary = dictionary
        # self.warm_up_steps = warm_up_steps
        # self.cool_down_rate = cool_down_rate
        self.epochs = args.epoch
        self.num_workers = args.num_workers
        # self.loss_restruct = args.rec_loss
        # self.loss_cs = args.cs_loss
        self.power = args.power
        self.end_learning_rate = 0.0000000001
        
        # We will set these during the first call to configure_optimizers 
        # to avoid calling train_dataloader() in __init__
        self.max_iters = None 

    def forward(self, masked_tokens, **x):
        return self.model(**x['net_input'], encoder_masked_tokens=masked_tokens)

    def on_train_epoch_start(self):
        # Update epoch in all wrapped datasets to clear caches and update seeds
        if hasattr(self.train_dataset, 'set_epoch'):
            self.train_dataset.set_epoch(self.current_epoch)
        if hasattr(self.val_dataset, 'set_epoch'):
            self.val_dataset.set_epoch(self.current_epoch)

    def training_step(self, batch, batch_idx):
        masked_tokens = batch['target']["tokens_target"].ne(self.dictionary.pad())
        # outputs = self(**batch, masked_tokens)
        outputs = self(masked_tokens=masked_tokens, **batch)
        loss, other_signal, logging_output = self.loss_fn(outputs, batch, masked_tokens)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('masked_dist_loss', logging_output['masked_dist_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('masked_coord_loss', logging_output['masked_coord_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        masked_tokens = batch['target']["tokens_target"].ne(self.dictionary.pad())
        outputs = self(masked_tokens=masked_tokens, **batch)
        val_loss, other_signal, logging_output = self.loss_fn(outputs, batch, masked_tokens)
        self.log('val_loss', val_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

    def configure_optimizers(self):
        # return Adam(self.parameters(), lr=self.lr)
        optimizer = AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=self.lr)
        
        if self.max_iters is None:
            # Calculate max_iters here instead of __init__
            num_batches = len(self.train_dataloader())
            self.max_iters = num_batches * self.epochs
            
        # scheduler = WarmUpCoolDownScheduler(optimizer, warm_up_steps=self.warm_up_steps, cool_down_rate=self.cool_down_rate)
        # return [optimizer], [scheduler]
        scheduler = PolynomialDecayLR(
            optimizer, 
            max_iters=self.max_iters, 
            end_learning_rate=self.end_learning_rate, 
            power=self.power
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]

        
    def train_dataloader(self):
        dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda batch: collate_2d3d_fn(batch, self.dictionary))
        return dataloader

    def val_dataloader(self):
        dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, collate_fn=lambda batch: collate_2d3d_fn(batch, self.dictionary))
        return dataloader
    