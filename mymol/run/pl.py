import pytorch_lightning as pl
from torch.optim import Adam


from torch.utils.data import DataLoader

from mymol.run import collate_unimol2d3d_fn, Cfg
from unicore.data import Dictionary



import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler

dictionary = Dictionary.load('../dataset/unimol_pretrain/dict.txt')
mask_idx = dictionary.add_symbol("[MASK]", is_special=True)

def collate_fn_wrapper(batch):
        return collate_unimol2d3d_fn(batch, dictionary)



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

class MyLightningModule2d3d(pl.LightningModule):
    def __init__(self, model, loss_fn, train_dataset, val_dataset,  dictionary, args):
        super(MyLightningModule2d3d, self).__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.lr = args.lr
        self.batch_size = args.batch_size
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.dictionary = dictionary
        self.epochs = args.epoch
        self.num_workers = args.num_workers
        self.loss_restruct = args.rec_loss
        self.power = args.power
        self.num_batches = len(self.train_dataloader())
        self.max_iters = self.num_batches * self.epochs


    def forward(self, masked_tokens, **x):
        return self.model(**x['net_input'], encoder_masked_tokens=masked_tokens)

    def training_step(self, batch, batch_idx):
        masked_tokens = batch['target']["tokens_target"].ne(self.dictionary.pad())
        # outputs = self(**batch, masked_tokens)
        outputs = self(masked_tokens=masked_tokens, **batch)
        weight_loss_restruct = 1.0
        loss, other_signal, logging_output = self.loss_fn(outputs, batch, masked_tokens, weight_loss_restruct)
        # self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('reconstruction_loss', logging_output['reconstruction_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('cs_loss', logging_output['cs_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('stp_loss', logging_output['masked_stp_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('node_feat_loss', logging_output['node_feat_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        masked_tokens = batch['target']["tokens_target"].ne(self.dictionary.pad())
        outputs = self(masked_tokens=masked_tokens, **batch)
        weight_loss_restruct = 1.0
        val_loss, other_signal, logging_output = self.loss_fn(outputs, batch, masked_tokens, weight_loss_restruct)
        self.log('val_loss', val_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

    

    def configure_optimizers(self):
        # return Adam(self.parameters(), lr=self.lr)
        optimizer = Adam(filter(lambda p: p.requires_grad, self.model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=self.lr)
        # scheduler = WarmUpCoolDownScheduler(optimizer, warm_up_steps=self.warm_up_steps, cool_down_rate=self.cool_down_rate)
        # return [optimizer], [scheduler]
        scheduler = PolynomialDecayLR(
            optimizer, 
            max_iters=self.max_iters, 
            end_learning_rate=0.0000001, 
            power=self.power
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]

        
    def train_dataloader(self):
        # dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_unimol2d3d_fn(batch, self.dictionary))
        dataloader = DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=self.num_workers, 
            collate_fn=collate_fn_wrapper,
            pin_memory=False
        )
        return dataloader

    def val_dataloader(self):
        # dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_unimol2d3d_fn(batch, self.dictionary))
        dataloader = DataLoader(
            self.val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=self.num_workers, 
            collate_fn=collate_fn_wrapper,
            pin_memory=False
        )
        return dataloader
    

