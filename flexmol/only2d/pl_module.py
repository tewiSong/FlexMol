import pytorch_lightning as pl
from torch.optim import AdamW
from torch.utils.data import DataLoader
from flexmol.data import collate_2d_fn
import torch
from flexmol.data.flexmol_datasets import Dictionary


import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler

def collate_fn_wrapper(batch, dictionary):
        return collate_2d_fn(batch, dictionary)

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

# class WarmUpCoolDownScheduler(lr_scheduler._LRScheduler):
#     def __init__(self, optimizer, warm_up_steps, cool_down_rate, last_epoch=-1):
#         self.warm_up_steps = warm_up_steps
#         self.cool_down_rate = cool_down_rate
#         super(WarmUpCoolDownScheduler, self).__init__(optimizer, last_epoch)

#     def get_lr(self):
#         if self.last_epoch < self.warm_up_steps:
#             return [base_lr * (self.last_epoch + 1) / self.warm_up_steps for base_lr in self.base_lrs]
#         else:
#             return [base_lr * (self.cool_down_rate ** (self.last_epoch - self.warm_up_steps)) for base_lr in self.base_lrs]

class LightningModule2D(pl.LightningModule):
    def __init__(self, model, loss_fn, train_dataset, dictionary, args):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.lr = args.lr
        self.batch_size = args.batch_size
        self.train_dataset = train_dataset
        self.dictionary = dictionary
        self.warm_up_steps = args.warm_up_steps
        # self.cool_down_rate = args.cool_down_rate
        self.epochs = args.epoch
        self.num_workers = args.num_workers
        self.loss_restruct = 1
        self.loss_cs = 1
        self.power = args.power
        
        # Calculate max_iters later to avoid calling train_dataloader() in __init__
        self.max_iters = None

    def cosine_weight(self, step, total_steps):
        # Cosine function from pi to 2pi
        return 0.5 * (1 + torch.cos(torch.tensor(step / total_steps * torch.pi)))


    def forward(self, masked_tokens, **x):
        
        return self.model(**x['net_input'], encoder_masked_tokens=masked_tokens)

    def training_step(self, batch, batch_idx):
        masked_tokens = batch['target']["tokens_target"].ne(self.dictionary.pad())
        # outputs = self(**batch, masked_tokens)
        if masked_tokens is None:
            print(batch['target']["tokens_target"])
        outputs = self(masked_tokens=masked_tokens, **batch)

        # 

        # weight_loss_rcst = self.cosine_weight(self.global_step, self.max_iters) * self.loss_restruct
        weight_loss_rcst = self.loss_restruct


        loss, other_signal, logging_output = self.loss_fn(outputs, batch, masked_tokens, weight_loss_rcst)

        # freeze 2d part
        # current_step = self.current_epoch * len(self.train_dataloader()) + batch_idx

        # if self.current_epoch >= 8:  
        #     for param in self.model.encoder_2d.parameters():
        #         param.requires_grad = False
        #         param.requires_grad = False

        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('stp_loss', logging_output['masked_stp_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        
        return loss


    def configure_optimizers(self):
        # return Adam(self.parameters(), lr=self.lr)
        
        optimizer = AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=self.lr)
        
        if self.max_iters is None:
            num_batches = len(self.train_dataloader())
            self.max_iters = num_batches * self.epochs
            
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
        # dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_with2d_fn(batch, self.dictionary))
        dataloader = DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=self.num_workers, 
            collate_fn=lambda batch: collate_fn_wrapper(batch, self.dictionary),
            pin_memory=False
        )
        return dataloader

    

