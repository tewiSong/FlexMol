import pytorch_lightning as pl
from torch.optim import AdamW
from torch.utils.data import DataLoader
from mymol.finetune import collate_fn
from .load_data_2d import collate_fn_2d
from .load_data_finetune_2d3d import collate_fn_2d3d
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler
import torch
import logging
# from mymol.finetune.pl_finetune import task_metainfo  # 导入 task_metainfo 字典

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

class FinetuneLightningModule(pl.LightningModule):
    def __init__(self, model, loss_fn, train_dataset, val_dataset, test_dataset, dictionary, task_name, args):
        super(FinetuneLightningModule, self).__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.lr = args.learning_rate
        self.power = args.power
        self.batch_size = args.batch_size
        self.train_dataset = train_dataset
        self.num_workers = args.num_workers
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.dictionary = dictionary
        self.task_name = task_name
        self.epochs = args.epoch
        self.train_with_2d = args.train_with_2d
        self.train_with_3d = args.train_with_3d

        self.loss_list_valid = []
        self.loss_list_test = []

    def train_dataloader(self):
        if self.train_with_2d and self.train_with_3d:
            dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn_2d3d(batch, self.dictionary))
        elif self.train_with_3d:
            dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        else:
             dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn_2d(batch, self.dictionary))
       
        return dataloader

    def val_dataloader(self):
        if self.train_with_2d and self.train_with_3d:
            dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn_2d3d(batch, self.dictionary))
        elif self.train_with_3d:
            dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        else:
             dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn_2d(batch, self.dictionary))
       
        return dataloader
    
    def test_dataloader(self):
        if self.train_with_2d and self.train_with_3d:
            dataloader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn_2d3d(batch, self.dictionary))
        elif self.train_with_3d:
            dataloader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        else:
             dataloader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda batch: collate_fn_2d(batch, self.dictionary))
       
        return dataloader

    def forward(self, classification_head_name, **x):
        return self.model(**x['net_input'], classification_head_name=classification_head_name)

    def training_step(self, batch, batch_idx):
        outputs = self(**batch, classification_head_name=self.task_name)
        loss, sample_size, logging_output = self.loss_fn(output=outputs[0], sample=batch, is_training=True)

        # loss, sample_size, logging_output = self.loss_fn(net_output=outputs[0], sample=batch, reduce=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if not self.trainer.is_global_zero:
            return
        num_val_steps = self.trainer.num_val_batches[0]
        outputs_valid = self.model(**batch['net_input'], classification_head_name=self.task_name)
        loss, sample_size, logging_output = self.loss_fn(output=outputs_valid[0], sample=batch, is_training=False)
        # eval_loss = self.loss_fn.compute_loss(sample=batch, net_output=outputs_valid[0])
        self.log('val_loss', loss)
        return logging_output

    def test_step(self, batch, batch_idx):
        if not self.trainer.is_global_zero:
            return
        num_val_steps = self.trainer.num_val_batches[0]
        outputs_test = self.model(**batch['net_input'], classification_head_name=self.task_name)
        loss, sample_size, logging_output = self.loss_fn(output=outputs_test[0], sample=batch, is_training=False)
        # eval_loss = self.loss_fn.compute_loss(sample=batch, net_output=outputs_test[0])
        self.log('test_loss', loss)
        return logging_output

    def configure_optimizers(self):
        train_loader = self.train_dataloader()
        num_batches = len(train_loader)
        max_iters = num_batches * self.epochs
        optimizer = AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=self.lr)
        scheduler = PolynomialDecayLR(
            optimizer, 
            max_iters=max_iters, 
            end_learning_rate=0.0000001, 
            power=self.power
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]

    def validation_epoch_end(self, outputs):
        if not self.trainer.is_global_zero:
            return
        if self.trainer.sanity_checking:
            return
        # all_outputs = self.all_gather(outputs)
        loss_list_valid = outputs
        result = self.loss_fn.reduce_metrics(loss_list_valid, 'valid', 11)
        # self.log('val_res', result, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # print(result[0])
        self.log('val_res', result[0], on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # self.log('val_res', result[1], on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # self.log('val_res', result[2], on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # self.log('val_res', result, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return result

    def test_epoch_end(self, outputs):
        if not self.trainer.is_global_zero:
            return
        if self.trainer.sanity_checking:
            return
        # all_outputs = self.all_gather(outputs)
        loss_list = outputs
        result = self.loss_fn.reduce_metrics(loss_list, 'test', 11)

        # 获取当前任务的 target_name
        # target_names = ["mu", "homo", "lumo"]

        # 输出每个目标的 MAE
        # for i, target_name in enumerate(target_names):
        #     mae = result[i]
        #     logging.info(f"Target {target_name} MAE: {mae:.4f}")
        #     print(f"Target {target_name} MAE: {mae:.4f}")
        for res in result:
            print(res)
        # self.log('test_res', result, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # self.log('test_res', result[0], on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # self.log('test_res', result[1], on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # self.log('test_res', result[2], on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return result