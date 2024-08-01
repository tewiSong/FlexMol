import pytorch_lightning as pl
from torch.optim import Adam
import sys
sys.path.append('/home/stw/plMyMol/')
from torch.utils.data import DataLoader
from mymol.finetune import collate_fn

import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler

import torch

def merge_lists_by_key(log_list):
    # 初始化一个空的合并后的列表
    merged_list = []

    # 使用 zip 并行迭代 log_list 中的所有列表
    for items in zip(*log_list):
        # 创建一个新的字典来存储合并后的结果
        merged_dict = {}
        for d in items:
            for key, value in d.items():
                if key not in merged_dict:
                    if isinstance(value, torch.Tensor):
                        merged_dict[key] = value
                    elif isinstance(value, list):
                        merged_dict[key] = value[:]
                    elif isinstance(value, int):
                        merged_dict[key] = value
                    else:
                        merged_dict[key] = [value]
                else:
                    if isinstance(value, torch.Tensor):
                        merged_dict[key] = torch.cat((merged_dict[key], value), dim=0)
                    elif isinstance(value, list):
                        merged_dict[key].extend(value)
                    elif isinstance(value, int):
                        # 对于整数类型，假设我们希望累加它们
                        merged_dict[key] += value
                    else:
                        merged_dict[key].append(value)
        # 将合并后的字典添加到最终的列表中
        merged_list.append(merged_dict)

    return merged_list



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
        self.batch_size = args.batch_size
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.dictionary = dictionary
        self.task_name = task_name
        self.epochs = args.epoch

        self.loss_list_valid = []
        self.loss_list_test = []

    def train_dataloader(self):
        dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        return dataloader

    def val_dataloader(self):
        dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        return dataloader
    
    def test_dataloader(self):
        dataloader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=lambda batch: collate_fn(batch, self.dictionary))
        return dataloader

    def forward(self, classification_head_name, **x):
        return self.model(**x['net_input'], classification_head_name=classification_head_name)

    def training_step(self, batch, batch_idx):
        outputs = self(**batch, classification_head_name=self.task_name)
        # loss, sample_size, logging_output = self.loss_fn(output=outputs[0], sample=batch, is_training=True)

        loss = self.loss_fn.compute_loss(net_output=outputs[0], sample=batch, reduce=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if not self.trainer.is_global_zero:
            return
        num_val_steps = self.trainer.num_val_batches[0]
        outputs_valid = self.model(**batch['net_input'], classification_head_name=self.task_name)
        loss, sample_size, logging_output = self.loss_fn(output=outputs_valid[0], sample=batch, is_training=False)
        eval_loss = self.loss_fn.compute_loss(sample=batch, net_output=outputs_valid[0])
        self.log('val_loss', eval_loss)
        return logging_output

    def test_step(self, batch, batch_idx):
        if not self.trainer.is_global_zero:
            return
        num_val_steps = self.trainer.num_val_batches[0]
        outputs_test = self.model(**batch['net_input'], classification_head_name=self.task_name)
        loss, sample_size, logging_output = self.loss_fn(output=outputs_test[0], sample=batch, is_training=False)
        eval_loss = self.loss_fn.compute_loss(sample=batch, net_output=outputs_test[0])
        self.log('test_loss', eval_loss)
        return logging_output

    def configure_optimizers(self):
        train_loader = self.train_dataloader()
        num_batches = len(train_loader)
        max_iters = num_batches * self.epochs
        optimizer = Adam(filter(lambda p: p.requires_grad, self.model.parameters()), 
                      betas=(0.9, 0.99), 
                      eps=1e-6,
                      weight_decay=0.0001,
                      lr=self.lr)
        scheduler = PolynomialDecayLR(
            optimizer, 
            max_iters=max_iters, 
            end_learning_rate=0.000001, 
            power=2.0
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
        self.log('val_res', result, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return result

    def test_epoch_end(self, outputs):
        if not self.trainer.is_global_zero:
            return
        if self.trainer.sanity_checking:
            return
        # all_outputs = self.all_gather(outputs)
        loss_list = outputs
        result = self.loss_fn.reduce_metrics(loss_list, 'test', 11)
        self.log('test_res', result, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return result