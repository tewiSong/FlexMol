import pytorch_lightning as pl
from torch.optim import AdamW
from torch.utils.data import DataLoader
from .load_data_finetune import collate_fn
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler
import torch
import logging
# from flexmol.finetune.pl_finetune import task_metainfo  # 导入 task_metainfo 字典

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
        self.train_with_2d = getattr(args, 'train_with_2d', False)
        self.train_with_3d = getattr(args, 'train_with_3d', True)

        self.loss_list_valid = []
        self.loss_list_test = []

    def train_dataloader(self):
        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=lambda batch: collate_fn(batch, self.dictionary),
        )
       
        return dataloader

    def val_dataloader(self):
        dataloader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=lambda batch: collate_fn(batch, self.dictionary),
        )
       
        return dataloader
    
    def test_dataloader(self):
        dataloader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=lambda batch: collate_fn(batch, self.dictionary),
        )
        
        return dataloader

    def forward(self, classification_head_name, **x):
        return self.model(**x['net_input'], classification_head_name=classification_head_name)

    def training_step(self, batch, batch_idx):
        outputs = self(**batch, classification_head_name=self.task_name)
        
        # Handle both tuple (original model) and dict (some wrappers) outputs
        if isinstance(outputs, (list, tuple)):
            preds = outputs[0]
        elif isinstance(outputs, dict):
            preds = outputs.get(self.task_name, list(outputs.values())[0])
        else:
            preds = outputs

        loss, sample_size, logging_output = self.loss_fn(output=preds, sample=batch, is_training=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def on_validation_epoch_start(self):
        self.loss_list_valid = []

    def validation_step(self, batch, batch_idx):
        outputs_valid = self.model(**batch['net_input'], classification_head_name=self.task_name)
        
        if isinstance(outputs_valid, (list, tuple)):
            preds = outputs_valid[0]
        elif isinstance(outputs_valid, dict):
            preds = outputs_valid.get(self.task_name, list(outputs_valid.values())[0])
        else:
            preds = outputs_valid

        loss, sample_size, logging_output = self.loss_fn(output=preds, sample=batch, is_training=False)
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        if self.trainer.is_global_zero:
            self.loss_list_valid.append(logging_output)
        return None

    def on_test_epoch_start(self):
        self.loss_list_test = []

    def test_step(self, batch, batch_idx):
        outputs_test = self.model(**batch['net_input'], classification_head_name=self.task_name)
        
        if isinstance(outputs_test, (list, tuple)):
            preds = outputs_test[0]
        elif isinstance(outputs_test, dict):
            preds = outputs_test.get(self.task_name, list(outputs_test.values())[0])
        else:
            preds = outputs_test

        loss, sample_size, logging_output = self.loss_fn(output=preds, sample=batch, is_training=False)
        self.log('test_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        if self.trainer.is_global_zero:
            self.loss_list_test.append(logging_output)
        return None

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

    def on_validation_epoch_end(self):
        if not self.trainer.is_global_zero or self.trainer.sanity_checking:
            return
        result = self.loss_fn.reduce_metrics(self.loss_list_valid, 'valid', 11)
        # If regression returns per-target metrics (list), log each with target name
        def _get_target_names(task):
            mapping = {
                'qm7dft': ['u0_atom'],
                'qm8dft': [
                    'E1-CC2','E2-CC2','f1-CC2','f2-CC2',
                    'E1-PBE0','E2-PBE0','f1-PBE0','f2-PBE0',
                    'E1-CAM','E2-CAM','f1-CAM','f2-CAM'
                ],
                'qm9dft': ['mu','alpha','homo','lumo','gap','r2','zpve','U0'],
                'esol': ['logSolubility'],
                'freesolv': ['freesolv'],
                'lipo': ['lipo'],
            }
            return mapping.get(task, [])
        if isinstance(result, (list, tuple)):
            names = _get_target_names(self.task_name)
            for i, val in enumerate(result):
                name = names[i] if i < len(names) else f't{i}'
                self.log(f'val_mae_{name}', float(val), on_step=False, on_epoch=True, prog_bar=True, logger=True)
            # also log mean for quick glance
            try:
                mean_mae = sum(float(v) for v in result) / max(1, len(result))
                self.log('val_mae_mean', float(mean_mae), on_step=False, on_epoch=True, prog_bar=True, logger=True)
            except Exception:
                pass
        else:
            # Fallback single metric (e.g., RMSE or AUC)
            self.log('val_res', float(result), on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return result

    def on_test_epoch_end(self):
        if not self.trainer.is_global_zero or self.trainer.sanity_checking:
            return
        result = self.loss_fn.reduce_metrics(self.loss_list_test, 'test', 11)
        def _get_target_names(task):
            mapping = {
                'qm7dft': ['u0_atom'],
                'qm8dft': [
                    'E1-CC2','E2-CC2','f1-CC2','f2-CC2',
                    'E1-PBE0','E2-PBE0','f1-PBE0','f2-PBE0',
                    'E1-CAM','E2-CAM','f1-CAM','f2-CAM'
                ],
                'qm9dft': ['mu','alpha','homo','lumo','gap','r2','zpve','U0'],
                'esol': ['logSolubility'],
                'freesolv': ['freesolv'],
                'lipo': ['lipo'],
            }
            return mapping.get(task, [])
        if isinstance(result, (list, tuple)):
            names = _get_target_names(self.task_name)
            for i, val in enumerate(result):
                name = names[i] if i < len(names) else f't{i}'
                self.log(f'test_mae_{name}', float(val), on_step=False, on_epoch=True, prog_bar=True, logger=True)
            # also log mean for quick glance
            try:
                mean_mae = sum(float(v) for v in result) / max(1, len(result))
                self.log('test_mae_mean', float(mean_mae), on_step=False, on_epoch=True, prog_bar=True, logger=True)
            except Exception:
                pass
        else:
            self.log('test_res', float(result), on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return result
