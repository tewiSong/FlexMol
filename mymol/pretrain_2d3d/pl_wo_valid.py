import pytorch_lightning as pl
from torch.optim import AdamW
from torch.utils.data import DataLoader
from mymol.data import collate_2d3d_fn
import torch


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


class MyLightningWOValidModule(pl.LightningModule):
    def __init__(self, model, loss_fn, train_dataset, dictionary, args):
        super(MyLightningWOValidModule, self).__init__()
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
        self.loss_restruct = args.rec_loss
        self.loss_cs = args.cs_loss
        self.power = args.power
        
        # Calculate max_iters later to avoid calling train_dataloader() in __init__
        self.max_iters = None

    def cosine_weight(self, step, total_steps):
        # Cosine function from pi to 2pi
        return 0.5 * (1 + torch.cos(torch.tensor(step / total_steps * torch.pi)))


    def forward(self, masked_tokens, **x):
        
        return self.model(**x['net_input'], encoder_masked_tokens=masked_tokens)

    def _move_batch_to_device(self, batch, device):
        """Recursively move nested dictionary batch to device"""
        def _move(obj, dev):
            if isinstance(obj, torch.Tensor):
                # Use synchronous transfer to ensure tensor is on device before use
                return obj.to(dev)
            elif isinstance(obj, dict):
                return {k: _move(v, dev) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return type(obj)(_move(item, dev) for item in obj)
            else:
                return obj
        result = _move(batch, device)
        return result

    def training_step(self, batch, batch_idx):
        # Move batch to device (necessary for DDP mode where transfer_batch_to_device may not work)
        device = next(self.model.parameters()).device
        batch = self._move_batch_to_device(batch, device)
        
        # Verify all tensors are on the correct device (debug check)
        def _check_device(obj, dev, path=""):
            if isinstance(obj, torch.Tensor):
                if obj.device != dev:
                    raise RuntimeError(f"Tensor at {path} is on {obj.device}, expected {dev}")
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    _check_device(v, dev, f"{path}.{k}" if path else k)
            elif isinstance(obj, (list, tuple)):
                for i, item in enumerate(obj):
                    _check_device(item, dev, f"{path}[{i}]" if path else f"[{i}]")
        
        # Only check in debug mode to avoid performance impact
        # _check_device(batch, device)
        
        masked_tokens = batch['target']["tokens_target"].ne(self.dictionary.pad())
        # outputs = self(**batch, masked_tokens)
        if masked_tokens is None:
            print(batch['target']["tokens_target"])
        outputs = self(masked_tokens=masked_tokens, **batch)

        weight_loss_rcst = self.loss_restruct


        loss, other_signal, logging_output = self.loss_fn(outputs, batch, masked_tokens, weight_loss_rcst)


        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('reconstruction_loss', logging_output['reconstruction_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('cs_loss', logging_output['cs_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('stp_loss_smooth_l1', logging_output['masked_stp_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('node_feat_loss', logging_output['node_feat_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        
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

        scheduler = PolynomialDecayLR(
            optimizer, 
            max_iters=self.max_iters, 
            end_learning_rate=0.0000001, 
            power=self.power
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]
        
    def train_dataloader(self):
        dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=lambda batch: collate_2d3d_fn(batch, self.dictionary))
        return dataloader

    

