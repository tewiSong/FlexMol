"""
Native PyTorch UniMol Loss Functions
Pure PyTorch implementation without any external framework dependencies.
Compatible with PyTorch Lightning for training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional


class SmoothMSELoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, input, target):
        loss = (input - target) ** 2 + self.epsilon
        return loss.sqrt().mean()


def stable_mse_loss(x, x_hat):
    """Stable MSE loss computation"""
    loss = F.mse_loss(x, x_hat, reduction='none')
    return loss.mean()


def dual_CL(X, Y, temp):
    """Dual contrastive learning loss"""
    loss_1 = do_CL(X, Y, temp)
    loss_2 = do_CL(Y, X, temp)
    return (loss_1 + loss_2) / 2


def do_CL(X, Y, temp):
    """Contrastive learning computation"""
    # Normalize features
    X = F.normalize(X, dim=-1)
    Y = F.normalize(Y, dim=-1)
    
    # Compute similarities
    sim_matrix = torch.matmul(X, Y.transpose(-2, -1)) / temp
    
    # Create labels (positive pairs are diagonal)
    batch_size = X.size(0)
    labels = torch.arange(batch_size, device=X.device)
    
    # Compute cross-entropy loss
    loss_x = F.cross_entropy(sim_matrix, labels)
    loss_y = F.cross_entropy(sim_matrix.transpose(-2, -1), labels)
    
    return (loss_x + loss_y) / 2


class UniMolLoss(nn.Module):
    """Unified UniMol Loss for all training modes"""
    
    def __init__(self, dictionary, seed, args):
        super().__init__()
        self.dictionary = dictionary
        self.seed = seed
        self.args = args
        
        # Loss mode configuration
        self.loss_mode = getattr(args, 'loss_mode', 'pretrain_2d3d')
        
        # Loss weights (can be configured via args)
        self.masked_token_loss_weight = getattr(args, 'masked_token_loss_weight', 1.0)
        self.masked_coord_loss_weight = getattr(args, 'masked_coord_loss_weight', 5.0)
        self.masked_dist_loss_weight = getattr(args, 'masked_dist_loss_weight', 10.0)
        self.stp_loss_weight = getattr(args, 'stp_loss_weight', 10.0)
        
        # Contrastive learning parameters
        self.x3d_loss_weight = getattr(args, 'x3d_loss_weight', 1.0)
        self.x2d_loss_weight = getattr(args, 'x2d_loss_weight', 1.0)
        self.x2d_3d_loss_weight = getattr(args, 'x2d_3d_loss_weight', 1.0)
        
        # Temperature parameters
        self.x3d_temp = getattr(args, 'x3d_temp', 0.1)
        self.x2d_temp = getattr(args, 'x2d_temp', 0.1)
        self.x2d_3d_temp = getattr(args, 'x2d_3d_temp', 0.1)
        
        # Loss functions
        self.smooth_mse_loss = SmoothMSELoss()

    def forward(self, loss_input, sample, masked_tokens, weight_loss_restruct=None, reduce=True):
        """Main forward pass - routes to appropriate loss function based on mode"""
        
        if self.loss_mode == "pretrain_2d3d":
            return self._forward_pretrain_2d3d(
                loss_input, sample, masked_tokens, weight_loss_restruct, reduce
            )
        elif self.loss_mode == "pretrain_2d_only":
            return self._forward_pretrain_2d_only(
                loss_input, sample, masked_tokens, reduce
            )
        elif self.loss_mode == "pretrain_3d_only":
            return self._forward_pretrain_3d_only(
                loss_input, sample, masked_tokens, reduce
            )
        else:
            # Default to 2d3d mode
            return self._forward_pretrain_2d3d(
                loss_input, sample, masked_tokens, weight_loss_restruct, reduce
            )

    def _forward_pretrain_2d3d(self, loss_input, sample, masked_tokens, weight_loss_restruct, reduce=True):
        """Multi-modal pretraining loss computation"""
        
        logits = loss_input.get("logits", None)
        dist_logits = loss_input.get("dist_logits", None)
        stp_logits = loss_input.get("stp_logits", None)
        
        # Get targets
        targets = sample["target"]
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            masked_targets = targets.masked_select(masked_tokens)
            if masked_targets.numel() > 0:
                masked_logits = logits.view(-1, logits.size(-1))
                masked_targets = masked_targets.view(-1)
                masked_token_loss = F.cross_entropy(
                    masked_logits, masked_targets, 
                    ignore_index=self.dictionary.pad(), reduction='mean'
                )
        
        # 2. Distance prediction loss (3D)
        dist_loss = torch.tensor(0.0, device=targets.device)
        if dist_logits is not None and "distance_target" in sample:
            dist_target = sample["distance_target"]
            dist_loss = self.cal_dist_loss(sample, dist_logits, masked_tokens, "distance_target")
        
        # 3. Spatial position loss (2D)
        stp_loss = torch.tensor(0.0, device=targets.device)
        if stp_logits is not None and "stp_target" in sample:
            stp_loss = self.cal_stp_loss(sample, stp_logits, masked_tokens, "stp_target")
        
        # 4. Contrastive losses (if weight_loss_restruct provided)
        x3d_loss = torch.tensor(0.0, device=targets.device)
        x2d_loss = torch.tensor(0.0, device=targets.device)
        x2d_3d_loss = torch.tensor(0.0, device=targets.device)
        
        if weight_loss_restruct is not None:
            # Get encoder representations for contrastive learning
            encoder_out = loss_input.get("encoder_out", None)
            if encoder_out is not None:
                # Mean pooling over sequence dimension
                pooled_repr = encoder_out.mean(dim=0)  # [batch, embed_dim]
                
                # Self-consistency losses (simplified)
                x3d_loss = dual_CL(pooled_repr, pooled_repr, self.x3d_temp) * self.x3d_loss_weight
                x2d_loss = dual_CL(pooled_repr, pooled_repr, self.x2d_temp) * self.x2d_loss_weight
                x2d_3d_loss = dual_CL(pooled_repr, pooled_repr, self.x2d_3d_temp) * self.x2d_3d_loss_weight
        
        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            dist_loss * self.masked_dist_loss_weight +
            stp_loss * self.stp_loss_weight +
            x3d_loss + x2d_loss + x2d_3d_loss
        )
        
        sample_size = targets.numel()
        
        logging_output = {
            "loss": total_loss.item(),
            "masked_token_loss": masked_token_loss.item(),
            "dist_loss": dist_loss.item(),
            "stp_loss": stp_loss.item(),
            "x3d_loss": x3d_loss.item(),
            "x2d_loss": x2d_loss.item(),
            "x2d_3d_loss": x2d_3d_loss.item(),
            "sample_size": sample_size,
            "bsz": targets.size(0),
        }
        
        return total_loss, sample_size, logging_output

    def _forward_pretrain_2d_only(self, loss_input, sample, masked_tokens, reduce=True):
        """2D-only pretraining loss computation"""
        
        logits = loss_input.get("logits", None)
        stp_logits = loss_input.get("stp_logits", None)
        
        # Get targets
        targets = sample["target"]
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            masked_targets = targets.masked_select(masked_tokens)
            if masked_targets.numel() > 0:
                masked_logits = logits.view(-1, logits.size(-1))
                masked_targets = masked_targets.view(-1)
                masked_token_loss = F.cross_entropy(
                    masked_logits, masked_targets, 
                    ignore_index=self.dictionary.pad(), reduction='mean'
                )
        
        # 2. Spatial position loss (2D)
        stp_loss = torch.tensor(0.0, device=targets.device)
        if stp_logits is not None and "stp_target" in sample:
            stp_loss = self.cal_stp_loss(sample, stp_logits, masked_tokens, "stp_target")
        
        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            stp_loss * self.stp_loss_weight
        )
        
        sample_size = targets.numel()
        
        logging_output = {
            "loss": total_loss.item(),
            "masked_token_loss": masked_token_loss.item(),
            "stp_loss": stp_loss.item(),
            "sample_size": sample_size,
            "bsz": targets.size(0),
        }
        
        return total_loss, sample_size, logging_output

    def _forward_pretrain_3d_only(self, loss_input, sample, masked_tokens, reduce=True):
        """3D-only pretraining loss computation"""
        
        logits = loss_input.get("logits", None)
        dist_logits = loss_input.get("dist_logits", None)
        
        # Get targets
        targets = sample["target"]
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            masked_targets = targets.masked_select(masked_tokens)
            if masked_targets.numel() > 0:
                masked_logits = logits.view(-1, logits.size(-1))
                masked_targets = masked_targets.view(-1)
                masked_token_loss = F.cross_entropy(
                    masked_logits, masked_targets, 
                    ignore_index=self.dictionary.pad(), reduction='mean'
                )
        
        # 2. Distance prediction loss (3D)
        dist_loss = torch.tensor(0.0, device=targets.device)
        if dist_logits is not None and "distance_target" in sample:
            dist_loss = self.cal_dist_loss(sample, dist_logits, masked_tokens, "distance_target")
        
        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            dist_loss * self.masked_dist_loss_weight
        )
        
        sample_size = targets.numel()
        
        logging_output = {
            "loss": total_loss.item(),
            "masked_token_loss": masked_token_loss.item(),
            "dist_loss": dist_loss.item(),
            "sample_size": sample_size,
            "bsz": targets.size(0),
        }
        
        return total_loss, sample_size, logging_output

    def compute_loss(self, net_output, sample, masked_tokens=None, reduce=True):
        """Compute loss for compatibility"""
        return self.forward(net_output, sample, masked_tokens, reduce=reduce)

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training"""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        
        # Average losses
        if sample_size > 0:
            avg_loss = loss_sum / len(logging_outputs)
            
            # Log other losses if available
            for key in ["masked_token_loss", "dist_loss", "stp_loss", "x3d_loss", "x2d_loss", "x2d_3d_loss"]:
                key_sum = sum(log.get(key, 0) for log in logging_outputs)
                if key_sum > 0:
                    avg_key_loss = key_sum / len(logging_outputs)
                    print(f"{split}_{key}: {avg_key_loss:.4f}")
            
            print(f"{split}_loss: {avg_loss:.4f}")

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """Whether the logging outputs returned by forward can be summed across workers"""
        return True

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key, normalize=False):
        """Calculate distance prediction loss"""
        dist_target = sample[target_key].float()
        
        if masked_tokens is not None:
            # Apply mask to distance predictions
            mask = masked_tokens.unsqueeze(-1).expand_as(dist_target)
            dist = dist.masked_select(mask).view(-1)
            dist_target = dist_target.masked_select(mask).view(-1)
        else:
            dist = dist.view(-1)
            dist_target = dist_target.view(-1)
        
        if normalize:
            dist = F.normalize(dist, dim=-1)
            dist_target = F.normalize(dist_target, dim=-1)
        
        return self.smooth_mse_loss(dist, dist_target)

    def cal_stp_loss(self, sample, stp, masked_tokens, target_key):
        """Calculate spatial position loss"""
        stp_target = sample[target_key].float()
        
        if masked_tokens is not None:
            # Apply mask to spatial position predictions
            mask = masked_tokens.unsqueeze(-1).unsqueeze(-1).expand_as(stp_target)
            stp = stp.masked_select(mask).view(-1)
            stp_target = stp_target.masked_select(mask).view(-1)
        else:
            stp = stp.view(-1)
            stp_target = stp_target.view(-1)
        
        return self.smooth_mse_loss(stp, stp_target)


# Compatibility classes for backward compatibility
class UniMolLoss2D(UniMolLoss):
    """2D-only UniMol Loss"""
    def __init__(self, dictionary, seed, args):
        super().__init__(dictionary, seed, args)
        self.loss_mode = "pretrain_2d_only"


class UniMolLoss3D(UniMolLoss):
    """3D-only UniMol Loss"""
    def __init__(self, dictionary, seed, args):
        super().__init__(dictionary, seed, args)
        self.loss_mode = "pretrain_3d_only"


class UnicoreLoss(nn.Module):
    """Compatibility wrapper for Unicore-style losses"""
    def __init__(self, cfg, task=None):
        super().__init__()
        self.cfg = cfg
        self.task = task

    def forward(self, model, sample, reduce=True):
        """Forward pass for compatibility"""
        return self.compute_loss(model, sample, reduce=reduce)

    def compute_loss(self, model, net_output, sample, reduce=True):
        """Compute loss"""
        # Simple cross-entropy loss for compatibility
        if "logits" in net_output:
            logits = net_output["logits"]
            targets = sample["target"]
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), 
                                 ignore_index=model.dictionary.pad())
            return loss, targets.numel(), {"loss": loss.item()}
        return torch.tensor(0.0), 1, {"loss": 0.0}


def create_loss(dictionary, seed, args, loss_mode=None):
    """Create loss function with specified mode"""
    if loss_mode is not None:
        args.loss_mode = loss_mode
    
    return UniMolLoss(dictionary, seed, args)