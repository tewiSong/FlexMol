"""
Unified UniMol Loss
This file combines all UniMol loss variants into a single configurable loss.
Controlled by loss_mode parameter:
- "pretrain_2d3d": Multi-modal pretraining loss (unimol.py)
- "pretrain_2d_only": 2D-only pretraining loss (unimol_2donly.py)
- "pretrain_3d_only": 3D-only pretraining loss (unimol_3donly.py)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class SmoothMSELoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, input, target):
        loss = (input - target) ** 2
        return torch.sqrt(loss + self.epsilon).mean()


def stable_mse_loss(x, x_hat):
    loss = (x - x_hat) ** 2
    return loss.mean()


def dual_CL(X, Y, temp):
    X_norm = F.normalize(X, dim=-1)
    Y_norm = F.normalize(Y, dim=-1)
    return do_CL(X_norm, Y_norm, temp)


def do_CL(X, Y, temp):
    # if args.normalize:
    #     X = F.normalize(X, dim=-1)
    #     Y = F.normalize(Y, dim=-1)
    N = X.shape[0]
    
    # [2*N, D]
    z = torch.cat([X, Y], dim=0)
    # [2*N, 2*N]
    sim = torch.mm(z, z.T) / temp
    
    # [2*N, 2*N]
    mask = torch.eye(2 * N, dtype=torch.bool).cuda()
    
    # [2*N, 2*N-1]
    sim = sim.masked_select(~mask).view(2 * N, -1)
    
    # compute log_prob
    exp_sim = torch.exp(sim)
    # [N]
    
    pos_sim = exp_sim[:N, N-1:]
    neg_sim = exp_sim[:N, :N-1]
    
    # pos_sim = exp_sim[:N, N:]
    # neg_sim = exp_sim[:N, :N]
    
    log_prob = pos_sim.diag() / (neg_sim.sum(dim=-1) + pos_sim.sum(dim=-1))
    
    # compute mean of log-likelihood over positive
    log_prob = - torch.log(log_prob).mean()
    
    return log_prob


class FlexMolLoss(nn.Module):
    """Unified UniMol Loss that can be configured for different training modes"""
    
    def __init__(self, dictionary, seed, args):
        super(FlexMolLoss, self).__init__()
        self.padding_idx = dictionary.pad()
        self.seed = seed
        self.dist_mean = 6.312581655060595
        self.dist_std = 3.3899264663911888
        self.args = args
        self.criterion = SmoothMSELoss()
        
        # Get loss mode from args
        self.loss_mode = getattr(args, 'model_mode', 'pretrain_2d3d')
        
        # Set default loss weights if not present
        self.args.masked_token_loss = getattr(args, 'masked_token_loss', 1.0)
        self.args.masked_dist_loss = getattr(args, 'masked_dist_loss', 1.0)
        self.args.masked_stp_loss = getattr(args, 'masked_stp_loss', 1.0)
        self.args.cl_loss = getattr(args, 'cl_loss', 1.0)
        self.args.cl_temp = getattr(args, 'cl_temp', 0.1)

    def forward(self, loss_input, sample, masked_tokens, weight_loss_restruct=None, reduce=True):
        """Forward pass - behavior depends on loss_mode"""
        
        # Route to appropriate forward method based on mode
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
        """Forward for multi-modal pretraining"""
        target_key = "target"
        sample_size = masked_tokens.long().sum()
        
        (
            logits_encoder,
            encoder_distance_out,
            encoder_rep,
            decoder_distance_out,
            decoder_rep,
            token_logits,
            encoder_rep_3d,
            encoder_rep_2d,
        ) = loss_input

        # Token prediction loss
        targets = sample[target_key]["tokens_target"]
        if masked_tokens is not None:
            targets = targets[masked_tokens]

        token_loss = F.cross_entropy(
            token_logits.view(-1, token_logits.size(-1)),
            targets.view(-1),
            ignore_index=self.padding_idx,
            reduction="sum" if reduce else "none",
        )

        # Distance prediction loss
        dist_loss = self.cal_dist_loss(
            sample, encoder_distance_out, masked_tokens, target_key, normalize=True
        )

        # STP loss for 2D features
        stp_loss = self.cal_stp_loss(sample, decoder_distance_out, masked_tokens, target_key)

        # Contrastive learning loss
        cl_loss = dual_CL(encoder_rep_3d, encoder_rep_2d, temp=self.args.cl_temp)

        # Combined loss
        loss = (
            self.args.masked_token_loss * token_loss / sample_size +
            self.args.masked_dist_loss * dist_loss +
            self.args.masked_stp_loss * stp_loss +
            self.args.cl_loss * cl_loss
        )

        logging_output = {
            "loss": loss.data,
            "token_loss": token_loss.data / sample_size,
            "dist_loss": dist_loss.data,
            "stp_loss": stp_loss.data,
            "cl_loss": cl_loss.data,
            "sample_size": sample_size,
            "nsentences": sample_size,
            "ntokens": sample_size,
        }

        return loss, sample_size, logging_output

    def _forward_pretrain_2d_only(self, loss_input, sample, masked_tokens, reduce=True):
        """Forward for 2D-only pretraining"""
        target_key = "target"
        sample_size = masked_tokens.long().sum()
        
        logits_encoder, stp_logits, encoder_rep = loss_input

        # Token prediction loss
        targets = sample[target_key]["tokens_target"]
        if masked_tokens is not None:
            targets = targets[masked_tokens]

        token_loss = F.cross_entropy(
            logits_encoder.view(-1, logits_encoder.size(-1)),
            targets.view(-1),
            ignore_index=self.padding_idx,
            reduction="sum" if reduce else "none",
        )

        # STP loss
        stp_loss = self.cal_stp_loss(sample, stp_logits, masked_tokens, target_key)

        # Combined loss
        loss = (
            self.args.masked_token_loss * token_loss / sample_size +
            self.args.masked_stp_loss * stp_loss
        )

        logging_output = {
            "loss": loss.data,
            "token_loss": token_loss.data / sample_size,
            "stp_loss": stp_loss.data,
            "sample_size": sample_size,
            "nsentences": sample_size,
            "ntokens": sample_size,
        }

        return loss, sample_size, logging_output

    def _forward_pretrain_3d_only(self, loss_input, sample, masked_tokens, reduce=True):
        """Forward for 3D-only pretraining"""
        target_key = "target"
        sample_size = masked_tokens.long().sum()
        
        logits_encoder, dist_logits, encoder_rep = loss_input

        # Token prediction loss
        targets = sample[target_key]["tokens_target"]
        if masked_tokens is not None:
            targets = targets[masked_tokens]

        token_loss = F.cross_entropy(
            logits_encoder.view(-1, logits_encoder.size(-1)),
            targets.view(-1),
            ignore_index=self.padding_idx,
            reduction="sum" if reduce else "none",
        )

        # Distance prediction loss
        dist_loss = self.cal_dist_loss(
            sample, dist_logits, masked_tokens, target_key, normalize=True
        )

        # Combined loss
        loss = (
            self.args.masked_token_loss * token_loss / sample_size +
            self.args.masked_dist_loss * dist_loss
        )

        logging_output = {
            "loss": loss.data,
            "token_loss": token_loss.data / sample_size,
            "dist_loss": dist_loss.data,
            "sample_size": sample_size,
            "nsentences": sample_size,
            "ntokens": sample_size,
        }

        return loss, sample_size, logging_output

    def compute_loss(self, net_output, sample, masked_tokens=None, reduce=True):
        """Compute loss for the model output"""
        if masked_tokens is None:
            masked_tokens = sample["target"]["tokens_target"].ne(self.padding_idx)
        
        return self.forward(net_output, sample, masked_tokens, reduce=reduce)

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        token_loss_sum = sum(log.get("token_loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        metrics = {
            "loss": loss_sum / sample_size if sample_size > 0 else 0.0,
            "token_loss": token_loss_sum / sample_size if sample_size > 0 else 0.0,
        }

        # Add mode-specific metrics
        if "dist_loss" in logging_outputs[0]:
            dist_loss_sum = sum(log.get("dist_loss", 0) for log in logging_outputs)
            metrics["dist_loss"] = dist_loss_sum / sample_size if sample_size > 0 else 0.0

        if "stp_loss" in logging_outputs[0]:
            stp_loss_sum = sum(log.get("stp_loss", 0) for log in logging_outputs)
            metrics["stp_loss"] = stp_loss_sum / sample_size if sample_size > 0 else 0.0

        if "cl_loss" in logging_outputs[0]:
            cl_loss_sum = sum(log.get("cl_loss", 0) for log in logging_outputs)
            metrics["cl_loss"] = cl_loss_sum / sample_size if sample_size > 0 else 0.0

        return metrics

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improve distributed training speed.
        """
        return is_train

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key, normalize=False):
        """Calculate distance prediction loss"""
        dist_target = sample[target_key]["distance_target"]
        masked_token_mask = masked_tokens.unsqueeze(-1) * masked_tokens.unsqueeze(-2)
        
        if normalize:
            dist_target = (dist_target - self.dist_mean) / self.dist_std
            
        dist_loss = F.mse_loss(
            dist[masked_token_mask].view(-1),
            dist_target[masked_token_mask].view(-1),
            reduction="mean"
        )
        
        return dist_loss

    def cal_stp_loss(self, sample, stp, masked_tokens, target_key):
        """Calculate spatial position (STP) loss"""
        if "stp_target" not in sample[target_key]:
            return torch.tensor(0.0, device=stp.device)
            
        stp_target = sample[target_key]["stp_target"]
        masked_token_mask = masked_tokens.unsqueeze(-1) * masked_tokens.unsqueeze(-2)
        
        stp_loss = F.mse_loss(
            stp[masked_token_mask].view(-1),
            stp_target[masked_token_mask].view(-1),
            reduction="mean"
        )
        
        return stp_loss


# Backward compatibility aliases
class FlexMolLoss2D(FlexMolLoss):
    """2D-only loss (backward compatibility)"""
    def __init__(self, dictionary, seed, args):
        super().__init__(dictionary, seed, args)
        self.loss_mode = "pretrain_2d_only"


class FlexMolLoss3D(FlexMolLoss):
    """3D-only loss (backward compatibility)"""
    def __init__(self, dictionary, seed, args):
        super().__init__(dictionary, seed, args)
        self.loss_mode = "pretrain_3d_only"


# Legacy UnicoreLoss class for compatibility
class UnicoreLoss(nn.Module):
    def __init__(self, cfg, task=None):
        super().__init__()
        self.cfg = cfg
        self.task = task

    def forward(self, model, sample, reduce=True):
        """Default implementation"""
        raise NotImplementedError

    def compute_loss(self, model, net_output, sample, reduce=True):
        """Default implementation"""
        return self.forward(model, sample, reduce=reduce)


def create_loss(dictionary, seed, args, loss_mode=None):
    """Create loss instance with specified mode."""
    if loss_mode is not None:
        args.model_mode = loss_mode
    elif not hasattr(args, 'model_mode'):
        args.model_mode = "pretrain_2d3d"  # default
    
    return FlexMolLoss(dictionary, seed, args)