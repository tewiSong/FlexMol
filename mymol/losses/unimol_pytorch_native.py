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
        diff = input - target
        return torch.mean(diff ** 2 + self.epsilon)


def stable_mse_loss(x, x_hat):
    """Stable MSE loss computation matching origin_loss.py"""
    loss = F.mse_loss(x, x_hat)
    # Handle inf and NaN
    loss = torch.where(torch.isfinite(loss), loss, torch.tensor(0.0, device=loss.device))
    return loss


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
    """Unified UniMol Loss for all training modes, aligned with origin_loss.py"""
    
    def __init__(self, dictionary, seed, args):
        super().__init__()
        self.dictionary = dictionary
        self.padding_idx = dictionary.pad()
        self.seed = seed
        self.args = args
        self.dist_mean = 6.312581655060595
        self.dist_std = 3.3899264663911888
        
        # Loss mode configuration
        self.loss_mode = getattr(args, 'loss_mode', 'pretrain_2d3d')
        
        # Loss weights (align with original arg names in origin_loss.py)
        self.masked_token_loss_weight = getattr(args, 'masked_token_loss', 1.0)
        self.masked_coord_loss_weight = getattr(args, 'masked_coord_loss', 1.0)
        self.masked_dist_loss_weight = getattr(args, 'masked_dist_loss', 1.0)
        self.masked_stp_loss_weight = getattr(args, 'masked_stp_loss', 1.0)
        self.nf_loss_weight = getattr(args, 'nf_loss', 0.0)
        self.cs_loss_weight = getattr(args, 'cs_loss', 0.0)
        self.x_norm_loss_weight = getattr(args, 'x_norm_loss', 0.0)
        self.delta_pair_repr_norm_loss_weight = getattr(args, 'delta_pair_repr_norm_loss', 0.0)
        self.rec_loss_weight = getattr(args, 'rec_loss', 0.0)
        
        # Contrastive learning temperature
        self.temperature = getattr(args, 'temperature', 0.1)
        
        # Loss functions
        self.criterion = SmoothMSELoss()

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

    def _get_from_sample(self, sample: dict, key: str, alt_keys: list[str] | None = None):
        """Fetch target tensor from nested sample dict.

        Tries sample[key], then sample['target'][key], then any alt_keys similarly.
        """
        if key in sample:
            return sample[key]
        tgt = sample.get("target", {})
        if isinstance(tgt, dict) and key in tgt:
            return tgt[key]
        if alt_keys:
            for k in alt_keys:
                if k in sample:
                    return sample[k]
                if isinstance(tgt, dict) and k in tgt:
                    return tgt[k]
        return None

    def _forward_pretrain_2d3d(self, loss_input, sample, masked_tokens, weight_loss_restruct, reduce=True):
        """Multi-modal pretraining loss computation aligned with origin_loss.py"""
        
        logits = loss_input.get("logits", None)
        dist_logits = loss_input.get("dist_logits", None)
        stp_logits = loss_input.get("stp_logits", None)
        
        # Get targets - sample["target"] is a dict with "tokens_target" key
        targets = sample["target"]["tokens_target"]
        sample_size = masked_tokens.long().sum()
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            target_tokens = targets[masked_tokens]
            if target_tokens.numel() > 0:
                masked_token_loss = F.nll_loss(
                    F.log_softmax(logits.view(-1, logits.size(-1)), dim=-1, dtype=torch.float32),
                    target_tokens,
                    ignore_index=self.padding_idx,
                    reduction="mean",
                )
        
        # 2. Distance prediction loss (3D)
        dist_loss = torch.tensor(0.0, device=targets.device)
        if dist_logits is not None:
            dist_loss = self.cal_dist_loss(sample, dist_logits, masked_tokens, normalize=True)
        
        # 3. Spatial position loss (2D)
        stp_loss = torch.tensor(0.0, device=targets.device)
        if stp_logits is not None:
            stp_loss = self.cal_stp_loss(sample, stp_logits, masked_tokens)
        
        # 4. Node feature reconstruction loss (align with origin_loss.py)
        node_feat_loss = torch.tensor(0.0, device=targets.device)
        x2d = loss_input.get("x_2d", None)
        x3d = loss_input.get("x_3d", None)
        x2d_hat = loss_input.get("x_2d_hat", None)
        x3d_hat = loss_input.get("x_3d_hat", None)
        if self.nf_loss_weight > 0 and x2d is not None and x3d is not None and x2d_hat is not None and x3d_hat is not None:
            node_feat_loss = stable_mse_loss(x2d, x2d_hat) + stable_mse_loss(x3d, x3d_hat)

        # 5. Masked coordinate loss (align with origin_loss.py)
        coord_loss = torch.tensor(0.0, device=targets.device)
        if self.masked_coord_loss_weight > 0:
            # Note: In origin_loss, coordinate loss is F.smooth_l1_loss(encoder_coord[masked_tokens], coord_target[masked_tokens])
            encoder_coord = loss_input.get("encoder_coord", None)
            coord_target = sample["target"].get("coord_target", None)
            if encoder_coord is not None and coord_target is not None:
                coord_loss = F.smooth_l1_loss(
                    encoder_coord[masked_tokens].view(-1, 3).float(),
                    coord_target[masked_tokens].view(-1, 3),
                    reduction="mean",
                    beta=1.0,
                )

        # 6. Contrastive loss (cs_loss)
        cs_loss = torch.tensor(0.0, device=targets.device)
        if self.cs_loss_weight > 0:
            rep2d = loss_input.get("encoder_rep_2d", None)
            rep3d = loss_input.get("encoder_rep_3d", None)
            if rep2d is not None and rep3d is not None:
                rep2d_cl = rep2d.reshape(-1, rep2d.size(-1))
                rep3d_cl = rep3d.reshape(-1, rep3d.size(-1))
                cs_loss = dual_CL(rep2d_cl, rep3d_cl, self.temperature)
        
        # 7. Reconstruction loss (rec_loss)
        rec_loss = torch.tensor(0.0, device=targets.device)
        if self.rec_loss_weight > 0:
            enc_rep_2d = loss_input.get("encoder_rep_2d", None)
            enc_rep_3d = loss_input.get("encoder_rep_3d", None)
            dec_mol_rep_3dto2d = loss_input.get("decoder_mol_rep_3dto2d", None)
            dec_mol_rep_2dto3d = loss_input.get("decoder_mol_rep_2dto3d", None)
            graph_attn_bias_2d = loss_input.get("graph_attn_bias_2d", None)
            graph_attn_bias_3d = loss_input.get("graph_attn_bias_3d", None)
            decoder_attn_bias_3dto2d = loss_input.get("decoder_attn_bias_3dto2d", None)
            decoder_attn_bias_2dto3d = loss_input.get("decoder_attn_bias_2dto3d", None)
            
            if all(v is not None for v in [enc_rep_2d, dec_mol_rep_3dto2d, enc_rep_3d, dec_mol_rep_2dto3d]):
                loss_rec_mol = stable_mse_loss(enc_rep_2d, dec_mol_rep_3dto2d) + stable_mse_loss(enc_rep_3d, dec_mol_rep_2dto3d)
                
                loss_rec_pair = 0.0
                if all(v is not None for v in [graph_attn_bias_2d, decoder_attn_bias_3dto2d, graph_attn_bias_3d, decoder_attn_bias_2dto3d]):
                    loss_rec_pair = stable_mse_loss(graph_attn_bias_2d, decoder_attn_bias_3dto2d) + stable_mse_loss(graph_attn_bias_3d, decoder_attn_bias_2dto3d)
                
                rec_loss = loss_rec_mol + loss_rec_pair

        # 8. X norm loss
        x_norm = loss_input.get("x_norm", None)
        x_norm_loss = torch.tensor(0.0, device=targets.device)
        if self.x_norm_loss_weight > 0 and x_norm is not None:
            x_norm_loss = x_norm

        # 9. Delta pair repr norm loss
        delta_encoder_pair_rep_norm = loss_input.get("delta_encoder_pair_rep_norm", None)
        delta_pair_repr_norm_loss = torch.tensor(0.0, device=targets.device)
        if self.delta_pair_repr_norm_loss_weight > 0 and delta_encoder_pair_rep_norm is not None:
            delta_pair_repr_norm_loss = delta_encoder_pair_rep_norm

        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            dist_loss * self.masked_dist_loss_weight +
            stp_loss * self.masked_stp_loss_weight +
            node_feat_loss * self.nf_loss_weight +
            coord_loss * self.masked_coord_loss_weight +
            cs_loss * self.cs_loss_weight +
            rec_loss * (weight_loss_restruct if weight_loss_restruct is not None else 0.0) +
            x_norm_loss * self.x_norm_loss_weight +
            delta_pair_repr_norm_loss * self.delta_pair_repr_norm_loss_weight
        )
        
        logging_output = {
            "loss": total_loss.data,
            "sample_size": 1,
            "bsz": targets.size(0),
            "seq_len": targets.size(1) * targets.size(0),
            "masked_token_loss": masked_token_loss.data,
            "dist_loss": dist_loss.data,
            "masked_stp_loss": stp_loss.data,
            "node_feat_loss": node_feat_loss.data,
            "reconstruction_loss": rec_loss.data,
            "masked_coord_loss": coord_loss.data,
            "cs_loss": cs_loss.data,
            "x_norm_loss": x_norm_loss.data,
            "delta_pair_repr_norm_loss": delta_pair_repr_norm_loss.data,
            "masked_token_cnt": sample_size.data,
        }
        
        return total_loss, 1, logging_output

    def _forward_pretrain_2d_only(self, loss_input, sample, masked_tokens, reduce=True):
        """2D-only pretraining loss computation aligned with origin_loss.py"""
        
        logits = loss_input.get("logits", None)
        stp_logits = loss_input.get("stp_logits", None)
        
        # NestedDictionaryDataset provides a dict under 'target'
        targets = sample["target"]["tokens_target"]
        sample_size = masked_tokens.long().sum()
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            target_tokens = targets[masked_tokens]
            if target_tokens.numel() > 0:
                masked_token_loss = F.nll_loss(
                    F.log_softmax(logits.view(-1, logits.size(-1)), dim=-1, dtype=torch.float32),
                    target_tokens,
                    ignore_index=self.padding_idx,
                    reduction="mean",
                )
        
        # 2. Spatial position loss (2D)
        stp_loss = torch.tensor(0.0, device=targets.device)
        if stp_logits is not None:
            stp_loss = self.cal_stp_loss(sample, stp_logits, masked_tokens)
        
        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            stp_loss * self.masked_stp_loss_weight
        )
        
        logging_output = {
            "loss": total_loss.data,
            "sample_size": 1,
            "bsz": targets.size(0),
            "seq_len": targets.size(1) * targets.size(0),
            "masked_token_loss": masked_token_loss.data,
            "masked_stp_loss": stp_loss.data,
            "stp_loss": stp_loss.data,
            "masked_token_cnt": sample_size.data,
        }
        
        return total_loss, 1, logging_output

    def _forward_pretrain_3d_only(self, loss_input, sample, masked_tokens, reduce=True):
        """3D-only pretraining loss computation aligned with origin_loss.py"""
        
        logits = loss_input.get("logits", None)
        dist_logits = loss_input.get("dist_logits", None)
        encoder_coord = loss_input.get("encoder_coord", None)
        
        # NestedDictionaryDataset provides a dict under 'target'
        targets = sample["target"]["tokens_target"]
        sample_size = masked_tokens.long().sum()
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            target_tokens = targets[masked_tokens]
            if target_tokens.numel() > 0:
                masked_token_loss = F.nll_loss(
                    F.log_softmax(logits.view(-1, logits.size(-1)), dim=-1, dtype=torch.float32),
                    target_tokens,
                    ignore_index=self.padding_idx,
                    reduction="mean",
                )
        
        # 2. Distance prediction loss (3D)
        dist_loss = torch.tensor(0.0, device=targets.device)
        if dist_logits is not None:
            dist_loss = self.cal_dist_loss(sample, dist_logits, masked_tokens, normalize=True)
        
        # 3. Coordinate recovery loss (3D)
        coord_loss = torch.tensor(0.0, device=targets.device)
        if self.masked_coord_loss_weight > 0 and encoder_coord is not None:
            coord_target = sample["target"].get("coord_target", None)
            if coord_target is not None:
                coord_loss = F.smooth_l1_loss(
                    encoder_coord[masked_tokens].view(-1, 3).float(),
                    coord_target[masked_tokens].view(-1, 3),
                    reduction="mean",
                    beta=1.0,
                )

        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            dist_loss * self.masked_dist_loss_weight +
            coord_loss * self.masked_coord_loss_weight
        )
        
        logging_output = {
            "loss": total_loss.data,
            "sample_size": 1,
            "bsz": targets.size(0),
            "seq_len": targets.size(1) * targets.size(0),
            "masked_token_loss": masked_token_loss.data,
            "dist_loss": dist_loss.data,
            "masked_dist_loss": dist_loss.data, # Alias for pl_module
            "coord_loss": coord_loss.data,
            "masked_coord_loss": coord_loss.data, # Alias for pl_module
            "masked_token_cnt": sample_size.data,
        }
        
        return total_loss, 1, logging_output

    def compute_loss(self, net_output, sample, masked_tokens=None, reduce=True):
        """Compute loss for compatibility"""
        return self.forward(net_output, sample, masked_tokens, reduce=reduce)

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training aligned with origin_loss.py"""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        bsz = sum(log.get("bsz", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        seq_len = sum(log.get("seq_len", 0) for log in logging_outputs)
        
        # In origin_loss, sample_size is often 1 per sample, so we divide by total sample_size
        import unicore.metrics as metrics
        try:
            metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
            metrics.log_scalar("seq_len", seq_len / bsz, 1, round=3)

            masked_loss = sum(log.get("masked_token_loss", 0) for log in logging_outputs)
            metrics.log_scalar("masked_token_loss", masked_loss / sample_size, sample_size, round=3)

            masked_token_cnt = sum(log.get("masked_token_cnt", 0) for log in logging_outputs)
            if masked_token_cnt > 0:
                metrics.log_scalar("masked_token_cnt", masked_token_cnt, sample_size, round=3)

            masked_dist_loss = sum(log.get("dist_loss", 0) for log in logging_outputs)
            if masked_dist_loss > 0:
                metrics.log_scalar("masked_dist_loss", masked_dist_loss / sample_size, sample_size, round=3)

            masked_stp_loss = sum(log.get("masked_stp_loss", 0) for log in logging_outputs)
            if masked_stp_loss > 0:
                metrics.log_scalar("masked_stp_loss", masked_stp_loss / sample_size, sample_size, round=3)
        except (ImportError, AttributeError):
            # Fallback if unicore.metrics is not available
            avg_loss = (loss_sum / sample_size).item() if hasattr(loss_sum, "item") else loss_sum / sample_size
            print(f"{split}_loss: {avg_loss:.4f}")

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """Whether the logging outputs returned by forward can be summed across workers"""
        return True

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key="target", normalize=False):
        """Distance prediction loss aligned with origin_loss.py"""
        dist_masked_tokens = masked_tokens  # bsz, num_atom
        # select rows by masked tokens
        masked_distance = dist[dist_masked_tokens, :]  # [num_mask, L]
        # NestedDictionaryDataset: sample["target"]["distance_target"]
        masked_distance_target = sample[target_key]["distance_target"][dist_masked_tokens]  # [num_mask, L]
        
        # padding distance: repeat batch's non-pad mask for each masked token in that batch
        nb_masked_tokens = dist_masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx)
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        
        if normalize:
            masked_distance_target = (
                masked_distance_target.float() - self.dist_mean
            ) / self.dist_std
            
        return F.smooth_l1_loss(
            masked_distance[masked_src_tokens_expanded].view(-1).float(),
            masked_distance_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )

    def cal_stp_loss(self, sample, stp_pred, masked_tokens, target_key="target"):
        """Spatial position loss (STP) aligned with origin_loss.py"""
        # Aggregate head dimension if present [B, L, L, H] -> [B, L, L]
        if stp_pred.dim() == 4:
            stp_pred = stp_pred.mean(dim=-1)
            
        stp_target = sample[target_key]["spatial_pos_target"].float()
        
        # select rows by masked tokens
        masked_stp = stp_pred[masked_tokens, :]
        masked_stp_target = stp_target[masked_tokens]
        
        # padding distance: repeat batch's non-pad mask for each masked token in that batch
        nb_masked_tokens = masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx)
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        
        return F.smooth_l1_loss(
            masked_stp[masked_src_tokens_expanded].view(-1).float(),
            masked_stp_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )

    def cal_coord_loss(self, sample, pair_rep, masked_tokens):
        """Predict coordinates from pair representation and compute masked SmoothL1 loss.

        pair_rep: [B, L, L, H]
        coords: sample['net_input']['src_coord']  expected [B, L, 3]
        coord_target: sample['target']['coord_target'] [B, L, 3]
        """
        coords = sample["net_input"]["src_coord"].float()
        coord_target = sample["target"]["coord_target"].float()
        if coords.dim() == 2 and coords.size(-1) % 3 == 0:
            coords = coords.view(coords.size(0), -1, 3)
        if coord_target.dim() == 2 and coord_target.size(-1) % 3 == 0:
            coord_target = coord_target.view(coord_target.size(0), -1, 3)

        B, L, _ = coords.size()
        if pair_rep.dim() == 4:
            weights = pair_rep.mean(dim=-1, keepdim=True)  # [B,L,L,1]
        else:
            weights = torch.ones(B, L, L, 1, device=coords.device, dtype=coords.dtype)

        weights = torch.sigmoid(weights)

        delta_pos = coords.unsqueeze(1) - coords.unsqueeze(2)  # [B,L,L,3]
        padding_mask = sample["net_input"]["src_tokens"].eq(self.dictionary.pad())  # [B,L]
        atom_num = (1 - padding_mask.float()).sum(dim=1, keepdim=True).clamp_min(1.0)
        atom_num = atom_num.view(-1, 1, 1, 1)
        coord_update = (delta_pos / atom_num) * weights
        coord_update = coord_update.sum(dim=2)
        coord_pred = coords + coord_update

        mask = masked_tokens
        coord_pred = coord_pred[mask]
        coord_target = coord_target[mask]
        if coord_pred.numel() == 0:
            return torch.tensor(0.0, device=coords.device)
        return F.smooth_l1_loss(coord_pred.view(-1, 3).float(), coord_target.view(-1, 3), reduction="mean", beta=1.0)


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
