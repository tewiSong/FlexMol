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
        
        # Loss weights (align with original arg names when present)
        self.masked_token_loss_weight = getattr(args, 'masked_token_loss', getattr(args, 'masked_token_loss_weight', 1.0))
        self.masked_coord_loss_weight = getattr(args, 'masked_coord_loss', getattr(args, 'masked_coord_loss_weight', 5.0))
        self.masked_dist_loss_weight = getattr(args, 'masked_dist_loss', getattr(args, 'masked_dist_loss_weight', 10.0))
        self.stp_loss_weight = getattr(args, 'masked_stp_loss', getattr(args, 'stp_loss_weight', 10.0))
        self.nf_loss_weight = getattr(args, 'nf_loss', 0.0)

        # Contrastive learning weight + temperature (original: cs_loss, temperature)
        self.cs_loss_weight = getattr(args, 'cs_loss', 0.0)
        self.temperature = getattr(args, 'temperature', 0.1)
        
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
        """Multi-modal pretraining loss computation"""
        
        logits = loss_input.get("logits", None)
        dist_logits = loss_input.get("dist_logits", None)
        stp_logits = loss_input.get("stp_logits", None)
        
        # Get targets - sample["target"] is a dict with "tokens_target" key
        targets = sample["target"]["tokens_target"]
        
        # 1. Masked token prediction loss
        masked_token_loss = torch.tensor(0.0, device=targets.device)
        if logits is not None and masked_tokens is not None:
            masked_targets = targets[masked_tokens]
            if masked_targets.numel() > 0:
                masked_logits = logits.view(-1, logits.size(-1))
                masked_targets = masked_targets.view(-1)
                masked_token_loss = F.cross_entropy(
                    masked_logits, masked_targets, 
                    ignore_index=self.dictionary.pad(), reduction='mean'
                )
        
        # 2. Distance prediction loss (3D)
        dist_loss = torch.tensor(0.0, device=targets.device)
        if dist_logits is not None:
            dist_loss = self.cal_dist_loss_original(sample, dist_logits, masked_tokens, target_key="distance_target", normalize=True)
        
        # 3. Spatial position loss (2D)
        stp_loss = torch.tensor(0.0, device=targets.device)
        # Accept either 'stp_target' or 'spatial_pos_target'
        if stp_logits is not None:
            stp_loss = self.cal_stp_loss_original(sample, stp_logits, masked_tokens, target_key="spatial_pos_target")
        
        # 4. Node feature reconstruction loss (align with original)
        node_feat_loss = torch.tensor(0.0, device=targets.device)
        x2d = loss_input.get("x_2d", None)
        x3d = loss_input.get("x_3d", None)
        x2d_hat = loss_input.get("x_2d_hat", None)
        x3d_hat = loss_input.get("x_3d_hat", None)
        if self.nf_loss_weight > 0 and x2d is not None and x3d is not None and x2d_hat is not None and x3d_hat is not None:
            node_feat_loss = stable_mse_loss(x2d_hat, x2d) + stable_mse_loss(x3d_hat, x3d)

        # 5. Masked coordinate loss (align with figure; pair->coord weighting)
        coord_loss = torch.tensor(0.0, device=targets.device)
        pair_rep = loss_input.get("encoder_pair_rep", None)
        if self.masked_coord_loss_weight > 0 and pair_rep is not None:
            coord_loss = self.cal_coord_loss(sample, pair_rep, masked_tokens)

        # 6. Contrastive loss between modality-specific encodings (align with original)
        cs_loss = torch.tensor(0.0, device=targets.device)
        rep2d = loss_input.get("encoder_rep_2d", None)
        rep3d = loss_input.get("encoder_rep_3d", None)
        if self.cs_loss_weight > 0 and rep2d is not None and rep3d is not None:
            # reps are [B, L, H] -> [B*L, H]
            X = rep2d.contiguous().view(-1, rep2d.size(-1))
            Y = rep3d.contiguous().view(-1, rep3d.size(-1))
            cs_loss = dual_CL(X, Y, self.temperature)
        
        # 7. Reconstruction loss (align with original, enforce strict contracts)
        rec_loss = torch.tensor(0.0, device=targets.device)
        dec_mol_3to2 = loss_input.get("decoder_mol_rep_3dto2d", None)
        dec_mol_2to3 = loss_input.get("decoder_mol_rep_2dto3d", None)
        enc_rep_2d = loss_input.get("encoder_rep_2d", None)
        enc_rep_3d = loss_input.get("encoder_rep_3d", None)
        # delta pair reps for reconstruction
        dec_delta_3to2 = loss_input.get("decoder_delta_pair_3to2d", None)
        dec_delta_2to3 = loss_input.get("decoder_delta_pair_2to3d", None)
        enc_delta_2d = loss_input.get("encoder_delta_pair_2d", None)
        enc_delta_3d = loss_input.get("encoder_delta_pair_3d", None)
        if (
            dec_mol_3to2 is not None and dec_mol_2to3 is not None and
            enc_rep_2d is not None and enc_rep_3d is not None
        ):
            # Encoder reps are already [B,L,H]
            enc2d = enc_rep_2d
            enc3d = enc_rep_3d
            # Enforce decoder outputs are already [B,L,H]
            assert dec_mol_3to2.shape == enc2d.shape, (
                f"decoder_mol_rep_3dto2d shape {dec_mol_3to2.shape} != encoder_rep_2d {enc2d.shape}"
            )
            assert dec_mol_2to3.shape == enc3d.shape, (
                f"decoder_mol_rep_2to3d shape {dec_mol_2to3.shape} != encoder_rep_3d {enc3d.shape}"
            )
            # Molecular representation reconstruction
            rec_mol = stable_mse_loss(enc2d, dec_mol_3to2) + stable_mse_loss(enc3d, dec_mol_2to3)
            # Pair-bias delta reconstruction: require deltas to be present
            assert dec_delta_3to2 is not None and dec_delta_2to3 is not None, "decoder delta pair reps missing"
            assert enc_delta_2d is not None and enc_delta_3d is not None, "encoder delta pair reps missing"
            rec_pair = stable_mse_loss(enc_delta_2d, dec_delta_3to2) + stable_mse_loss(enc_delta_3d, dec_delta_2to3)
            rec_loss = rec_mol + rec_pair

        # Combine losses
        total_loss = (
            masked_token_loss * self.masked_token_loss_weight +
            dist_loss * self.masked_dist_loss_weight +
            stp_loss * self.stp_loss_weight +
            node_feat_loss * self.nf_loss_weight +
            coord_loss * self.masked_coord_loss_weight +
            cs_loss * self.cs_loss_weight +
            rec_loss * (weight_loss_restruct if weight_loss_restruct is not None else 0.0)
        )
        
        sample_size = targets.numel()
        
        logging_output = {
            "loss": total_loss.item(),
            "reconstruction_loss": rec_loss.item(),
            "masked_token_loss": masked_token_loss.item(),
            "cs_loss": cs_loss.item(),
            "dist_loss": dist_loss.item(),
            "masked_stp_loss": stp_loss.item(),  # Alias for compatibility
            "stp_loss": stp_loss.item(),
            "node_feat_loss": node_feat_loss.item(),
            "reconstruction_loss": rec_loss.item(),
            "masked_coord_loss": coord_loss.item(),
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
        stp_target = self._get_from_sample(sample, "stp_target", alt_keys=["spatial_pos_target"])
        if stp_logits is not None and stp_target is not None:
            stp_loss = self.cal_stp_loss(stp_target, stp_logits, masked_tokens)
        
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
        dist_target = self._get_from_sample(sample, "distance_target")
        if dist_logits is not None and dist_target is not None:
            dist_loss = self.cal_dist_loss(dist_target, dist_logits, masked_tokens)
        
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
            for key in ["masked_token_loss", "dist_loss", "stp_loss", "cs_loss", "node_feat_loss"]:
                key_sum = sum(log.get(key, 0) for log in logging_outputs)
                if key_sum > 0:
                    avg_key_loss = key_sum / len(logging_outputs)
                    print(f"{split}_{key}: {avg_key_loss:.4f}")
            
            print(f"{split}_loss: {avg_loss:.4f}")

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """Whether the logging outputs returned by forward can be summed across workers"""
        return True

    def cal_dist_loss(self, dist_target, dist_pred, masked_tokens, normalize=False):
        """Calculate distance prediction loss.

        Accepts target tensor directly. Handles shape alignment and masking.
        """
        # Align shapes: dist_pred [B,L,L] or [B,L,L,1] -> [B,L,L]
        if dist_pred.dim() == 4 and dist_pred.size(-1) == 1:
            dist_pred = dist_pred.squeeze(-1)
        dist_target = dist_target.float()

        if masked_tokens is not None:
            # Build pairwise mask: mask rows OR cols where token is masked
            row_mask = masked_tokens.unsqueeze(-1)  # [B,L,1]
            col_mask = masked_tokens.unsqueeze(1)   # [B,1,L]
            pair_mask = (row_mask | col_mask).to(dist_target.dtype)
            dist_pred = dist_pred[pair_mask.bool()]
            dist_target = dist_target[pair_mask.bool()]
        else:
            dist_pred = dist_pred.reshape(-1)
            dist_target = dist_target.reshape(-1)

        if normalize:
            dist_pred = F.normalize(dist_pred, dim=-1)
            dist_target = F.normalize(dist_target, dim=-1)

        return self.smooth_mse_loss(dist_pred, dist_target)

    # Reference-style distance loss matching baseline selection
    def cal_dist_loss_original(self, sample, dist_pred, masked_tokens, target_key, normalize=False):
        dist_masked_tokens = masked_tokens  # [B,L]
        # select rows by masked tokens
        masked_distance = dist_pred[dist_masked_tokens, :]  # [num_mask, L] or [num_mask, L, 1]
        masked_distance_target = sample["target"][target_key][dist_masked_tokens]
        # number of masked tokens per batch
        nb_masked_tokens = dist_masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.dictionary.pad())
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        if normalize:
            masked_distance_target = (masked_distance_target.float() - 6.312581655060595) / 3.3899264663911888
        return F.smooth_l1_loss(
            masked_distance[masked_src_tokens_expanded].view(-1).float(),
            masked_distance_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )

    def cal_stp_loss(self, stp_target, stp_pred, masked_tokens):
        """Calculate spatial position loss.

        Accepts target tensor directly. Aggregates head dimension and applies pairwise mask.
        """
        # Align shapes: stp_pred [B,L,L,H] -> [B,L,L]
        if stp_pred.dim() == 4:
            stp_pred = stp_pred.mean(dim=-1)
        stp_target = stp_target.float()

        if masked_tokens is not None:
            row_mask = masked_tokens.unsqueeze(-1)
            col_mask = masked_tokens.unsqueeze(1)
            pair_mask = (row_mask | col_mask).to(stp_target.dtype)
            stp_pred = stp_pred[pair_mask.bool()]
            stp_target = stp_target[pair_mask.bool()]
        else:
            stp_pred = stp_pred.reshape(-1)
            stp_target = stp_target.reshape(-1)

        return self.smooth_mse_loss(stp_pred, stp_target)

    # Reference-style STP loss matching baseline selection
    def cal_stp_loss_original(self, sample, stp_pred, masked_tokens, target_key):
        # Aggregate head dim if present
        if stp_pred.dim() == 4:
            stp_pred = stp_pred.mean(dim=-1)  # [B,L,L]
        stp_target = sample["target"][target_key].float()
        # select rows by masked_tokens
        masked_stp = stp_pred[masked_tokens, :]
        masked_stp_target = stp_target[masked_tokens]
        # padding distance mask for columns (non-pad tokens)
        nb_masked_tokens = masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.dictionary.pad())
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
