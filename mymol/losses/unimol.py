# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss
from torch import nn
from torch_geometric.nn import global_mean_pool

class SmoothMSELoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(SmoothMSELoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, input, target):
        diff = input - target
        return torch.mean(diff ** 2 + self.epsilon)
    
def stable_mse_loss(x, x_hat):
    loss = F.mse_loss(x, x_hat)
    # 对 inf 和 NaN 进行处理
    loss = torch.where(torch.isfinite(loss), loss, torch.tensor(0.0, device=loss.device))
    return loss

def dual_CL(X, Y, temp):
    CL_loss_1 = do_CL(X, Y, temp)
    CL_loss_2 = do_CL(Y, X, temp)
    return (CL_loss_1 + CL_loss_2) / 2

def do_CL(X, Y, temp):
    # if args.normalize:
    X = F.normalize(X, dim=-1)
    Y = F.normalize(Y, dim=-1)

    # if args.CL_similarity_metric == 'InfoNCE_dot_prod':
    criterion = nn.CrossEntropyLoss()
    B = X.size()[0]
    logits = torch.mm(X, Y.transpose(1, 0))  # B*B
    logits = torch.div(logits, temp)
    labels = torch.arange(B).long().to(logits.device)  # B*1

    CL_loss = criterion(logits, labels)
    # pred = logits.argmax(dim=1, keepdim=False)
    # CL_acc = pred.eq(labels).sum().detach().cpu().item() * 1. / B

    # elif args.CL_similarity_metric == 'EBM_dot_prod':
    #     criterion = nn.BCEWithLogitsLoss()
    #     neg_Y = torch.cat([Y[cycle_index(len(Y), i + 1)]
    #                        for i in range(args.CL_neg_samples)], dim=0)
    #     neg_X = X.repeat((args.CL_neg_samples, 1))

    #     pred_pos = torch.sum(X * Y, dim=1) / args.T
    #     pred_neg = torch.sum(neg_X * neg_Y, dim=1) / args.T

    #     loss_pos = criterion(pred_pos, torch.ones(len(pred_pos)).to(pred_pos.device))
    #     loss_neg = criterion(pred_neg, torch.zeros(len(pred_neg)).to(pred_neg.device))
    #     CL_loss = loss_pos + args.CL_neg_samples * loss_neg

    #     CL_acc = (torch.sum(pred_pos > 0).float() +
    #               torch.sum(pred_neg < 0).float()) / \
    #              (len(pred_pos) + len(pred_neg))
    #     CL_acc = CL_acc.detach().cpu().item()

    # else:
    #     raise Exception

    return CL_loss
    
# @register_loss("unimol")
class UniMolLoss(nn.Module):
    def __init__(self, dictionary, seed, args):
        super(UniMolLoss, self).__init__()
        self.padding_idx = dictionary.pad()
        self.seed = seed
        self.dist_mean = 6.312581655060595
        self.dist_std = 3.3899264663911888
        self.args = args
        self.criterion = SmoothMSELoss()

    def forward(self, loss_input, sample, masked_tokens, weight_loss_restruct, reduce=True):
        # input_key = "net_input"
        target_key = "target"
        # masked_tokens = sample[target_key]["tokens_target"].ne(self.padding_idx)
        sample_size = masked_tokens.long().sum()
        # (
        #     logits_encoder,
        #     encoder_distance,
        #     encoder_coord,
        #     x_norm,
        #     delta_encoder_pair_rep_norm,
        # ) = model(**sample[input_key], encoder_masked_tokens=masked_tokens)
        (
            logits_encoder, # num_atom, len_dict
            encoder_distance,
            encoder_coord,
            x_norm,
            delta_encoder_pair_rep_norm,
            x_2d,
            x_3d,
            x_2d_hat,
            x_3d_hat,
            encoder_rep_2d,
            encoder_rep_3d,
            decoder_mol_rep_2dto3d,
            decoder_mol_rep_3dto2d,
            #
            graph_attn_bias_2d,
            graph_attn_bias_3d,
            decoder_attn_bias_2dto3d,
            decoder_attn_bias_3dto2d,
            encoder_stp,
        ) = loss_input
        target = sample[target_key]["tokens_target"]
        if masked_tokens is not None:
            target = target[masked_tokens]
        masked_token_loss = F.nll_loss(
            F.log_softmax(logits_encoder, dim=-1, dtype=torch.float32),
            target,
            ignore_index=self.padding_idx,
            reduction="mean",
        )
        masked_pred = logits_encoder.argmax(dim=-1)
        masked_hit = (masked_pred == target).long().sum()
        masked_cnt = sample_size
        loss = masked_token_loss * self.args.masked_token_loss
        logging_output = {
            "sample_size": 1,
            "bsz": sample[target_key]["tokens_target"].size(0),
            "seq_len": sample[target_key]["tokens_target"].size(1)
            * sample[target_key]["tokens_target"].size(0),
            "masked_token_loss": masked_token_loss.data,
            "masked_token_hit": masked_hit.data,
            "masked_token_cnt": masked_cnt,
        }

        if encoder_coord is not None:
            # real = mask + delta
            coord_target = sample[target_key]["coord_target"]
            masked_coord_loss = F.smooth_l1_loss(
                encoder_coord[masked_tokens].view(-1, 3).float(),
                coord_target[masked_tokens].view(-1, 3),
                reduction="mean",
                beta=1.0,
            )
            loss = loss + masked_coord_loss * self.args.masked_coord_loss
            # restore the scale of loss for displaying
            logging_output["masked_coord_loss"] = masked_coord_loss.data

        

        if encoder_distance is not None:
            dist_masked_tokens = masked_tokens
            masked_dist_loss = self.cal_dist_loss(
                sample, encoder_distance, dist_masked_tokens, target_key, normalize=True
            )
            loss = loss + masked_dist_loss * self.args.masked_dist_loss
            logging_output["masked_dist_loss"] = masked_dist_loss.data

        if self.args.x_norm_loss > 0 and x_norm is not None:
            loss = loss + self.args.x_norm_loss * x_norm
            logging_output["x_norm_loss"] = x_norm.data

        
        if self.args.cs_loss > 0:
             # infoNCE:
            # batch_size, num_atoms, dim = encoder_rep_2d.shape
            # sim_matrix = torch.matmul(encoder_rep_2d,encoder_rep_3d.transpose(1, 2)) / self.args.temperature
            # # positive_sim = torch.diagonal(sim_matrix, dim1=-2, dim2=-1).unsqueeze(1)
            # negative_sim = sim_matrix.flatten(0, 1)
            # labels = torch.zeros(batch_size * num_atoms, dtype=torch.long).to(encoder_rep_2d.device)
            # loss_cs = F.cross_entropy(negative_sim, labels, reduction='mean')
            
            # cl_loss = dual_CL(encoder_rep_2d.mean(1), encoder_rep_3d.mean(1), self.args.temperature)
            encoder_rep_2d_cl = encoder_rep_2d.reshape(-1,encoder_rep_2d.size(-1))
            encoder_rep_3d_cl = encoder_rep_3d.reshape(-1,encoder_rep_3d.size(-1))
            cl_loss = dual_CL(encoder_rep_2d_cl, encoder_rep_3d_cl, self.args.temperature)

            loss = loss + self.args.cs_loss * cl_loss
            logging_output["cs_loss"] = cl_loss.data

        if self.args.nf_loss > 0:
            loss_node_feat = stable_mse_loss(x_2d, x_2d_hat) + stable_mse_loss(x_3d, x_3d_hat)
            loss = loss + self.args.nf_loss * loss_node_feat
            logging_output["node_feat_loss"] = loss_node_feat.data

        if self.args.rec_loss > 0:
            # loss_rec_mol = self.criterion(encoder_rep_2d, decoder_mol_rep_3dto2d) + self.criterion(encoder_rep_3d, decoder_mol_rep_2dto3d)
            # loss_rec_pair = self.criterion(graph_attn_bias_2d, decoder_attn_bias_3dto2d) + self.criterion(graph_attn_bias_3d, decoder_attn_bias_2dto3d)
            
            loss_rec_mol = stable_mse_loss(encoder_rep_2d, decoder_mol_rep_3dto2d) + stable_mse_loss(encoder_rep_3d, decoder_mol_rep_2dto3d)
            loss_rec_pair = stable_mse_loss(graph_attn_bias_2d, decoder_attn_bias_3dto2d) + stable_mse_loss(graph_attn_bias_3d, decoder_attn_bias_2dto3d)
            
            loss_rec =  loss_rec_mol + loss_rec_pair
            loss = loss + weight_loss_restruct * loss_rec
            logging_output["reconstruction_loss"] = loss_rec.data

        if encoder_stp is not None:
            stp_masked_tokens = masked_tokens
            masked_stp_loss = self.cal_stp_loss(
                sample, encoder_stp, stp_masked_tokens, target_key
            )
            loss = loss + masked_stp_loss * self.args.masked_stp_loss
            logging_output["masked_stp_loss"] = masked_stp_loss.data

        if (
            self.args.delta_pair_repr_norm_loss > 0
            and delta_encoder_pair_rep_norm is not None
        ):
            loss = (
                loss + self.args.delta_pair_repr_norm_loss * delta_encoder_pair_rep_norm
            )
            logging_output[
                "delta_pair_repr_norm_loss"
            ] = delta_encoder_pair_rep_norm.data

        logging_output["loss"] = loss.data
        return loss, 1, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        bsz = sum(log.get("bsz", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        seq_len = sum(log.get("seq_len", 0) for log in logging_outputs)
        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
        metrics.log_scalar("seq_len", seq_len / bsz, 1, round=3)

        masked_loss = sum(log.get("masked_token_loss", 0) for log in logging_outputs)
        metrics.log_scalar(
            "masked_token_loss", masked_loss / sample_size, sample_size, round=3
        )

        masked_acc = sum(
            log.get("masked_token_hit", 0) for log in logging_outputs
        ) / sum(log.get("masked_token_cnt", 0) for log in logging_outputs)
        metrics.log_scalar("masked_acc", masked_acc, sample_size, round=3)

        masked_coord_loss = sum(
            log.get("masked_coord_loss", 0) for log in logging_outputs
        )
        if masked_coord_loss > 0:
            metrics.log_scalar(
                "masked_coord_loss",
                masked_coord_loss / sample_size,
                sample_size,
                round=3,
            )

        masked_dist_loss = sum(
            log.get("masked_dist_loss", 0) for log in logging_outputs
        )
        if masked_dist_loss > 0:
            metrics.log_scalar(
                "masked_dist_loss", masked_dist_loss / sample_size, sample_size, round=3
            )

        x_norm_loss = sum(log.get("x_norm_loss", 0) for log in logging_outputs)
        if x_norm_loss > 0:
            metrics.log_scalar(
                "x_norm_loss", x_norm_loss / sample_size, sample_size, round=3
            )

        delta_pair_repr_norm_loss = sum(
            log.get("delta_pair_repr_norm_loss", 0) for log in logging_outputs
        )
        if delta_pair_repr_norm_loss > 0:
            metrics.log_scalar(
                "delta_pair_repr_norm_loss",
                delta_pair_repr_norm_loss / sample_size,
                sample_size,
                round=3,
            )

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key, normalize=False):
        dist_masked_tokens = masked_tokens # bsz, num_atom
        masked_distance = dist[dist_masked_tokens, :]  # dist: bsz, num_atom, num_atom  masked_distance: num_mask, num_atom
        masked_distance_target = sample[target_key]["distance_target"][dist_masked_tokens]  # num_mask, num_atom
        # padding distance
        nb_masked_tokens = dist_masked_tokens.sum(dim=-1) # [1,2,2,2]] , num_mask=7, bsz=4
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx) # # bsz, num_atom
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0) # num_mask, num_atom
        # repeat = nb_masked_tokens, different repeat times according to num_mask_per_batch
        if normalize:
            masked_distance_target = (
                masked_distance_target.float() - self.dist_mean
            ) / self.dist_std
        masked_dist_loss = F.smooth_l1_loss(
            masked_distance[masked_src_tokens_expanded].view(-1).float(),
            masked_distance_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )
        return masked_dist_loss
    
    def cal_stp_loss(self, sample, dist, masked_tokens, target_key):
        stp_masked_tokens = masked_tokens
        masked_stp = dist[stp_masked_tokens, :]
        masked_stp_target = sample[target_key]["spatial_pos_target"][
            stp_masked_tokens
        ]
        # padding distance
        nb_masked_tokens = stp_masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx)
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        
        masked_stp_loss = F.smooth_l1_loss(
            masked_stp[masked_src_tokens_expanded].view(-1).float(),
            masked_stp_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )
        # masked_stp_loss = F.nll_loss(
        #     F.log_softmax(masked_src_tokens_expanded, dim=-1, dtype=torch.float32),
        #     masked_stp_target[masked_src_tokens_expanded].view(-1),
        #     ignore_index=self.padding_idx,
        #     reduction="mean",
        # )
        return masked_stp_loss