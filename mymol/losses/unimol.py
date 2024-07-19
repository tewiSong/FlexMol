# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
# from unicore import metrics
# from unicore.losses import UnicoreLoss, register_loss
# import pytorch_lightning as pl
from mymol.models import utils
# from pytorch_lightning import LightningModule
from torch import nn
from torch.optim import AdamW


# @register_loss("unimol")
class UniMolLoss(nn.Module):
    def __init__(self, dictionary, seed, args):
        super().__init__()
        self.padding_idx = dictionary.pad()
        self.seed = seed
        self.dist_mean = 6.312581655060595
        self.dist_std = 3.3899264663911888
        self.args = args

    def forward(self, loss_input, sample, masked_tokens, reduce=True):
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
            logits_encoder,
            encoder_distance,
            encoder_coord,
            x_norm,
            delta_encoder_pair_rep_norm,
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

    # def training_epoch_end(self, outs):
    #     utils.epoch_wrapup(self)

    # def validation_step(self, batch, batch_idx):
    #     utils.set_task(self)
    #     output = self(batch)

    # def validation_epoch_end(self, outs):
    #     utils.epoch_wrapup(self)

    # def test_step(self, batch, batch_idx):
    #     utils.set_task(self)
    #     output = self(batch)
    #     ret = dict()

    #     # if self.hparams.config["loss_names"]["vqa"] > 0:
    #     #     ret.update(objectives.vqa_test_step(self, batch, output))

    #     return ret

    # def test_epoch_end(self, outs):
    #     model_name = self.hparams.config["load_path"].split("/")[-1][:-5]

    #     if self.hparams.config["loss_names"]["vqa"] > 0:
    #         objectives.vqa_test_wrapup(outs, model_name, self.hparams.config["log_dir"])
    #     utils.epoch_wrapup(self)

    # def configure_optimizers(self):
    #     optimizer = AdamW(
    #         self.model.parameters(),
    #         lr=self.hparams.lr,
    #         weight_decay=self.hparams.weight_decay,
    #     )

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key, normalize=False):
        dist_masked_tokens = masked_tokens
        masked_distance = dist[dist_masked_tokens, :]
        masked_distance_target = sample[target_key]["distance_target"][
            dist_masked_tokens
        ]
        # padding distance
        nb_masked_tokens = dist_masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx)
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        #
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


# @register_loss("unimol_infer")
class UniMolInferLoss(nn.Module):
    def __init__(self, task):
        # super().__init__(task)
        super(UniMolLoss, self).__init__()
        self.padding_idx = task.dictionary.pad()
        self.bos_idx = task.dictionary.bos()
        self.eos_idx = task.dictionary.eos()

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        input_key = "net_input"
        target_key = "target"
        src_tokens = sample[input_key]["src_tokens"]
        token_mask = (src_tokens.ne(self.padding_idx) & src_tokens.ne(self.bos_idx) & src_tokens.ne(self.eos_idx))
        (
            encoder_rep,
            encoder_pair_rep,
        ) = model(**sample[input_key], features_only=True)
        sample_size = sample[input_key]["src_tokens"].size(0)
        encoder_rep_list = []
        encoder_pair_rep_list = []
        if 'pdb_id' in sample[target_key].keys():
            name_key = 'pdb_id'
        elif 'smi_name' in sample[target_key].keys():
            name_key = 'smi_name'
        else:
            raise NotImplementedError("No name key in the original data")

        for i in range(sample_size):  # rm padding bos eos token
            encoder_rep_list.append(encoder_rep[i][token_mask[i]].data.cpu().numpy())
            encoder_pair_rep_list.append(encoder_pair_rep[i][token_mask[i], :][:, token_mask[i]].data.cpu().numpy())
        logging_output = {
                "mol_repr_cls": encoder_rep[:, 0, :].data.cpu().numpy(),  # get cls token
                "atom_repr": encoder_rep_list,
                "pair_repr": encoder_pair_rep_list,
                "data_name": sample[target_key][name_key],
                "bsz": sample[input_key]["src_tokens"].size(0),
            }
        return 0, sample_size, logging_output
