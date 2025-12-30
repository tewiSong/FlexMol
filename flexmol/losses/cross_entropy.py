# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np
import warnings
from torch import nn


class FinetuneCrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, output, sample, reduce=True, is_training=False):
        """Compute the loss for the given sample.
        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        loss = self.compute_loss(output, sample, reduce=reduce)
        sample_size = sample["target"]["finetune_target"].size(0)
        if not is_training:
            probs = F.softmax(output.float(), dim=-1).view(
                -1, output.size(-1)
            )
            logging_output = {
                "loss": loss.data,
                "prob": probs.data,
                "target": sample["target"]["finetune_target"].view(-1).data,
                "smi_name": sample["smi_name"],
                "sample_size": sample_size,
                "bsz": sample["target"]["finetune_target"].size(0),
            }
        else:
            logging_output = {
                "loss": loss.data,
                "sample_size": sample_size,
                "bsz": sample["target"]["finetune_target"].size(0),
            }
        return loss, sample_size, logging_output

    def compute_loss(self, net_output, sample, reduce=True):
        lprobs = F.log_softmax(net_output.float(), dim=-1)
        lprobs = lprobs.view(-1, lprobs.size(-1))
        targets = sample["target"]["finetune_target"].view(-1)
        loss = F.nll_loss(
            lprobs,
            targets,
            reduction="sum" if reduce else "none",
        )
        return loss

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid", conf_size=11):
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log['loss'] for log in logging_outputs)
        sample_size = sum(log['sample_size'] for log in logging_outputs)
        if "valid" in split or "test" in split:
            acc_sum = sum(
                sum(log['prob'].argmax(dim=-1) == log.get("target"))
                for log in logging_outputs
            )
            probs = torch.cat([log['prob'] for log in logging_outputs], dim=0)
            
            if probs.size(-1) == 2:
                # binary classification task, add auc score
                targets = torch.cat(
                    [log['target'] for log in logging_outputs], dim=0
                )
                smi_list = [
                    item for log in logging_outputs for item in log['smi_name']
                ]
                df = pd.DataFrame(
                    {
                        "probs": probs[:, 1].cpu(),
                        "targets": targets.cpu(),
                        "smi": smi_list,
                    }
                )
                auc = roc_auc_score(df["targets"], df["probs"])
                df = df.groupby("smi").mean()
                agg_auc = roc_auc_score(df["targets"], df["probs"])
                return agg_auc

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        return is_train


class MultiTaskBCELoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

    def forward(self, output, sample, reduce=True, is_training=False):
        is_valid = sample["target"]["finetune_target"] > -0.5
        loss = self.compute_loss(
            output, sample, reduce=reduce, is_valid=is_valid
        )
        sample_size = sample["target"]["finetune_target"].size(0)
        if not is_training:
            probs = torch.sigmoid(output.float()).view(-1, output.size(-1))
            logging_output = {
                "loss": loss.data,
                "prob": probs.data,
                "target": sample["target"]["finetune_target"].view(-1).data,
                "num_task": self.args.num_classes,
                "sample_size": sample_size,
                "conf_size": self.args.conf_size,
                "bsz": sample["target"]["finetune_target"].size(0),
            }
        else:
            logging_output = {
                "loss": loss.data,
                "sample_size": sample_size,
                "bsz": sample["target"]["finetune_target"].size(0),
            }
        return loss, sample_size, logging_output

    def compute_loss(self, net_output, sample, reduce=True, is_valid=None):
        pred = net_output[is_valid].float()
        targets = sample["target"]["finetune_target"][is_valid].float()
        loss = F.binary_cross_entropy_with_logits(
            pred,
            targets,
            reduction="sum" if reduce else "none",
        )
        return loss

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid", conf_size=11):
        loss_sum = sum(log['loss'].float().cpu() for log in logging_outputs)
        sample_size = sum(log['sample_size'] for log in logging_outputs)
        loss_avg = loss_sum / sample_size / math.log(2)
        if "valid" in split or "test" in split:
            agg_auc_list = []
            num_task = logging_outputs[0]['num_task']
            conf_size = logging_outputs[0]['conf_size']
            y_true = (
                torch.cat([log['target'] for log in logging_outputs], dim=0)
                .view(-1, conf_size, num_task)
                .cpu()
                .numpy()
                .mean(axis=1)
            )
            y_pred = (
                torch.cat([log['prob'] for log in logging_outputs], dim=0)
                .view(-1, conf_size, num_task)
                .cpu()
                .numpy()
                .mean(axis=1)
            )
            for i in range(y_true.shape[1]):
                if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == 0) > 0:
                    is_labeled = y_true[:, i] > -0.5
                    agg_auc_list.append(
                        roc_auc_score(y_true[is_labeled, i], y_pred[is_labeled, i])
                    )
            if len(agg_auc_list) == 0:
                raise RuntimeError("No positively labeled data available.")
            agg_auc = sum(agg_auc_list) / len(agg_auc_list)
            return agg_auc

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        return is_train
