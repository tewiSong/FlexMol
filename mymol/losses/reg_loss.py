# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
# from unicore.losses import UnicoreLoss, register_loss
from torch import nn


# @register_loss("finetune_mse")
class FinetuneMSELoss(nn.Module):
    def __init__(self, mean, std, args):
        super().__init__()
        self.mean = mean
        self.std = std
        self.args = args

    def forward(self, output, sample, reduce=True, is_training=False):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        # net_output = model(
        #     **sample["net_input"],
        #     features_only=True,
        #     classification_head_name=self.args.classification_head_name,
        # )
        # reg_output = net_output[0]
        loss = self.compute_loss(output, sample, reduce=reduce)
        sample_size = sample["target"]["finetune_target"].size(0)
        if not is_training:
            if self.mean and self.std:
                targets_mean = torch.tensor(self.mean, device=output.device)
                targets_std = torch.tensor(self.std, device=output.device)
                output = output * targets_std + targets_mean
            logging_output = {
                "loss": loss.data,
                "predict": output.view(-1, self.args.num_classes).data,
                "target": sample["target"]["finetune_target"]
                .view(-1, self.args.num_classes)
                .data,
                "smi_name": sample["smi_name"],
                "sample_size": sample_size,
                "num_task": self.args.num_classes,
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

    def compute_loss(self, net_output, sample, reduce=True):
        # Enforce strict regression contract: predictions must be [B, num_classes]
        predicts = net_output
        # Debug: log raw target shape once per run to pinpoint mismatch source
        import logging
        raw_tgt = sample["target"]["finetune_target"]
        try:
            if not hasattr(self, "_logged_target_shape_once"):
                logging.info(
                    f"reg_loss: raw target shape={tuple(raw_tgt.shape)}; predicts shape={tuple(predicts.shape)}"
                )
                self._logged_target_shape_once = True
        except Exception:
            pass
        if predicts.dim() != 2:
            raise ValueError(
                f"FinetuneSmoothMAELoss expects preds [B,num_classes], got {predicts.shape}"
            )
        if predicts.size(-1) != self.args.num_classes:
            raise ValueError(
                f"Pred classes mismatch: got {predicts.size(-1)}, expected {self.args.num_classes}"
            )
        predicts = predicts.float()
        targets = sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
        if predicts.size(0) != targets.size(0):
            raise ValueError(
                f"Batch mismatch between preds and targets: preds {predicts.size()} vs targets {targets.size()}"
            )
        if self.mean and self.std:
            targets_mean = torch.tensor(self.mean, device=targets.device)
            targets_std = torch.tensor(self.std, device=targets.device)
            targets = (targets - targets_mean) / targets_std
        loss = F.mse_loss(
            predicts,
            targets,
            reduction="sum" if reduce else "none",
        )
        return loss

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid",conf_size=11) -> None:
        """Aggregate logging outputs from data parallel training."""
        # loss_sum = sum(log['loss'] for log in logging_outputs)
        sample_size = sum(log['sample_size'] for log in logging_outputs)
        # we divide by log(2) to convert the loss from base e to base 2
  
        if "valid" in split or "test" in split:
            predicts = torch.cat([log['predict'] for log in logging_outputs], dim=0)
            if predicts.size(-1) == 1:
                # single label regression task, add aggregate acc and loss score
                targets = torch.cat(
                    [log['target'] for log in logging_outputs], dim=0
                )
                smi_list = [
                    item for log in logging_outputs for item in log['smi_name']
                ]
                df = pd.DataFrame(
                    {
                        "predict": predicts.view(-1).cpu(),
                        "target": targets.view(-1).cpu(),
                        "smi": smi_list,
                    }
                )
                mae = np.abs(df["predict"] - df["target"]).mean()
                mse = ((df["predict"] - df["target"]) ** 2).mean()
                df = df.groupby("smi").mean()
                agg_mae = np.abs(df["predict"] - df["target"]).mean()
                agg_mse = ((df["predict"] - df["target"]) ** 2).mean()

             
                return np.sqrt(agg_mse)
    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return is_train


# @register_loss("finetune_mae")
class FinetuneMAELoss(FinetuneMSELoss):
    def __init__(self, mean, std, args):
        super().__init__()
        self.mean = mean
        self.std = std
        self.args = args

    def compute_loss(self, net_output, sample, reduce=True):
        predicts = net_output
        if predicts.dim() != 2:
            raise ValueError(
                f"FinetuneMAELoss expects preds [B,num_classes], got {predicts.shape}"
            )
        if predicts.size(-1) != self.args.num_classes:
            raise ValueError(
                f"Pred classes mismatch: got {predicts.size(-1)}, expected {self.args.num_classes}"
            )
        predicts = predicts.float()
        targets = sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
        if predicts.size(0) != targets.size(0):
            raise ValueError(
                f"Batch mismatch between preds and targets: preds {predicts.size()} vs targets {targets.size()}"
            )
        if self.mean and self.std:
            targets_mean = torch.tensor(self.mean, device=targets.device)
            targets_std = torch.tensor(self.std, device=targets.device)
            targets = (targets - targets_mean) / targets_std
        loss = F.l1_loss(
            predicts,
            targets,
            reduction="sum" if reduce else "none",
        )
        return loss


# @register_loss("finetune_smooth_mae")
class FinetuneSmoothMAELoss(FinetuneMSELoss):
    def __init__(self, mean, std, args):
        super().__init__(mean, std, args)
        self.mean = mean
        self.std = std
        self.args = args

    def compute_loss(self, net_output, sample, reduce=True):
        predicts = net_output
        if predicts.dim() != 2:
            raise ValueError(
                f"FinetuneMSELoss expects preds [B,num_classes], got {predicts.shape}"
            )
        if predicts.size(-1) != self.args.num_classes:
            raise ValueError(
                f"Pred classes mismatch: got {predicts.size(-1)}, expected {self.args.num_classes}"
            )
        predicts = predicts.float()
        targets = sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
        if predicts.size(0) != targets.size(0):
            raise ValueError(
                f"Batch mismatch between preds and targets: preds {predicts.size()} vs targets {targets.size()}"
            )
        if self.mean and self.std:
            targets_mean = torch.tensor(self.mean, device=targets.device)
            targets_std = torch.tensor(self.std, device=targets.device)
            targets = (targets - targets_mean) / targets_std
        loss = F.smooth_l1_loss(
            predicts,
            targets,
            reduction="sum" if reduce else "none",
        )

        return loss

    def reduce_metrics(self, logging_outputs, split="valid", conf_size=11):
        loss_sum = sum(log['loss'].float().cpu() for log in logging_outputs)
        sample_size = sum(log['sample_size'] for log in logging_outputs)
        loss_avg = loss_sum / sample_size / math.log(2)
        print(f"{split} loss: {loss_avg:.4f}")

        if "valid" in split or "test" in split:
            num_task = logging_outputs[0]['predict'].shape[-1]

            y_true = torch.cat([log['target'] for log in logging_outputs], dim=0)
            y_pred = torch.cat([log['predict'] for log in logging_outputs], dim=0)

            y_true = y_true.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
            y_pred = y_pred.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)

            # 计算每个目标的 MAE
            target_maes = []
            for i in range(num_task):
                target_mae = np.abs(y_pred[:, i] - y_true[:, i]).mean()
                target_maes.append(target_mae)

            return target_maes
            
            # means = np.array(self.mean)
            # stds = np.array(self.std)

            # y_pred = y_pred * stds + means
            # y_true = y_true * stds + means

            # for i in range(num_task):
            #     target_mae = np.abs(y_pred[:, i] - y_true[:, i]).mean()
            #     target_maes.append(target_mae)
            # return target_maes

# class FinetuneSmoothMAELoss(FinetuneMSELoss):
#     def __init__(self, mean, std, args):
#         super().__init__(mean, std, args)

#     def compute_loss(self, net_output, sample, reduce=True):
#         predicts = net_output.view(-1, self.args.num_classes).float()
#         targets = (
#             sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
#         )
#         if self.mean and self.std:
#             targets_mean = torch.tensor(self.mean, device=targets.device)
#             targets_std = torch.tensor(self.std, device=targets.device)
#             targets = (targets - targets_mean) / targets_std
#         loss = F.l1_loss(
#             predicts,
#             targets,
#             reduction="sum" if reduce else "none",
#         )
#         return loss

#     def reduce_metrics(self, logging_outputs, split="valid", conf_size=11):
#         loss_sum = sum(log['loss'].float().cpu() for log in logging_outputs)
#         sample_size = sum(log['sample_size'] for log in logging_outputs)
#         loss_avg = loss_sum / sample_size / math.log(2)
#         print(f"{split} loss: {loss_avg:.4f}")

#         if "valid" in split or "test" in split:
#             num_task = logging_outputs[0]['predict'].shape[-1]

#             y_true = torch.cat([log['target'] for log in logging_outputs], dim=0)
#             y_pred = torch.cat([log['predict'] for log in logging_outputs], dim=0)

#             y_true = y_true.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
#             y_pred = y_pred.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)

#             # 计算每个目标的 MAE
#             target_maes = []
#             for i in range(num_task):
#                 target_mae = np.abs(y_pred[:, i] - y_true[:, i]).mean()
#                 target_maes.append(target_mae)

#             return target_maes

# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# import math
# import torch
# import torch.nn.functional as F
# import pandas as pd
# import numpy as np
# # from unicore.losses import UnicoreLoss, register_loss
# from torch import nn


# # @register_loss("finetune_mse")
# class FinetuneMSELoss(nn.Module):
#     def __init__(self, mean, std, args):
#         super().__init__()
#         self.mean = mean
#         self.std = std
#         self.args = args

#     def forward(self, output, sample, reduce=True, is_training=False):
#         """Compute the loss for the given sample.

#         Returns a tuple with three elements:
#         1) the loss
#         2) the sample size, which is used as the denominator for the gradient
#         3) logging outputs to display while training
#         """
#         # net_output = model(
#         #     **sample["net_input"],
#         #     features_only=True,
#         #     classification_head_name=self.args.classification_head_name,
#         # )
#         # reg_output = net_output[0]
#         loss = self.compute_loss(output, sample, reduce=reduce)
#         sample_size = sample["target"]["finetune_target"].size(0)
#         if not is_training:
#             if self.mean and self.std:
#                 targets_mean = torch.tensor(self.mean, device=output.device)
#                 targets_std = torch.tensor(self.std, device=output.device)
#                 output = output * targets_std + targets_mean
#             logging_output = {
#                 "loss": loss.data,
#                 "predict": output.view(-1, self.args.num_classes).data,
#                 "target": sample["target"]["finetune_target"]
#                 .view(-1, self.args.num_classes)
#                 .data,
#                 "smi_name": sample["smi_name"],
#                 "sample_size": sample_size,
#                 "num_task": self.args.num_classes,
#                 "conf_size": self.args.conf_size,
#                 "bsz": sample["target"]["finetune_target"].size(0),
#             }
#         else:
#             logging_output = {
#                 "loss": loss.data,
#                 "sample_size": sample_size,
#                 "bsz": sample["target"]["finetune_target"].size(0),
#             }
#         return loss, sample_size, logging_output

#     def compute_loss(self, net_output, sample, reduce=True):
#         predicts = net_output.view(-1, self.args.num_classes).float()
#         targets = (
#             sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
#         )
#         if self.mean and self.std:
#             targets_mean = torch.tensor(self.mean, device=targets.device)
#             targets_std = torch.tensor(self.std, device=targets.device)
#             targets = (targets - targets_mean) / targets_std
#         loss = F.mse_loss(
#             predicts,
#             targets,
#             reduction="sum" if reduce else "none",
#         )
#         return loss

#     @staticmethod
#     def reduce_metrics(logging_outputs, split="valid",conf_size=11) -> None:
#         """Aggregate logging outputs from data parallel training."""
#         # loss_sum = sum(log['loss'] for log in logging_outputs)
#         sample_size = sum(log['sample_size'] for log in logging_outputs)
#         # we divide by log(2) to convert the loss from base e to base 2
  
#         if "valid" in split or "test" in split:
#             predicts = torch.cat([log['predict'] for log in logging_outputs], dim=0)
#             if predicts.size(-1) == 1:
#                 # single label regression task, add aggregate acc and loss score
#                 targets = torch.cat(
#                     [log['target'] for log in logging_outputs], dim=0
#                 )
#                 smi_list = [
#                     item for log in logging_outputs for item in log['smi_name']
#                 ]
#                 df = pd.DataFrame(
#                     {
#                         "predict": predicts.view(-1).cpu(),
#                         "target": targets.view(-1).cpu(),
#                         "smi": smi_list,
#                     }
#                 )
#                 mae = np.abs(df["predict"] - df["target"]).mean()
#                 mse = ((df["predict"] - df["target"]) ** 2).mean()
#                 df = df.groupby("smi").mean()
#                 agg_mae = np.abs(df["predict"] - df["target"]).mean()
#                 agg_mse = ((df["predict"] - df["target"]) ** 2).mean()

             
#                 return np.sqrt(agg_mse)
#     @staticmethod
#     def logging_outputs_can_be_summed(is_train) -> bool:
#         """
#         Whether the logging outputs returned by `forward` can be summed
#         across workers prior to calling `reduce_metrics`. Setting this
#         to True will improves distributed training speed.
#         """
#         return is_train


# # @register_loss("finetune_mae")
# class FinetuneMAELoss(FinetuneMSELoss):
#     def __init__(self, mean, std, args):
#         super().__init__()
#         self.mean = mean
#         self.std = std
#         self.args = args

#     def compute_loss(self, net_output, sample, reduce=True):
#         predicts = net_output.view(-1, self.args.num_classes).float()
#         targets = (
#             sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
#         )
#         if self.mean and self.std:
#             targets_mean = torch.tensor(self.mean, device=targets.device)
#             targets_std = torch.tensor(self.std, device=targets.device)
#             targets = (targets - targets_mean) / targets_std
#         loss = F.l1_loss(
#             predicts,
#             targets,
#             reduction="sum" if reduce else "none",
#         )
#         return loss


# # @register_loss("finetune_smooth_mae")
# class FinetuneSmoothMAELoss(FinetuneMSELoss):
#     def __init__(self, mean, std, args):
#         super().__init__(mean, std, args)



#     def compute_loss(self, net_output, sample, reduce=True):
#         predicts = net_output.view(-1, self.args.num_classes).float()
#         targets = (
#             sample["target"]["finetune_target"].view(-1, self.args.num_classes).float()
#         )
#         if self.mean and self.std:
#             targets_mean = torch.tensor(self.mean, device=targets.device)
#             targets_std = torch.tensor(self.std, device=targets.device)
#             targets = (targets - targets_mean) / targets_std
#         loss = F.smooth_l1_loss(
#             predicts,
#             targets,
#             reduction="sum" if reduce else "none",
#         )

#         return loss

    
#     def reduce_metrics(self, logging_outputs, split="valid", conf_size=11):
#         loss_sum = sum(log['loss'].float().cpu() for log in logging_outputs)
#         sample_size = sum(log['sample_size'] for log in logging_outputs)
#         loss_avg = loss_sum / sample_size / math.log(2)
#         print(f"{split} loss: {loss_avg:.4f}")

#         if "valid" in split or "test" in split:
#             num_task = logging_outputs[0]['predict'].shape[-1]

#             y_true = torch.cat([log['target'] for log in logging_outputs], dim=0)
#             y_pred = torch.cat([log['predict'] for log in logging_outputs], dim=0)

#             y_true = y_true.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
#             y_pred = y_pred.view(-1, conf_size, num_task).cpu().numpy().mean(axis=1)
            
#             agg_mae = np.abs(y_pred - y_true).mean(axis=0).mean(axis=0)
            
#             return agg_mae
     
