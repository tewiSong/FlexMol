# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from functools import lru_cache

import numpy as np
import torch
from unicore.data import Dictionary
from unicore.data import BaseWrapperDataset
from . import data_utils


class MaskPointsDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        coord_dataset: torch.utils.data.Dataset,
        # stw: 2d
        # edge_index: torch.utils.data.Dataset,
        # edge_feat: torch.utils.data.Dataset,
        adj_tensor:  torch.utils.data.Dataset,
        edge_input: torch.utils.data.Dataset,
        spatial_pos: torch.utils.data.Dataset,
        # 
        vocab: Dictionary,
        pad_idx: int,
        mask_idx: int,
        noise_type: str,
        noise: float = 1.0,
        seed: int = 1,
        mask_prob: float = 0.15,
        leave_unmasked_prob: float = 0.1,
        random_token_prob: float = 0.1,
    ):
        
        # expand_dataset = MaskPointsDataset(
        #     token_dataset,
        #     coord_dataset,
        #     dictionary,
        #     pad_idx=dictionary.pad(),
        #     mask_idx=mask_idx,
        #     noise_type=noise_type,
        #     noise=noise,
        #     seed=mask_seed,
        #     mask_prob=mask_prob,
        #     leave_unmasked_prob=0.1,
        #     random_token_prob=0.1,
        # )
        assert 0.0 < mask_prob < 1.0
        assert 0.0 <= random_token_prob <= 1.0
        assert 0.0 <= leave_unmasked_prob <= 1.0
        assert random_token_prob + leave_unmasked_prob <= 1.0

        self.dataset = dataset
        self.coord_dataset = coord_dataset
        self.vocab = vocab
        # stw: add 2d
        # self.edge_index = edge_index
        # self.edge_feat = edge_feat
        self.adj_tensor = adj_tensor
        self.edge_input = edge_input
        self.spatial_pos = spatial_pos
        #
        self.pad_idx = pad_idx
        self.mask_idx = mask_idx
        self.noise_type = noise_type
        self.noise = noise
        self.seed = seed
        self.mask_prob = mask_prob
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob

        if random_token_prob > 0.0:
            weights = np.ones(len(self.vocab))
            weights[vocab.special_index()] = 0
            self.weights = weights / weights.sum()

        self.epoch = None
        if self.noise_type == "trunc_normal":
            self.noise_f = lambda num_mask: np.clip(
                np.random.randn(num_mask, 3) * self.noise,
                a_min=-self.noise * 2.0,
                a_max=self.noise * 2.0,
            )
        elif self.noise_type == "normal":
            self.noise_f = lambda num_mask: np.random.randn(num_mask, 3) * self.noise
        elif self.noise_type == "uniform":
            self.noise_f = lambda num_mask: np.random.uniform(
                low=-self.noise, high=self.noise, size=(num_mask, 3)
            )
        else:
            self.noise_f = lambda num_mask: 0.0

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.coord_dataset.set_epoch(epoch)
        self.dataset.set_epoch(epoch)
        self.epoch = epoch

    def __getitem__(self, index: int):
        return self.__getitem_cached__(self.epoch, index)

    @lru_cache(maxsize=16)
    def __getitem_cached__(self, epoch: int, index: int):
        ret = {}
        with data_utils.numpy_seed(self.seed, epoch, index):
            item = self.dataset[index] # tensor([ 4,  4,  4,  4,  4,  4,  4,  4,  4, 10,  5,  5,  6,  6,  6])
            coord = self.coord_dataset[index]
            sz = len(item)
            # don't allow empty sequence
            assert sz > 0
            # decide elements to mask
            num_mask = int(
                # add a random number for probabilistic rounding
                self.mask_prob * sz
                + np.random.rand()
            )
            mask_idc = np.random.choice(sz, num_mask, replace=False) # array([0, 7])
            mask = np.full(sz, False) # array([False, False, False, False, False, False, False, False, False, False, False, False, False, False, False])
            mask[mask_idc] = True # array([ True, False, False, False, False, False, False,  True, False, False, False, False, False, False, False])
            ret["targets"] = np.full(len(mask), self.pad_idx)
            ret["targets"][mask] = item[mask]
            ret["targets"] = torch.from_numpy(ret["targets"]).long()

            # stw: add 2d
            # masked_edge_index = self.edge_index[index][:, np.isin(self.edge_index[index][0], mask_idc) | np.isin(self.edge_index[index][1], mask_idc)]
            # masked_edge_feat = self.edge_feat[index][np.isin(self.edge_index[index][0], mask_idc) | np.isin(self.edge_index[index][1], mask_idc)]
            # masked_adj_tensor = self.adj_tensor[index][mask][:, mask]
            # masked_edge_input = self.edge_input[index][mask][:, mask]

            # decide unmasking and random replacement
            rand_or_unmask_prob = self.random_token_prob + self.leave_unmasked_prob
            if rand_or_unmask_prob > 0.0:
                rand_or_unmask = mask & (np.random.rand(sz) < rand_or_unmask_prob)
                if self.random_token_prob == 0.0:
                    unmask = rand_or_unmask
                    rand_mask = None
                elif self.leave_unmasked_prob == 0.0:
                    unmask = None
                    rand_mask = rand_or_unmask
                else:
                    unmask_prob = self.leave_unmasked_prob / rand_or_unmask_prob
                    decision = np.random.rand(sz) < unmask_prob
                    unmask = rand_or_unmask & decision
                    rand_mask = rand_or_unmask & (~decision)
            else:
                unmask = rand_mask = None

            if unmask is not None:
                mask = mask ^ unmask

            # stw: add 2d
            # mask_idx = np.where(mask)[0]
            # mask_et = np.isin(self.edge_index[index][0], list(mask_idx)) | np.isin(self.edge_index[index][1], list(mask_idx))
            # new_edge_index = self.edge_index[index][:, ~mask_et]
            # valid_mask = ~mask[self.edge_index[index]]
            # valid_edges = np.all(valid_mask, axis=0)
            # new_edge_index = self.edge_index[index][:, valid_edges]
            # new_edge_feat = self.edge_feat[index][valid_edges, :]

            # new_mask = ~mask
            # new_adj_tensor = self.adj_tensor[index][new_mask][:, new_mask]
            # new_edge_input = self.edge_input[index][new_mask][:, new_mask]

            n_atom = self.adj_tensor[index].size(0)
            # mask_tensor = np.ones((n_atom, n_atom), dtype=bool)

            # mask_tensor[~mask, :] = False
            # mask_tensor[:, ~mask] = False
            # mask_tensor = np.expand_dims(mask_tensor, axis=-1)
            # new_adj_tensor = self.adj_tensor[index]
            # # new_adj_tensor[~mask_tensor] = 0
            # new_adj_tensor = new_adj_tensor * mask_tensor
            # padded_adj_tensor = torch.zeros(n_atom+2, n_atom+2, 3)
            # padded_adj_tensor[1:-1, 1:-1, :] = new_adj_tensor

            # mask_matrix = mask.unsqueeze(1) & mask.unsqueeze(0)
            # updated_adj_tensor = self.adj_tensor[index].clone()
            # updated_adj_tensor[mask_matrix, :] = 0
            # padded_adj_tensor = torch.zeros(n_atom+2, n_atom+2, 3)
            # padded_adj_tensor[1:-1, 1:-1, :] = updated_adj_tensor

            mask_matrix = mask[:, None] & mask[None, :]
    
            updated_adj_tensor = self.adj_tensor[index].clone()
            updated_adj_tensor[mask_matrix, :] = 0

            updated_edge_input = self.edge_input[index].clone()
            updated_edge_input[mask_matrix, :, :] = 0

            updated_spatial_pos = self.spatial_pos[index].clone()
            updated_spatial_pos[mask] = 0
    
            #  to (n_atom+2, n_atom+2, n_d, 3)
            padded_adj_tensor = torch.zeros(n_atom+2, n_atom+2, 3)
            padded_adj_tensor[1:-1, 1:-1, :] = updated_adj_tensor

            n_d = self.edge_input[index].size(-2)
            padded_edge_input = torch.zeros(n_atom+2, n_atom+2, n_d, 3)
            padded_edge_input[1:-1, 1:-1, :, :] = updated_edge_input

            padded_spatial_pos = torch.zeros(n_atom+2, n_atom+2)
            padded_spatial_pos[1:-1, 1:-1] = updated_spatial_pos
  
            #

            new_item = np.copy(item)
            new_item[mask] = self.mask_idx

            num_mask = mask.astype(np.int32).sum()
            new_coord = np.copy(coord)
            new_coord[mask, :] += self.noise_f(num_mask)

            if rand_mask is not None:
                num_rand = rand_mask.sum()
                if num_rand > 0:
                    new_item[rand_mask] = np.random.choice(
                        len(self.vocab),
                        num_rand,
                        p=self.weights,
                    )
            ret["atoms"] = torch.from_numpy(new_item).long()
            ret["coordinates"] = torch.from_numpy(new_coord).float()
            # ret["edge_index"] = new_edge_index.long()
            # ret["edge_feat"] = new_edge_feat.long()
            ret['adj_tensor'] = padded_adj_tensor.long()
            ret['edge_input'] = padded_edge_input.long()
            ret['spatial_pos'] = padded_spatial_pos.long()
            return ret


