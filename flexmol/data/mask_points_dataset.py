# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from functools import lru_cache

import numpy as np
import torch
import copy
from .flexmol_datasets import Dictionary
from .flexmol_datasets import BaseWrapperDataset
from . import data_utils


# Noise functions
def trunc_normal_noise(noise, num_mask):
    return np.clip(
        np.random.randn(num_mask, 3) * noise,
        a_min=-noise * 2.0,
        a_max=noise * 2.0,
    )

def normal_noise(noise, num_mask):
    return np.random.randn(num_mask, 3) * noise

def uniform_noise(noise, num_mask):
    return np.random.uniform(
        low=-noise, high=noise, size=(num_mask, 3)
    )

def zero_noise(num_mask):
    return 0.0


class BaseDatasetWrapper(torch.utils.data.Dataset):
    """Base wrapper for simple datasets"""
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch, **unused):
        pass  


class MaskPointsDataset(BaseWrapperDataset):
    """Main mask points dataset for 2D+3D training"""
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        coord_dataset: torch.utils.data.Dataset,
        # 2D features
        node_feat_dataset: torch.utils.data.Dataset,
        in_degree_dataset: torch.utils.data.Dataset,
        edge_input: torch.utils.data.Dataset,
        spatial_pos: torch.utils.data.Dataset,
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
        super().__init__(dataset)
        self.coord_dataset = coord_dataset
        self.vocab = vocab
        # 2D features
        self.node_feat = node_feat_dataset
        self.in_degree =  in_degree_dataset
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
        self._cache = {}

        if random_token_prob > 0.0:
            weights = np.ones(len(self.vocab))
            weights[vocab.special_index()] = 0
            self.weights = weights / weights.sum()

        # Assign the appropriate function based on noise_type
        if self.noise_type == "trunc_normal":
            self.noise_f = trunc_normal_noise
        elif self.noise_type == "normal":
            self.noise_f = normal_noise
        elif self.noise_type == "uniform":
            self.noise_f = uniform_noise
        else:
            self.noise_f = zero_noise

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.coord_dataset.set_epoch(epoch)
        self._cache = {}

    def __getitem__(self, index: int):
        cache_key = (index, self.epoch)
        if cache_key in self._cache:
            # Return a DEEP copy to prevent downstream poisoning of the cache
            return copy.deepcopy(self._cache[cache_key])
        res = self.__getitem_cached__(self.epoch, index)
        self._cache[cache_key] = res
        return copy.deepcopy(res)

    def __getitem_cached__(self, epoch: int, index: int):
        ret = {}
        with data_utils.numpy_seed(self.seed, epoch, index):
            item = self.dataset[index] # tensor([ 4,  4,  4,  4,  4,  4,  4,  4,  4, 10,  5,  5,  6,  6,  6])
            # Ensure item is a numpy array of integers
            if isinstance(item, torch.Tensor):
                item = item.cpu().numpy()
            elif not isinstance(item, np.ndarray):
                item = np.array(item)
            # Convert to integers if needed (handle string tokens)
            if item.dtype == object or item.dtype.kind in ['U', 'S']:
                # If item contains strings, try to convert using dictionary
                item = np.array([self.vocab.index(token) if isinstance(token, str) else int(token) for token in item])
            else:
                item = item.astype(np.int64)
            
            coord = self.coord_dataset[index]
            sz = len(item)

            # Root cause fix: KeyDataset cache was removed. Now enforce strict alignment
            # across ALL input modalities. If this fails, investigate the data pipeline.
            assert len(item) == len(coord), f"Alignment Error at index {index}: tokens({len(item)}) != coords({len(coord)})"
            assert len(item) == self.node_feat[index].shape[0], f"Alignment Error at index {index}: tokens({len(item)}) != node_feat({self.node_feat[index].shape[0]})"
            
            # don't allow empty sequence
            assert sz > 0
            # decide elements to mask
            num_mask = int(
                # add a random number for probabilistic rounding
                self.mask_prob * sz
                + np.random.rand()
            )
            mask_idc = np.random.choice(sz, num_mask, replace=False)
            mask = np.full(sz, False, dtype=bool)
            mask[mask_idc] = True
            
            ret["targets"] = np.full(len(mask), self.pad_idx, dtype=np.int64)
            ret["targets"][mask] = item[mask]
            ret["targets"] = torch.from_numpy(ret["targets"]).long()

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

            # Handle 2D features
            n_atom = len(mask)
            masked_node_feat = self.node_feat[index].clone()
            masked_in_degree = self.in_degree[index].clone()
            updated_edge_input = self.edge_input[index].clone()
            updated_spatial_pos = self.spatial_pos[index].clone()
            spatial_pos_copy = self.spatial_pos[index].clone()

            masked_node_feat[mask] = 0
            masked_in_degree[mask] = 0
       
            mask_matrix = mask[:, None] & mask[None, :]
            updated_edge_input[mask_matrix, :, :] = 0
            updated_spatial_pos[mask] = 0

            n_d = self.edge_input[index].size(-2)
            padded_edge_input = torch.zeros(n_atom+2, n_atom+2, n_d, 3)
            padded_edge_input[1:-1, 1:-1, :, :] = updated_edge_input

            padded_spatial_pos = torch.zeros(n_atom+2, n_atom+2)
            padded_spatial_pos[1:-1, 1:-1] = updated_spatial_pos

            target_spatial_pos = torch.zeros(n_atom+2, n_atom+2)
            target_spatial_pos[1:-1, 1:-1] = spatial_pos_copy

            new_item = np.copy(item)
            new_item[mask] = self.mask_idx

            num_mask = mask.astype(np.int32).sum()
            new_coord = np.copy(coord)
            new_coord[mask, :] += self.noise_f(self.noise, num_mask)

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
            ret['x']= masked_node_feat.long()
            ret['in_degree'] = masked_in_degree.long()
            ret['edge_input'] = padded_edge_input.long()
            ret['spatial_pos'] = padded_spatial_pos.long()
            ret['target_spatial_pos'] = target_spatial_pos.long()
            
            return ret


class MaskPointsDataset2D(BaseDatasetWrapper):
    """Simplified 2D-only mask dataset"""
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        node_feat_dataset: torch.utils.data.Dataset,
        in_degree_dataset: torch.utils.data.Dataset,
        edge_input: torch.utils.data.Dataset,
        spatial_pos: torch.utils.data.Dataset,
        vocab_size: int, 
        pad_idx: int,
        mask_idx: int,
        noise_type: str,
        noise: float = 1.0,
        seed: int = 1,
        mask_prob: float = 0.15,
        leave_unmasked_prob: float = 0.1,
        random_token_prob: float = 0.1,
    ):
        super().__init__(dataset)
        self.node_feat = node_feat_dataset
        self.in_degree = in_degree_dataset
        self.edge_input = edge_input
        self.spatial_pos = spatial_pos
        self.vocab_size = vocab_size  
        self.pad_idx = pad_idx
        self.mask_idx = mask_idx
        self.noise_type = noise_type
        self.noise = noise
        self.seed = seed
        self.mask_prob = mask_prob
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob

        assert 0.0 < mask_prob < 1.0
        assert random_token_prob + leave_unmasked_prob <= 1.0

        if random_token_prob > 0.0:
            weights = np.ones(self.vocab_size)
            weights[self.pad_idx] = 0 
            self.weights = weights / weights.sum()

        self.noise_f = {
            "trunc_normal": trunc_normal_noise,
            "normal": normal_noise,
            "uniform": uniform_noise,
        }.get(noise_type, zero_noise)

    def set_epoch(self, epoch, **unused):
        if hasattr(self.dataset, "set_epoch"):  
            self.dataset.set_epoch(epoch)
        self.epoch = epoch

    @lru_cache(maxsize=16)
    def __getitem_cached__(self, epoch: int, index: int):
        with data_utils.numpy_seed(self.seed, epoch, index):
            item = self.dataset[index]
            sz = len(item)
            assert sz > 0, "Empty sequence"

            num_mask = int(self.mask_prob * sz + np.random.rand())
            num_mask = max(1, min(num_mask, sz - 1)) 

            mask_indices = np.random.choice(sz, num_mask, replace=False)
            
            noise = self.noise_f(self.noise, num_mask) if self.noise_type != "zero" else 0.0

            return {
                "tokens": item,
                "mask_indices": mask_indices,
                "noise": noise,
                "node_feat": self.node_feat[index],
                "edge_input": self.edge_input[index],
            }

    def __getitem__(self, index: int):
        return self.__getitem_cached__(self.epoch, index)


class MaskPointsDataset3D(BaseWrapperDataset):
    """3D-only mask dataset"""
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        coord_dataset: torch.utils.data.Dataset,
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
        super().__init__(dataset)
        self.coord_dataset = coord_dataset
        self.vocab = vocab
        self.pad_idx = pad_idx
        self.mask_idx = mask_idx
        self.noise_type = noise_type
        self.noise = noise
        self.seed = seed
        self.mask_prob = mask_prob
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob
        self._cache = {}

        if random_token_prob > 0.0:
            weights = np.ones(len(self.vocab))
            weights[vocab.special_index()] = 0
            self.weights = weights / weights.sum()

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
        self._cache = {}

    def __getitem__(self, index: int):
        cache_key = (index, self.epoch)
        if cache_key in self._cache:
            # Return a DEEP copy to prevent downstream poisoning of the cache
            return copy.deepcopy(self._cache[cache_key])
        res = self.__getitem_cached__(self.epoch, index)
        self._cache[cache_key] = res
        return copy.deepcopy(res)

    def __getitem_cached__(self, epoch: int, index: int):
        ret = {}
        with data_utils.numpy_seed(self.seed, epoch, index):
            # ROOT CAVEAT: In Stage 2b, multiple wrappers (TokenizeDataset, KeyDataset)
            # share the same underlying CroppingDataset. To guarantee alignment,
            # we must extract from the SAME dictionary object in one go.
            
            # 1. Fetch from coord_dataset (which is KeyDataset wrapping NormalizeDataset)
            # This will populate the NormalizeDataset cache for this (index, epoch)
            coord = self.coord_dataset[index]
            
            # 2. Fetch tokens from self.dataset (TokenizeDataset wrapping KeyDataset wrapping NormalizeDataset)
            # This MUST hit the cache and return the exact same alignment.
            item = self.dataset[index]
            
            # Strict safety check
            if len(item) != len(coord):
                # If they are still mismatched, it means the instance cache failed or was bypassed.
                # Force a re-fetch from the rawest possible source to debug.
                raise AssertionError(f"ALIGNMENT BROKEN at index {index}: tokens({len(item)}) != coords({len(coord)}). This is a pipeline sync bug.")

            sz = len(item)
            assert sz > 0
            
            num_mask = int(self.mask_prob * sz + np.random.rand())
            mask_idc = np.random.choice(sz, num_mask, replace=False)
            mask = np.full(sz, False)
            mask[mask_idc] = True
            
            ret["targets"] = np.full(len(mask), self.pad_idx)
            ret["targets"][mask] = item[mask]
            ret["targets"] = torch.from_numpy(ret["targets"]).long()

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
        
            return ret