# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from functools import lru_cache
import numpy as np
import torch
from . import data_utils  

class BaseDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch, **unused):
        pass  

class MaskPointsDataset2D(BaseDatasetWrapper):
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
            assert sz > 0, "空序列"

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


def trunc_normal_noise(noise, num_mask):
    return np.clip(np.random.randn(num_mask, 3) * noise, -2*noise, 2*noise)

def normal_noise(noise, num_mask):
    return np.random.randn(num_mask, 3) * noise

def uniform_noise(noise, num_mask):
    return np.random.uniform(
        low=-noise, high=noise, size=(num_mask, 3)
    )

def zero_noise(num_mask):
    return 0.0