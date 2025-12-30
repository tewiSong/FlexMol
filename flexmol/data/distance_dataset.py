# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from scipy.spatial import distance_matrix
from functools import lru_cache
from .flexmol_datasets import BaseWrapperDataset


class DistanceDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super().__init__(dataset)
        self.dataset = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        coord_data = self.dataset[idx]
        # Ensure coord_data is a torch tensor and convert to numpy properly
        if isinstance(coord_data, torch.Tensor):
            # Ensure tensor is contiguous and on CPU before converting to numpy
            pos = coord_data.contiguous().cpu().view(-1, 3).numpy()
        else:
            # If it's already numpy, reshape directly
            pos = np.array(coord_data).reshape(-1, 3)
        dist = distance_matrix(pos, pos).astype(np.float32)
        return torch.from_numpy(dist)


class EdgeTypeDataset(BaseWrapperDataset):
    def __init__(self, dataset: torch.utils.data.Dataset, num_types: int):
        self.dataset = dataset
        self.num_types = num_types

    @lru_cache(maxsize=16)
    def __getitem__(self, index: int):
        node_input = self.dataset[index]
        # Ensure torch tensor of integer type
        if isinstance(node_input, np.ndarray):
            node_input = torch.from_numpy(node_input)
        if not isinstance(node_input, torch.Tensor):
            node_input = torch.tensor(node_input)
        node_input = node_input.long()
        offset = node_input.view(-1, 1) * self.num_types + node_input.view(1, -1)
        return offset


class CrossDistanceDataset(BaseWrapperDataset):
    def __init__(self, mol_dataset, pocket_dataset):
        super().__init__(mol_dataset)
        self.mol_dataset = mol_dataset
        self.pocket_dataset = pocket_dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        mol_data = self.mol_dataset[idx]
        pocket_data = self.pocket_dataset[idx]
        
        # Ensure data is torch tensor and convert to numpy properly
        if isinstance(mol_data, torch.Tensor):
            mol_pos = mol_data.contiguous().cpu().view(-1, 3).numpy()
        else:
            mol_pos = np.array(mol_data).reshape(-1, 3)
        
        if isinstance(pocket_data, torch.Tensor):
            pocket_pos = pocket_data.contiguous().cpu().view(-1, 3).numpy()
        else:
            pocket_pos = np.array(pocket_data).reshape(-1, 3)
        
        dist = distance_matrix(mol_pos, pocket_pos).astype(np.float32)
        return torch.from_numpy(dist)
