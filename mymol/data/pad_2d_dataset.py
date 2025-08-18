# # Copyright (c) DP Technology.
# # Copyright (c) Facebook, Inc. and its affiliates.
# #
# # This source code is licensed under the MIT license found in the
# # LICENSE file in the root directory of this source tree.

# import numpy as np
# import torch
# from functools import lru_cache

# from . import BaseWrapperDataset
# from . import data_utils


# class Pad2dDataset(BaseWrapperDataset):

#     def __init__(self, dataset, edge_input, spatial_pos):
#         super().__init__(dataset)
#         self.edge_input = edge_input
#         self.spatial_pos = spatial_pos

#     def __getitem__(self, index: int):
#         return self.__getitem_cached__(self.epoch, index)

#     @lru_cache(maxsize=16)
#     def __getitem_cached__(self, epoch: int, index: int):
#         ret = {}
#         with data_utils.numpy_seed(self.seed, epoch, index):
            

#             n_atom = self.edge_input[index].size(0)
#             n_d = self.edge_input[index].size(-2)
#             padded_edge_input = torch.zeros(n_atom+2, n_atom+2, n_d, 3)
#             padded_edge_input[1:-1, 1:-1, :, :] = self.edge_input[index]

#             padded_spatial_pos = torch.zeros(n_atom+2, n_atom+2)
#             padded_spatial_pos[1:-1, 1:-1] = self.spatial_pos[index]

#             ret['edge_input'] = padded_edge_input.long()
#             ret['spatial_pos'] = padded_spatial_pos.long()

#             return ret


# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from functools import lru_cache

from .pytorch_datasets import BaseWrapperDataset
from . import data_utils


class PadEdgeInputDataset(BaseWrapperDataset):

    def __init__(self, dataset):
        super().__init__(dataset)
        self.edge_input = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
       
        n_atom = self.edge_input[idx].size(0)
        n_d = self.edge_input[idx].size(-2)
        padded_edge_input = torch.zeros(n_atom+2, n_atom+2, n_d, 3)
        padded_edge_input[1:-1, 1:-1, :, :] = self.edge_input[idx]

        return padded_edge_input.long()
    
class PadSTPDataset(BaseWrapperDataset):

    def __init__(self, dataset):
        super().__init__(dataset)
        self.spatial_pos = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        n_atom = self.spatial_pos[idx].size(0)
        padded_spatial_pos = torch.zeros(n_atom+2, n_atom+2)
        padded_spatial_pos[1:-1, 1:-1] = self.spatial_pos[idx]

        return padded_spatial_pos.long()