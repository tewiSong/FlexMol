# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from functools import lru_cache
from .pytorch_datasets import BaseWrapperDataset


class AtomTypeDataset(BaseWrapperDataset):
    def __init__(
        self,
        raw_dataset,
        dataset,
        smi="smi",
        atoms="atoms",
    ):
        self.raw_dataset = raw_dataset
        self.dataset = dataset
        self.smi = smi
        self.atoms = atoms

    @lru_cache(maxsize=16)
    def __getitem__(self, index: int):
        # for low rdkit version
        if len(self.dataset[index]["atoms"]) != len(self.dataset[index]["coordinates"]):
            min_len = min(
                len(self.dataset[index]["atoms"]),
                len(self.dataset[index]["coordinates"]),
            )
            self.dataset[index]["atoms"] = self.dataset[index]["atoms"][:min_len]
            self.dataset[index]["coordinates"] = self.dataset[index]["coordinates"][
                :min_len
            ]
            # self.dataset[index]["in_degree"] = self.raw_dataset[index]["in_degree"][:min_len]
            # self.dataset[index]["x"] = self.raw_dataset[index]["x"][:min_len][:]
            # self.dataset[index]["edge_input"] = self.raw_dataset[index]["edge_input"][:min_len][:min_len][:][:]
            # self.dataset[index]["spatial_pos"] = self.raw_dataset[index]["spatial_pos"][:min_len][:min_len]
        return self.dataset[index]
