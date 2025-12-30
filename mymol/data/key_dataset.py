# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from .pytorch_datasets import BaseWrapperDataset

class KeyDataset(BaseWrapperDataset):
    def __init__(self, dataset, key):
        super().__init__(dataset)
        self.dataset = dataset
        self.key = key

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx][self.key]
