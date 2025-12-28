# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from functools import lru_cache
import logging
from . import data_utils
from .pytorch_datasets import BaseWrapperDataset

logger = logging.getLogger(__name__)


class CroppingDataset(BaseWrapperDataset):
    def __init__(self, dataset, seed, atoms, coordinates, max_atoms=256):
        self.dataset = dataset
        self.seed = seed
        self.atoms = atoms
        self.coordinates = coordinates
        self.max_atoms = max_atoms
        self.set_epoch(None)

    def set_epoch(self, epoch, **unused):
        self.epoch = epoch 

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        dd = self.dataset[index].copy()
        atoms = dd[self.atoms]
        coordinates = dd[self.coordinates]
        
        # Handle case where coordinates is a list (from Add2DConformerDataset)
        if isinstance(coordinates, list):
            # If coordinates is a list, use the first element (3D coordinates)
            # The list format is [3d_coords, 2d_coords] from data_augmentation
            coordinates = coordinates[0] if len(coordinates) > 0 else coordinates
        
        # Ensure coordinates is a numpy array
        if not isinstance(coordinates, np.ndarray):
            coordinates = np.array(coordinates)
        
        if self.max_atoms and len(atoms) > self.max_atoms:
            with data_utils.numpy_seed(self.seed, epoch, index):
                index = np.random.choice(len(atoms), self.max_atoms, replace=False)
                atoms = np.array(atoms)[index]
                coordinates = coordinates[index]
        dd[self.atoms] = atoms
        dd[self.coordinates] = coordinates.astype(np.float32)
        return dd

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)

class CroppingDataset2D(BaseWrapperDataset):
    def __init__(self, dataset, seed, atoms, max_atoms=256):
        self.dataset = dataset
        self.seed = seed
        self.atoms = atoms
        # self.coordinates = coordinates
        self.max_atoms = max_atoms
        self.set_epoch(None)

    def set_epoch(self, epoch, **unused):
        self.epoch = epoch  

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        dd = self.dataset[index].copy()
        atoms = dd[self.atoms]
        # coordinates = dd[self.coordinates]
        if self.max_atoms and len(atoms) > self.max_atoms:
            with data_utils.numpy_seed(self.seed, epoch, index):
                index = np.random.choice(len(atoms), self.max_atoms, replace=False)
                atoms = np.array(atoms)[index]
                # coordinates = coordinates[index]
        dd[self.atoms] = atoms
        # dd[self.coordinates] = coordinates.astype(np.float32)
        return dd

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)

