# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from functools import lru_cache
import logging
from . import data_utils
from .flexmol_datasets import BaseWrapperDataset
import copy

logger = logging.getLogger(__name__)


class CroppingDataset(BaseWrapperDataset):
    def __init__(self, dataset, seed, atoms, coordinates, max_atoms=256):
        super().__init__(dataset)
        self.seed = seed
        self.atoms = atoms
        self.coordinates = coordinates
        self.max_atoms = max_atoms
        self._cache = {}

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self._cache = {}  # Clear cache on epoch change

    def __getitem__(self, index: int):
        cache_key = (index, self.epoch)
        if cache_key in self._cache:
            # Return a DEEP copy to prevent cache poisoning
            return copy.deepcopy(self._cache[cache_key])
        
        res = self.__cached_item__(index, self.epoch)
        self._cache[cache_key] = res
        return copy.deepcopy(res)

    def __cached_item__(self, index: int, epoch: int):
        # Fetch raw item from underlying dataset
        raw_data = self.dataset[index]
        
        # ROOT CAUSE FIX: Reconstruct the dictionary to break all reference links
        dd = {k: v for k, v in raw_data.items()}
        
        atoms = np.array(dd[self.atoms])
        raw_coords = dd[self.coordinates]
        
        # ROOT CAUSE FIX: Handle both list-of-conformers and stacked arrays
        # Then sample ONE conformer using the provided seed/epoch/index
        if isinstance(raw_coords, list):
            num_conf = len(raw_coords)
            with data_utils.numpy_seed(self.seed, epoch, index):
                conf_idx = np.random.randint(num_conf)
            coordinates = np.array(raw_coords[conf_idx])
        elif isinstance(raw_coords, np.ndarray) and raw_coords.ndim == 3:
            num_conf = raw_coords.shape[0]
            with data_utils.numpy_seed(self.seed, epoch, index):
                conf_idx = np.random.randint(num_conf)
            coordinates = raw_coords[conf_idx]
        else:
            # Single conformer (array or other)
            coordinates = np.array(raw_coords)
            
        # Root Cause Prevention: Guarantee alignment before cropping
        assert len(atoms) == len(coordinates), f"Alignment Error BEFORE cropping at index {index}: atoms({len(atoms)}) != coords({len(coordinates)}). Original coords type/shape: {type(raw_coords)} / {getattr(raw_coords, 'shape', 'N/A')}"

        if self.max_atoms and len(atoms) > self.max_atoms:
            with data_utils.numpy_seed(self.seed, epoch, index):
                # Critical: Use a different name for indices to avoid shadowing 'index' arg
                sel_idx = np.random.choice(len(atoms), self.max_atoms, replace=False)
                atoms = atoms[sel_idx]
                coordinates = coordinates[sel_idx]
                
        dd[self.atoms] = atoms
        dd[self.coordinates] = coordinates.astype(np.float32)
        return dd

class CroppingDataset2D(BaseWrapperDataset):
    def __init__(self, dataset, seed, atoms, max_atoms=256):
        super().__init__(dataset)
        self.seed = seed
        self.atoms = atoms
        self.max_atoms = max_atoms
        self._cache = {}

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self._cache = {}

    def __getitem__(self, index: int):
        cache_key = (index, self.epoch)
        if cache_key in self._cache:
            return copy.deepcopy(self._cache[cache_key])
        
        res = self.__cached_item__(index, self.epoch)
        self._cache[cache_key] = res
        return copy.deepcopy(res)

    def __cached_item__(self, index: int, epoch: int):
        dd = self.dataset[index].copy()
        atoms = dd[self.atoms]
        if self.max_atoms and len(atoms) > self.max_atoms:
            with data_utils.numpy_seed(self.seed, epoch, index):
                sel_idx = np.random.choice(len(atoms), self.max_atoms, replace=False)
                atoms = np.array(atoms)[sel_idx]
        dd[self.atoms] = atoms
        return dd
