# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import copy
from .flexmol_datasets import BaseWrapperDataset

class NormalizeDataset(BaseWrapperDataset):
    def __init__(self, dataset, coordinates, normalize_coord=True):
        super().__init__(dataset)
        self.coordinates = coordinates
        self.normalize_coord = normalize_coord
        self._cache = {}

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self._cache = {} 

    def __getitem__(self, index: int):
        cache_key = (index, self.epoch)
        if cache_key in self._cache:
            # Return a DEEP copy to prevent cache poisoning
            return copy.deepcopy(self._cache[cache_key])
        
        res = self.__cached_item__(index, self.epoch)
        self._cache[cache_key] = res
        return copy.deepcopy(res)

    def __cached_item__(self, index: int, epoch: int):
        raw_data = self.dataset[index]
        dd = {k: v for k, v in raw_data.items()}
        
        coordinates = dd[self.coordinates]
        if not isinstance(coordinates, np.ndarray):
            coordinates = np.array(coordinates)
        else:
            coordinates = coordinates.copy()
            
        if self.normalize_coord and coordinates.size > 0:
            coordinates = coordinates - coordinates.mean(axis=0)
            dd[self.coordinates] = coordinates.astype(np.float32)
            
        return dd


class NormalizeDockingPoseDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset,
        coordinates,
        pocket_coordinates,
        center_coordinates="center_coordinates",
    ):
        super().__init__(dataset)
        self.coordinates = coordinates
        self.pocket_coordinates = pocket_coordinates
        self.center_coordinates = center_coordinates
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
        raw_data = self.dataset[index]
        dd = {k: v for k, v in raw_data.items()}
        
        coordinates = np.array(dd[self.coordinates])
        pocket_coordinates = np.array(dd[self.pocket_coordinates])
        
        # Normalize coordinates and pocket coordinates, align with pocket center
        if pocket_coordinates.size > 0:
            center_coordinates = pocket_coordinates.mean(axis=0)
            coordinates = coordinates - center_coordinates
            pocket_coordinates = pocket_coordinates - center_coordinates
            
            dd[self.coordinates] = coordinates.astype(np.float32)
            dd[self.pocket_coordinates] = pocket_coordinates.astype(np.float32)
            dd[self.center_coordinates] = center_coordinates.astype(np.float32)
            
        return dd
