# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import AllChem
from .pytorch_datasets import BaseWrapperDataset
from . import data_utils
import copy


class PadEdgeInputDataset(BaseWrapperDataset):
    """Dataset wrapper to pad edge input with BOS/EOS tokens"""
    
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
    """Dataset wrapper to pad spatial position with BOS/EOS tokens"""
    
    def __init__(self, dataset):
        super().__init__(dataset)
        self.spatial_pos = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        n_atom = self.spatial_pos[idx].size(0)
        padded_spatial_pos = torch.zeros(n_atom+2, n_atom+2)
        padded_spatial_pos[1:-1, 1:-1] = self.spatial_pos[idx]

        return padded_spatial_pos.long()


class Add2DConformerDataset(BaseWrapperDataset):
    """Add 2D conformer coordinates to molecules"""
    
    def __init__(self, dataset, smi, atoms, coordinates):
        super().__init__(dataset)
        self.smi = smi
        self.atoms = atoms
        self.coordinates = coordinates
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
        raw_item = self.dataset[index]
        atoms = np.array(raw_item[self.atoms])
        assert len(atoms) > 0
        smi = raw_item[self.smi]
        coordinates_2d = smi2_2Dcoords(smi)
        
        # ROOT CAUSE FIX: Handle stacked numpy arrays correctly
        raw_coordinates = raw_item[self.coordinates]
        if isinstance(raw_coordinates, np.ndarray):
            if raw_coordinates.ndim == 3:
                # [C, N, 3] -> convert to list of [N, 3]
                coordinates = [raw_coordinates[i] for i in range(raw_coordinates.shape[0])]
            else:
                # [N, 3] -> wrap in list
                coordinates = [raw_coordinates]
        elif isinstance(raw_coordinates, (list, tuple)):
            coordinates = list(raw_coordinates)
        else:
            coordinates = [np.array(raw_coordinates)]
            
        # Append the 2D conformer
        coordinates.append(coordinates_2d)
        
        return {"smi": smi, "atoms": atoms, "coordinates": coordinates}


class Add2DConformerDataset2D3D(BaseWrapperDataset):
    """Add 2D conformer coordinates for 2D+3D training"""
    
    def __init__(self, dataset, smi, atoms, coordinates):
        super().__init__(dataset)  
        self.smi = smi
        self.atoms = atoms
        self.coordinates = coordinates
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
        raw_item = self.dataset[index]
        atoms = np.array(raw_item[self.atoms])
        assert len(atoms) > 0
        smi = raw_item[self.smi]
        coordinates_2d = smi2_2Dcoords(smi)
        
        # ROOT CAUSE FIX: Handle stacked numpy arrays correctly
        raw_coordinates = raw_item[self.coordinates]
        if isinstance(raw_coordinates, np.ndarray):
            if raw_coordinates.ndim == 3:
                coordinates = [raw_coordinates[i] for i in range(raw_coordinates.shape[0])]
            else:
                coordinates = [raw_coordinates]
        elif isinstance(raw_coordinates, (list, tuple)):
            coordinates = list(raw_coordinates)
        else:
            coordinates = [np.array(raw_coordinates)]
            
        coordinates.append(coordinates_2d)
        
        return {
            "atoms": atoms,
            "coordinates": coordinates,
            "in_degree": raw_item.get('in_degree'),
            "edge_input": raw_item.get('edge_input'),
            "spatial_pos": raw_item.get('spatial_pos'),
            "x": raw_item.get('x'),
            "smi": smi,
        }


def smi2_2Dcoords(smi):
    """Convert SMILES to 2D coordinates"""
    mol = Chem.MolFromSmiles(smi)
    mol = AllChem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
    assert len(mol.GetAtoms()) == len(
        coordinates
    ), f"2D coordinates shape is not align with {smi}"
    return coordinates
