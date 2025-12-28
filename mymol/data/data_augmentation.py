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
        self.dataset = dataset
        self.smi = smi
        self.atoms = atoms
        self.coordinates = coordinates
        self.set_epoch(None)

    def set_epoch(self, epoch, **unused):
        self.epoch = epoch  

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        atoms = np.array(self.dataset[index][self.atoms])
        assert len(atoms) > 0
        smi = self.dataset[index][self.smi]
        coordinates_2d = smi2_2Dcoords(smi)
        coordinates = self.dataset[index][self.coordinates]
        # Handle both list and numpy array cases
        if isinstance(coordinates, np.ndarray):
            # If coordinates is a numpy array, convert to list and append
            coordinates = [coordinates, coordinates_2d]
        else:
            # If coordinates is already a list, append to it
            coordinates.append(coordinates_2d)
        return {"smi": smi, "atoms": atoms, "coordinates": coordinates}

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)


class Add2DConformerDataset2D3D(BaseWrapperDataset):
    """Add 2D conformer coordinates for 2D+3D training"""
    
    def __init__(self, dataset, smi, atoms, coordinates):
        super().__init__(dataset)  
        self.smi = smi
        self.atoms = atoms
        self.coordinates = coordinates
        self.set_epoch(None)

    def set_epoch(self, epoch, **unused):
        self.epoch = epoch  

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        atoms = np.array(self.dataset[index][self.atoms])
        assert len(atoms) > 0
        smi = self.dataset[index][self.smi]
        coordinates_2d = smi2_2Dcoords(smi)
        coordinates = self.dataset[index][self.coordinates]
        # Handle both list and numpy array cases
        if isinstance(coordinates, np.ndarray):
            # If coordinates is a numpy array, convert to list and append
            coordinates = [coordinates, coordinates_2d]
        else:
            # If coordinates is already a list, append to it
            coordinates.append(coordinates_2d)
        return {
            "atoms": atoms,
            "coordinates": coordinates,
            "in_degree": self.dataset[index]['in_degree'],
            "edge_input": self.dataset[index]['edge_input'],
            "spatial_pos": self.dataset[index]['spatial_pos'],
            "x": self.dataset[index]['x'],
            "smi": smi,
        }

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)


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
