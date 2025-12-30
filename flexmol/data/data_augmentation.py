# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import AllChem
from .flexmol_datasets import BaseWrapperDataset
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
        coordinates_2d = smi2_2Dcoords(smi, num_atoms=len(atoms))
        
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
        coordinates_2d = smi2_2Dcoords(smi, num_atoms=len(atoms))
        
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


def smi2_2Dcoords(smi, num_atoms=None):
    """Convert SMILES to 2D coordinates with adaptive hydrogen alignment"""
    # Use non-strict sanitization to handle molecules with non-standard valences (e.g. P-7)
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smi}")
    
    # Manually update properties without strict valence check
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    
    # ROOT CAUSE FIX: Adaptive Hydrogen Alignment
    # The dataset might be heavy-atom only, all-atom, or even polar-atom only.
    # We pick the variant that matches the expected num_atoms from LMDB.
    mol_no_hs = mol
    mol_all_hs = AllChem.AddHs(mol_no_hs)
    
    target_mol = None
    if num_atoms is not None:
        if mol_no_hs.GetNumAtoms() == num_atoms:
            target_mol = mol_no_hs
        elif mol_all_hs.GetNumAtoms() == num_atoms:
            target_mol = mol_all_hs
        else:
            # Check for polar hydrogens only case (H bonded to N, O, S)
            # This aligns with Uni-Mol's 'only_polar' preprocessing mode
            mol_polar_hs = AllChem.AddHs(mol_no_hs, explicitOnly=False, addCoords=True, 
                                         onlyOnAtoms=[a.GetIdx() for a in mol_no_hs.GetAtoms() if a.GetAtomicNum() in [7, 8, 16]])
            if mol_polar_hs.GetNumAtoms() == num_atoms:
                target_mol = mol_polar_hs
            else:
                # If still no match, default to all_hs which will trigger the specific error below
                target_mol = mol_all_hs
    else:
        target_mol = mol_all_hs
        
    AllChem.Compute2DCoords(target_mol)
    coordinates = target_mol.GetConformer().GetPositions().astype(np.float32)
    
    if num_atoms is not None and len(coordinates) != num_atoms:
        raise ValueError(f"2D coordinates length ({len(coordinates)}) mismatch with atoms ({num_atoms}) for {smi}. "
                         f"No-Hs: {mol_no_hs.GetNumAtoms()}, All-Hs: {mol_all_hs.GetNumAtoms()}. "
                         f"Check your dataset hydrogen policy.")
        
    return coordinates
