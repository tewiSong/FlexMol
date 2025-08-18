# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from functools import lru_cache
from ogb.utils.features import (atom_to_feature_vector, bond_to_feature_vector)
from rdkit import Chem
from rdkit.Chem import AllChem
from .pytorch_datasets import BaseWrapperDataset



class AddEdgeFeatDataset(BaseWrapperDataset):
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
        coordinates.append(coordinates_2d)
        return {"smi": smi, "atoms": atoms, "coordinates": coordinates}

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)

def smi2_2Dcoords(smi):
    mol = Chem.MolFromSmiles(smi)
    mol = AllChem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
    assert len(mol.GetAtoms()) == len(coordinates), f"2D坐标与SMILES {smi} 不匹配"
    return coordinates

def smiles2graph(smiles_string):
    try:
        mol = Chem.MolFromSmiles(smiles_string)
        atom_features_list = [atom_to_feature_vector(atom) for atom in mol.GetAtoms()]
        x = np.array(atom_features_list, dtype=np.int64)

        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_attr = np.empty((0, 3), dtype=np.int64)  # num_bond_features=3

        if len(mol.GetBonds()) > 0:
            edges_list = []
            edge_features_list = []
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                edge_feature = bond_to_feature_vector(bond)
                edges_list.extend([(i, j), (j, i)])
                edge_features_list.extend([edge_feature, edge_feature])

            edge_index = np.array(edges_list, dtype=np.int64).T
            edge_attr = np.array(edge_features_list, dtype=np.int64)

        return {
            "edge_index": edge_index,
            "edge_feat": edge_attr,
            "node_feat": x,
            "num_nodes": len(x)
        }
    except:
        return None
