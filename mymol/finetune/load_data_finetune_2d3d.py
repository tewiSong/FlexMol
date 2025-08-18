# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os


import numpy as np
# Use native PyTorch implementations
from mymol.data.pytorch_datasets import (
    Dictionary,
    NestedDictionaryDataset,
    # LMDBDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawArrayDataset,
    FromNumpyDataset,
)

# Minimal local replacements
class SortDataset:
    def __init__(self, dataset, sort_order):
        self.dataset = dataset
        self.sort_order = sort_order
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        return self.dataset[idx]

class RawLabelDataset:
    def __init__(self, labels):
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.labels[idx]
from mymol.data import (
    KeyDataset,
    ConformerSampleDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RemoveHydrogenDataset,
    AtomTypeDataset,
    NormalizeDataset,
    CroppingDataset,
    PadEdgeInputDataset, PadSTPDataset,
    RightPadDatasetCoord,
    data_utils,
)
from mymol.data.tta_dataset import TTADataset
from mymol.data import *
import lmdb
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
# from torch.utils.data.dataloader import default_collate
import torch
from typing import List, NamedTuple
from mymol.run_pcqm import Cfg
from mymol.data import PickleDataset

    
def collate_tokens_2d(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """Convert a list of 1d tensors into a padded 2d tensor."""
    size = max(v.size(0) for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    res = values[0].new(len(values), size, size).fill_(pad_idx)

    def copy_tensor(src, dst):
        assert dst.numel() == src.numel()
        dst.copy_(src)

    for i, v in enumerate(values):
        copy_tensor(v, res[i][size - len(v):, size - len(v):] if left_pad else res[i][:len(v), :len(v)])
    return res

def pad_3d_unsqueeze(x, padlen1, padlen2, padlen3):
    x = x + 1
    xlen1, xlen2, xlen3, xlen4 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = x.new_zeros([padlen1, padlen2, padlen3, xlen4], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3, :] = x
        x = new_x
    return x.unsqueeze(0)

def pad_2d_unsqueeze(x, padlen):
    # pad node_feature
    xlen, xdim = x.size()
    if xlen < padlen:
        new_x = x.new_zeros([padlen, xdim], dtype=x.dtype)
        new_x[:xlen, :] = x
        x = new_x
    return x.unsqueeze(0)
    
def collate_fn_2d3d(batch, dict, device='cuda'):
    # if split =='train':
    #     atoms = [d['atoms'] for d in batch]
    #     coordinates = [d['coordinates'] for d in batch]
    #     dataset = {"atoms": atoms, "coordinates": coordinates}

    # else:
            
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dict.pad())
    src_coord = [d['net_input.src_coord'] for d in batch]
    src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)
    src_distance = [d['net_input.src_distance'] for d in batch]
    src_distance = collate_tokens_2d(src_distance, pad_idx=0)
    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    max_num_atoms = max(item['net_input.src_edge_input'].shape[0] for item in batch)  
    max_dist = max(d['net_input.src_edge_input'].size(-2) for d in batch)
    src_edge_input = torch.cat([pad_3d_unsqueeze(
        d['net_input.src_edge_input'], max_num_atoms, max_num_atoms, max_dist) for d in batch])
    # src_adj_feat = collate_adj_tensor(batch, max_num_atoms)

    src_spatial_pos = [d['net_input.src_spatial_pos'] for d in batch]
    src_spatial_pos = collate_tokens_2d(src_spatial_pos, pad_idx=0)


    src_in_degree =[d['net_input.src_in_degree'] for d in batch]
    src_in_degree = pad_sequence(src_in_degree, batch_first=True, padding_value=dict.pad())

    

    max_num_atoms = max(item['net_input.src_edge_input'].shape[0] for item in batch)
    # max_num_atoms_2 = max(item['net_input.src_distance'].shape[0] for item in batch)
    # max_num_atoms = min(max_num_atoms_2,max_num_atoms)
    src_node_feat = torch.cat([pad_2d_unsqueeze(
        d['net_input.src_node_feat'], max_num_atoms) for d in batch])

    
    finetune_target = [d['target.finetune_target'] for d in batch]
    finetune_target = torch.tensor(finetune_target)
    # finetune_target = pad_sequence(finetune_target, batch_first=True, padding_value=dict.pad())

    smi_name = [d['smi_name'] for d in batch]

    net_input, target = {
            "src_tokens": src_tokens.to(device),
            "src_coord": src_coord.to(device),
            "src_distance": src_distance.to(device),
            "src_edge_type": src_edge_type.to(device),
            "src_edge_input": src_edge_input.to(device),
            "src_node_feat": src_node_feat.to(device),
            "src_in_degree": src_in_degree.to(device),
            "src_spatial_pos": src_spatial_pos.to(device)
        }, {
            "finetune_target": finetune_target.to(device),
        }

    dataset = {"net_input": net_input, "target": target, "smi_name": smi_name,}
        
    return dataset



def load_dataset_2d3d(dictionary, task, split, args):
    """Load a given dataset split.
    Args:
        split (str): name of the split (e.g., train, valid, test)
    """
    split_path = '/home/skl/stw/dataset/finetune_2d3d/' + task + '/' + split + '.pkl'

    remove_hydrogen = args.remove_hydrogen
    remove_polar_hydrogen = args.remove_polar_hydrogen
    seed = args.seed
    max_atoms = args.max_atoms
    max_seq_len = 512
    conf_size = args.conf_size

    # dataset = LMDBDataset(split_path)
    dataset = PickleDataset(split_path)

    print('=============173============')
    print(dataset[0])

    if split == 'train':
        tgt_dataset = KeyDataset(dataset, "target")
        smi_dataset = KeyDataset(dataset, "smi")
        sample_dataset = ConformerSampleDataset(
            dataset, seed, "atoms", "coordinates"
        )
        dataset = AtomTypeDataset(dataset, sample_dataset)
    else:
        dataset = TTADataset(
            dataset, seed, "atoms", "coordinates", conf_size
        )
        dataset = AtomTypeDataset(dataset, dataset)
        tgt_dataset = KeyDataset(dataset, "target")
        smi_dataset = KeyDataset(dataset, "smi")

    # dataset = RemoveHydrogenDataset(
    #     dataset,
    #     "atoms",
    #     "coordinates",
    #     remove_hydrogen,
    #     remove_polar_hydrogen,
    # )
    print('-----------195----------')
    print(dataset[0])
    dataset = CroppingDataset(
        dataset, seed, "atoms", "coordinates", max_atoms
    )
    dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
    print('---------200-----------')
    print(dataset[0])
    src_dataset = KeyDataset(dataset, "atoms")
    in_degree_dataset = KeyDataset(dataset, "in_degree")
    # node_feat_dataset = KeyDataset(dataset, "node_feat")
    print("=========203===========")
    node_feat_dataset = KeyDataset(dataset, "x")
    print(node_feat_dataset[0])
    print("=========205===========")
    src_dataset = TokenizeDataset(
        src_dataset, dictionary, max_seq_len=max_seq_len
    )
    coord_dataset = KeyDataset(dataset, "coordinates")

    def PrependAndAppend(dataset, pre_token, app_token):
        dataset = PrependTokenDataset(dataset, pre_token)
        return AppendTokenDataset(dataset, app_token)

    src_dataset = PrependAndAppend(
        src_dataset, dictionary.bos(), dictionary.eos()
    )
    in_degree_dataset = PrependAndAppend(
            in_degree_dataset, dictionary.bos(), dictionary.eos()
        )
    node_feat_dataset = PrependAndAppend(
        node_feat_dataset, dictionary.bos(), dictionary.eos()
    )

    edge_input_dataset = KeyDataset(dataset, "edge_input")
    spatial_pos_dataset = KeyDataset(dataset, "spatial_pos")

    edge_input_dataset = PadEdgeInputDataset(edge_input_dataset)
    spatial_pos_dataset = PadSTPDataset(spatial_pos_dataset)



    edge_type = EdgeTypeDataset(src_dataset, len(dictionary)) 
    coord_dataset = FromNumpyDataset(coord_dataset)
    coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
    distance_dataset = DistanceDataset(coord_dataset)

    net_input, target = {
        "src_tokens": src_dataset,
        "src_coord": coord_dataset,
        "src_distance": distance_dataset,
        "src_edge_type": edge_type,
        "src_node_feat": node_feat_dataset,
        "src_in_degree": in_degree_dataset,
        "src_edge_input": edge_input_dataset,
        "src_spatial_pos": spatial_pos_dataset,
    }, {
        "finetune_target": RawLabelDataset(tgt_dataset),
    }

    dataset = {"net_input": net_input, "target": target, "smi_name": RawArrayDataset(smi_dataset),}
    dataset = NestedDictionaryDataset(dataset)
    return dataset
        


if __name__ == "__main__":
    dictionary = Dictionary.load('/home/stw/dataset/unimol_pretrain/dict.txt')
    
    cfg = Cfg("run.yml")
    cfg.finetune_args.seed = 1
    if cfg.finetune_args.only_polar > 0:
        cfg.finetune_args.remove_polar_hydrogen = True
    elif cfg.finetune_args.only_polar < 0:
        cfg.finetune_args.remove_polar_hydrogen = False
    else:
        cfg.finetune_args.remove_hydrogen = True
        cfg.finetune_args.remove_polar_hydrogen = True

    split = 'valid'
    
    lmdb_data = load_dataset_2d3d(dictionary, 'bbbp', split=split, args=cfg.finetune_args)
    
    device = torch.device('cuda')
    dataloader = DataLoader(lmdb_data, batch_size=32, shuffle=True, num_workers=0, collate_fn=lambda batch: collate_fn_2d3d(batch, dictionary, device))
    for batch in tqdm(dataloader, desc=f"Training Epoch {0}/{5}", unit="batch"):
        print(batch)