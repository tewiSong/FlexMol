# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
sys.path.append('/home/stw/MyMol')

import numpy as np
from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    LMDBDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    SortDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawLabelDataset,
    RawArrayDataset,
    FromNumpyDataset,
)
from mymol.data import (
    KeyDataset,
    ConformerSampleDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RemoveHydrogenDataset,
    AtomTypeDataset,
    NormalizeDataset,
    CroppingDataset,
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
import yaml
import os.path as osp

class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

    def __repr__(self):
        return str(self.__dict__)


class Cfg:
    def __init__(self, file_name):
        file_path = osp.join('conf', file_name)
        with open(file_path, "r") as f:
            conf = yaml.safe_load(f)
            # self.model_args = DictToObject(conf.get('model_args', {}))
            # self.run_args = DictToObject(conf.get('run_args', {}))
            # self.dataset_args = DictToObject(conf.get('dataset_args', {}))
            self.pretrain_args = DictToObject(conf.get('pretrain_args', {}))
            self.finetune_args = DictToObject(conf.get('finetune_args', {}))


    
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
    
def collate_fn(batch, dict, device='cuda'):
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

    
    finetune_target = [d['target.finetune_target'] for d in batch]
    finetune_target = torch.tensor(finetune_target)
    # finetune_target = pad_sequence(finetune_target, batch_first=True, padding_value=dict.pad())

    smi_name = [d['smi_name'] for d in batch]

    net_input, target = {
            "src_tokens": src_tokens.to(device),
            "src_coord": src_coord.to(device),
            "src_distance": src_distance.to(device),
            "src_edge_type": src_edge_type.to(device),
        }, {
            "finetune_target": finetune_target.to(device),
        }

    dataset = {"net_input": net_input, "target": target, "smi_name": smi_name,}
        
    return dataset



def load_dataset(dictionary, task, split, args):
    """Load a given dataset split.
    Args:
        split (str): name of the split (e.g., train, valid, test)
    """
    split_path = '/home/stw/dataset/molecular_property_prediction/' + task + '/' + split + '.lmdb'

    remove_hydrogen = args.remove_hydrogen
    remove_polar_hydrogen = args.remove_polar_hydrogen
    seed = args.seed
    max_atoms = args.max_atoms
    max_seq_len = 512
    conf_size = args.conf_size

    dataset = LMDBDataset(split_path)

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

        dataset = AtomTypeDataset(dataset, dataset)
        tgt_dataset = KeyDataset(dataset, "target")
        smi_dataset = KeyDataset(dataset, "smi")

    dataset = RemoveHydrogenDataset(
        dataset,
        "atoms",
        "coordinates",
        remove_hydrogen,
        remove_polar_hydrogen,
    )

    dataset = CroppingDataset(
        dataset, seed, "atoms", "coordinates", max_atoms
    )
    dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
    src_dataset = KeyDataset(dataset, "atoms")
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

    edge_type = EdgeTypeDataset(src_dataset, len(dictionary))
    coord_dataset = FromNumpyDataset(coord_dataset)
    coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
    distance_dataset = DistanceDataset(coord_dataset)

    net_input, target = {
        "src_tokens": src_dataset,
        "src_coord": coord_dataset,
        "src_distance": distance_dataset,
        "src_edge_type": edge_type,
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

    split = 'train'
    
    lmdb_data = load_dataset(dictionary, 'qm7dft', split=split, args=cfg.finetune_args)
    
    device = torch.device('cuda')
    dataloader = DataLoader(lmdb_data, batch_size=32, shuffle=False, num_workers=0, collate_fn=lambda batch: collate_fn(batch, dictionary, device))
    for batch in tqdm(dataloader, desc=f"Training Epoch {0}/{5}", unit="batch"):
        print(batch)