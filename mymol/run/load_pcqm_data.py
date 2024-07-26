# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
sys.path.append('/home/stw/MyMol')

import numpy as np
from unicore.data import (
    RightPadDataset2D,
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    EpochShuffleDataset,
    TokenizeDataset,
    # RightPadDataset2D,
    FromNumpyDataset,
    RawArrayDataset,
)
from mymol.data import *
import lmdb
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
# from torch.utils.data.dataloader import default_collate
import torch
from typing import List, NamedTuple
from utils import Cfg


    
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
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    # src_tokens = batch[:]['net_input.src_tokens']
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dict.pad())
    src_coord = [d['net_input.src_coord'] for d in batch]
    src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)
    # src_distance = []
    # for d in batch:
    #     tmp = d['net_input.src_coord']
    #     src_distance.append(tmp.unsqueeze(0))
    # print(src_distance)
    src_distance = [d['net_input.src_distance'] for d in batch]
    src_distance = collate_tokens_2d(src_distance, pad_idx=0)
    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    
    tokens_target = [d['target.tokens_target'] for d in batch]
    tokens_target = pad_sequence(tokens_target, batch_first=True, padding_value=dict.pad())
    distance_target = [d['target.distance_target'] for d in batch]
    distance_target = collate_tokens_2d(distance_target, pad_idx=0)
    coord_target = [d['target.coord_target'] for d in batch]
    coord_target = pad_sequence(coord_target, batch_first=True, padding_value=dict.pad())

    smi_name = [d['target.smi_name'] for d in batch]
    # if hasattr(self.dataset, 'collater'):
    #         return self.dataset.collater(samples)
    #     else:
    #         return default_collate(samples)

    net_input, target = {
            "src_tokens": src_tokens.to(device),
            "src_coord": src_coord.to(device),
            "src_distance": src_distance.to(device),
            "src_edge_type": src_edge_type.to(device),
        }, {
            "tokens_target": tokens_target.to(device),
            "distance_target": distance_target.to(device),
            "coord_target": coord_target.to(device),
            "smi_name": smi_name,
        }

    dataset = {"net_input": net_input, "target": target}
    
    return dataset


# def read_dicts_from_lmdb(lmdb_path):
#     env = env = lmdb.open(
#             lmdb_path,
#             subdir=False,
#             readonly=True,
#             lock=False,
#             readahead=False,
#             meminit=False,
#             max_readers=256,
#         )
#     dicts = []
#     i = 0
#     with env.begin() as txn:
#         cursor = txn.cursor()
#         for key, value in cursor:
#             if i == 500:
#                 break
#             data_dict = pickle.loads(value)
#             dicts.append(data_dict)
#             i += 1
#     env.close() 
#     return dicts

# def store_dicts_in_lmdb(dicts, lmdb_path):
#     # Open an LMDB environment
#     env = lmdb.open(lmdb_path, subdir=False, lock=False,map_size=10**10)  # 10 GB for example
#     with env.begin(write=True) as txn:
#         for i, data_dict in enumerate(dicts):
#             # Serialize the dictionary using pickle
#             data_bytes = pickle.dumps(data_dict)
#             # Store the serialized data in LMDB
#             txn.put(f'dict_{i}'.encode(), data_bytes)
#     env.close()
#     print(f"Stored {len(dicts)} dictionaries in {lmdb_path}")


def load_pcqm_dataset(dictionary, mask_idx, split, args):
    """Load a given dataset split.
    Args:
        split (str): name of the split (e.g., train, valid, test)
    """
    # split_path = '/home/stw/MyMol/dataset/' + split + '.lmdb'
    # split_path = '/home/stw/dataset/unimol_pretrain/' + split + '.lmdb'
    split_path = '/home/stw/dataset/pcqm4mv2_alltrain/' +split +'.lmdb'
    # split_path = '/home/stw/dataset/unimol_pretrain/valid.lmdb'
    noise_type = 'uniform'
    noise = 1.0
    seed = args.seed
    max_atoms = args.max_atoms
    max_seq_len = 512

    raw_dataset = LMDBDataset(split_path)

    
    mask_prob = 0.15

    def one_dataset(raw_dataset, coord_seed, mask_seed):
   
        # raw_dataset = Add2DConformerDataset(
        #     raw_dataset, "smi", "atoms", "coordinates"
        # )
        smi_dataset = KeyDataset(raw_dataset, "smi")

        # dataset = ConformerSampleDataset(
        #     raw_dataset, coord_seed, "atoms", "coordinates"
        # )

        # 确保atoms数==coordinates数
        # dataset = AtomTypeDataset(raw_dataset, dataset)
       
        # dataset = RemoveHydrogenDataset(
        #     raw_dataset,
        #     "atoms",
        #     "coordinates",
        #     remove_hydrogen,
        #     remove_polar_hydrogen,
        # )
        # 检查原子数量是否超过限制
        # 如果dataset[index]['atoms']>max_atoms 在max_atoms范围内随机采样
        dataset = CroppingDataset(
            raw_dataset, seed, "atoms", "coordinates", max_atoms
        )
        

        # coordinates = coordinates - coordinates.mean(axis=0)
        dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
        token_dataset = KeyDataset(dataset, "atoms") # return dataset[idx]['atoms']
        token_dataset = TokenizeDataset(
            token_dataset, dictionary, max_seq_len=max_seq_len
        )
        # token_dataset[0] = tensor([ 4,  6,  4,  4,  4,  4,  4,  5,  4,  4,  4,  4,  4,  4,  4,  4,  4,  6,
        # 4,  4,  5,  4,  7,  5,  4,  6,  4,  4,  4, 11,  4,  4, 11,  4,  6,  4])
        coord_dataset = KeyDataset(dataset, "coordinates")
        expand_dataset = MaskPointsDataset(
            token_dataset,
            coord_dataset,
            dictionary,
            pad_idx=dictionary.pad(),
            mask_idx=mask_idx,
            noise_type=noise_type,
            noise=noise,
            seed=mask_seed,
            mask_prob=mask_prob,
            leave_unmasked_prob=0.1,
            random_token_prob=0.1,
        )

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        encoder_token_dataset = KeyDataset(expand_dataset, "atoms")
        encoder_target_dataset = KeyDataset(expand_dataset, "targets")
        encoder_coord_dataset = KeyDataset(expand_dataset, "coordinates")

        src_dataset = PrependAndAppend(
            encoder_token_dataset, dictionary.bos(), dictionary.eos()
        )
        tgt_dataset = PrependAndAppend(
            encoder_target_dataset, dictionary.pad(), dictionary.pad()
        )
        encoder_coord_dataset = PrependAndAppend(encoder_coord_dataset, 0.0, 0.0)
        encoder_distance_dataset = DistanceDataset(encoder_coord_dataset)

        edge_type = EdgeTypeDataset(src_dataset, len(dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = DistanceDataset(coord_dataset)
    
        # return {
        #     "src_tokens": RightPadDataset(
        #         src_dataset,
        #         pad_idx=dictionary.pad(),
        #     ),
        #     "src_coord": RightPadDatasetCoord(
        #         encoder_coord_dataset,
        #         pad_idx=0,
        #     ),
        #     "src_distance": RightPadDataset2D(
        #         encoder_distance_dataset,
        #         pad_idx=0,
        #     ),
        #     "src_edge_type": RightPadDataset2D(
        #         edge_type,
        #         pad_idx=0,
        #     ),
        # }, {
        #     "tokens_target": RightPadDataset(
        #         tgt_dataset, pad_idx=dictionary.pad()
        #     ),
        #     "distance_target": RightPadDataset2D(distance_dataset, pad_idx=0),
        #     "coord_target": RightPadDatasetCoord(coord_dataset, pad_idx=0),
            # "smi_name": RawArrayDataset(smi_dataset),
        # }
        return {
            "src_tokens": src_dataset,
            "src_coord": encoder_coord_dataset,
            "src_distance": encoder_distance_dataset,
            "src_edge_type": edge_type,
        }, {
            "tokens_target": tgt_dataset,
            "distance_target": distance_dataset,
            "coord_target": coord_dataset,
            "smi_name": smi_dataset,
        }

    net_input, target = one_dataset(raw_dataset, seed, seed)
    dataset = {"net_input": net_input, "target": target}
    dataset = NestedDictionaryDataset(dataset)
    # if split in ["train", "train.small"]:
    #     dataset = EpochShuffleDataset(dataset, len(dataset), seed)
    return dataset


if __name__ == "__main__":
    dictionary = Dictionary.load('/home/stw/dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    cfg = Cfg("run.yml")
    cfg.dataset_args.seed = 1
    if cfg.run_args.only_polar > 0:
        cfg.dataset_args.remove_polar_hydrogen = True
    elif cfg.run_args.only_polar < 0:
        cfg.dataset_args.remove_polar_hydrogen = False
    else:
        cfg.dataset_args.remove_hydrogen = True
        cfg.dataset_args.remove_polar_hydrogen = True
    
    lmdb_data = load_pcqm_dataset(dictionary, mask_idx, 'train', cfg.dataset_args)
    
    device = torch.device('cuda')
    dataloader = DataLoader(lmdb_data, batch_size=32, shuffle=True, num_workers=0, collate_fn=lambda batch: collate_fn(batch, dictionary))
    # dataloader = DataLoader(lmdb_data, batch_size=32, shuffle=True, num_workers=0)
    for batch in tqdm(dataloader, desc=f"Training Epoch {0}/{5}", unit="batch"):
        print(batch)