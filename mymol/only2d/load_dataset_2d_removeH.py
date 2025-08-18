# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import os
import sys
sys.path.append("/home/stw/plMyMol")
os.environ["CUDA_VISIBLE_DEVICES"] = "3" 

import numpy as np
# Use native PyTorch implementations
from mymol.data.pytorch_datasets import (
    RightPadDataset2D,
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    EpochShuffleDataset,
    TokenizeDataset,
    FromNumpyDataset,
    RawArrayDataset,
)
from mymol.data import *
# from mymol.data import Add2DConformerDataset2D3D
# from mymol.data import ConformerSample2D3DDataset
from mymol.data import RemoveHydrogenDataset2D
from mymol.data import MaskPointsDataset2D




from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
# from torch.utils.data.dataloader import default_collate
import torch
from typing import List, NamedTuple
# from mymol.run import Cfg
import yaml
import os.path as osp

class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

    def __repr__(self):
        return str(self.__dict__)


class Cfg:
    def __init__(self, file_name):
        # file_path = osp.join('conf', file_name)
        file_path = '/home/stw/plMyMol/conf/run.yml'
        with open(file_path, "r") as f:
            conf = yaml.safe_load(f)
            # self.model_args = DictToObject(conf.get('model_args', {}))
            # self.run_args = DictToObject(conf.get('run_args', {}))
            # self.dataset_args = DictToObject(conf.get('dataset_args', {}))
            self.pretrain_args = DictToObject(conf.get('pretrain_args', {}))
            self.finetune_args = DictToObject(conf.get('finetune_args', {}))
            

# from unicore.data import Dictionary
# from functools import lru_cache
# from . import BaseWrapperDataset

# class TokenizeDataset2D(Dataset):
#     def __init__(
#         self,
#         dataset: torch.utils.data.Dataset,
#         dictionary: Dictionary,
#         max_seq_len: int=512,
#     ):
#         self.dataset = dataset
#         self.dictionary = dictionary
#         self.max_seq_len = max_seq_len

#     @lru_cache(maxsize=16)
#     def __getitem__(self, index: int):
#         raw_data = self.dataset[index]
#         assert len(raw_data) < self.max_seq_len and len(raw_data) > 0
#         tokenized_data = [torch.from_numpy(self.dictionary.vec_index(seq)).long() for seq in raw_data]
#         return tokenized_data

def pad_2d_unsqueeze(x, padlen):
    # pad node_feature
    xlen, xdim = x.size()
    if xlen < padlen:
        new_x = x.new_zeros([padlen, xdim], dtype=x.dtype)
        new_x[:xlen, :] = x
        x = new_x
    return x.unsqueeze(0)
    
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

def pad_adj_tensor(adj_tensor, max_num_atoms):

    num_atoms = adj_tensor.shape[0]
    padded_adj_tensor = np.zeros((max_num_atoms, max_num_atoms, 3))

    padded_adj_tensor[:num_atoms, :num_atoms, :] = adj_tensor

    return padded_adj_tensor

def collate_adj_tensor(batch, max_num_atoms):

    # max_num_atoms = max(item['net_input.src_adj_feat'].shape[0] for item in batch)  
    batch_adj_tensors = [pad_adj_tensor(item['net_input.src_adj_feat'], max_num_atoms) for item in batch]
 
    # batch_adj_tensors = torch.tensor(batch_adj_tensors, dtype=torch.float32)
    batch_adj_tensors_np = np.array(batch_adj_tensors, dtype=np.int64 )
    batch_adj_tensors = torch.tensor(batch_adj_tensors_np, dtype=torch.long)
    return batch_adj_tensors

def pad_3d_unsqueeze(x, padlen1, padlen2, padlen3):
    x = x + 1
    xlen1, xlen2, xlen3, xlen4 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = x.new_zeros([padlen1, padlen2, padlen3, xlen4], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3, :] = x
        x = new_x
    return x.unsqueeze(0)

    
def collate_2d_fn(batch, dict, device='cuda'):
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    # src_tokens = batch[:]['net_input.src_tokens']
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dict.pad())
    # src_coord = [d['net_input.src_coord'] for d in batch]
    # src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)
    
    max_num_atoms = max(item['net_input.src_edge_input'].shape[0] for item in batch)  
    max_dist = max(d['net_input.src_edge_input'].size(-2) for d in batch)
    src_edge_input = torch.cat([pad_3d_unsqueeze(
        d['net_input.src_edge_input'], max_num_atoms, max_num_atoms, max_dist) for d in batch])
    # src_adj_feat = collate_adj_tensor(batch, max_num_atoms)

    src_spatial_pos = [d['net_input.src_spatial_pos'] for d in batch]
    src_spatial_pos = collate_tokens_2d(src_spatial_pos, pad_idx=0)

    # 0822
    # src_node_feat = [d['net_input.src_node_feat'] for d in batch]
    # src_node_feat = pad_2d_unsqueeze(src_node_feat, max_num_atoms)
    src_node_feat = torch.cat([pad_2d_unsqueeze(
        d['net_input.src_node_feat'], max_num_atoms) for d in batch])

    src_in_degree =[d['net_input.src_in_degree'] for d in batch]
    src_in_degree = pad_sequence(src_in_degree, batch_first=True, padding_value=dict.pad())


    
    # src_distance = [d['net_input.src_distance'] for d in batch]
    # src_distance = collate_tokens_2d(src_distance, pad_idx=0)
    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    
    tokens_target = [d['target.tokens_target'] for d in batch]
    tokens_target = pad_sequence(tokens_target, batch_first=True, padding_value=dict.pad())
    # distance_target = [d['target.distance_target'] for d in batch]
    # distance_target = collate_tokens_2d(distance_target, pad_idx=0)
    # coord_target = [d['target.coord_target'] for d in batch]
    # coord_target = pad_sequence(coord_target, batch_first=True, padding_value=dict.pad())

    spatial_pos_target = [d['target.spatial_pos_target'] for d in batch]
    spatial_pos_target = collate_tokens_2d(spatial_pos_target, pad_idx=0)

    smi_name = [d['target.smi_name'] for d in batch]
    # if hasattr(self.dataset, 'collater'):
    #         return self.dataset.collater(samples)
    #     else:
    #         return default_collate(samples)

    net_input, target = {
            "src_tokens": src_tokens.to(device),
            # "src_coord": src_coord.to(device),
            # "src_distance": src_distance.to(device),
            "src_edge_type": src_edge_type.to(device),
            # "src_adj_feat": src_adj_feat.to(device),
            "src_edge_input":src_edge_input.to(device),
            "src_spatial_pos":src_spatial_pos.to(device),
            "src_node_feat":src_node_feat.to(device),
            "src_in_degree":src_in_degree.to(device),
        }, {
            "tokens_target": tokens_target.to(device),
            # "distance_target": distance_target.to(device),
            # "coord_target": coord_target.to(device),
            "spatial_pos_target": spatial_pos_target.to(device),
            "smi_name": smi_name,
        }

    dataset = {"net_input": net_input, "target": target}
    
    return dataset



def load_2d_dataset(dictionary, mask_idx, split, args):
    """Load a given dataset split.
    Args:
        split (str): name of the split (e.g., train, valid, test)
    """
    # if split == 'train':
    #     # split_path = '/home/stw/dataset/unimol_2d3d_4m/train.lmdb'
    #     split_path = '/home/stw/dataset/unimol_2d_2m/train.lmdb'
    #     raw_dataset = PickleDatasetV3(split_path)
    # else:
    #     split_path = '/home/stw/dataset/unimol_pretrain/valid.lmdb'
    #     raw_dataset = LMDBDataset(split_path)
    split_path = '/home/stw/dataset/unimol_2d_2m/' + split + '2.lmdb'
    raw_dataset = LMDBDataset(split_path)
    # print(raw_dataset[0])
    noise_type = 'uniform'
    noise = 1.0
    seed = args.seed
    max_atoms = args.max_atoms
    max_seq_len = 512
    remove_hydrogen = args.remove_hydrogen
    remove_polar_hydrogen = args.remove_polar_hydrogen

    

    
    mask_prob = 0.15

    def one_dataset(raw_dataset, coord_seed, mask_seed):

        # raw_dataset = Add2DConformerDataset2D3D(
        #     raw_dataset, "smi", "atoms", "coordinates"
        # )
        smi_dataset = KeyDataset(raw_dataset, "smi")
        # print(raw_dataset[0]['atoms'])
        # print(type(raw_dataset[0]['atoms']))
       
        dataset = RemoveHydrogenDataset2D(
            raw_dataset,
            "atoms",
            # "coordinates",
            # "node_feat",
            # "in_degree",
            # "edge_input",
            # "spatial_pos",
            remove_hydrogen,
            remove_polar_hydrogen,
        )

        # print(dataset[0]['atoms'])
        # print(type(dataset[0]['atoms']))

        # dataset = CroppingDataset(
        #     dataset, seed, "atoms", "coordinates", max_atoms
        # )
        

        # coordinates = coordinates - coordinates.mean(axis=0)
        # dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
        token_dataset = KeyDataset(dataset, "atoms") # return dataset[idx]['atoms']
        # print('token_dataset')
        # print(type(token_dataset[0]))
        token_dataset = TokenizeDataset(
            token_dataset, dictionary, max_seq_len=max_seq_len
        )
        # token_dataset[0] = tensor([ 4,  6,  4,  4,  4,  4,  4,  5,  4,  4,  4,  4,  4,  4,  4,  4,  4,  6,
        # 4,  4,  5,  4,  7,  5,  4,  6,  4,  4,  4, 11,  4,  4, 11,  4,  6,  4])
        # coord_dataset = KeyDataset(dataset, "coordinates")

        # stw: add 2d
        # edge_feat_dataset = KeyDataset(dataset, "edge_feat") # edge_feat_dataset[0].shape=(40,3)
        # edge_index_dataset = KeyDataset(dataset, "edge_index") # edge_index_dataset[0].shape=(2,40)
        # adj_tensor_dataset = KeyDataset(dataset, "edge_feat_adj")
        edge_input_dataset = KeyDataset(dataset, "edge_input")
        spatial_pos_dataset = KeyDataset(dataset, "spatial_pos")
        node_feat_dataset = KeyDataset(dataset, "x")
        in_degree_dataset = KeyDataset(dataset, "in_degree")
        
        # token_edge_index_dataset = TokenizeDataset2D(
        #     edge_index_dataset, dictionary, max_seq_len=max_seq_len
        # )
        # print('token_dataset')
        # print(token_dataset[0])
        expand_dataset = MaskPointsDataset2D(
            token_dataset,
            # coord_dataset,
            # edge_index_dataset,
            # edge_feat_dataset,
            # adj_tensor_dataset,
            node_feat_dataset,
            in_degree_dataset,
            edge_input_dataset,
            spatial_pos_dataset,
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
        # encoder_adj_feat_dataset = KeyDataset(expand_dataset, "adj_tensor")
        encoder_edge_input_dataset = KeyDataset(expand_dataset, "edge_input")
        encoder_spatial_pos_dataset = KeyDataset(expand_dataset,"spatial_pos")
        target_spatial_pos = KeyDataset(expand_dataset,"target_spatial_pos")
        encoder_node_feat = KeyDataset(expand_dataset,"x")
        encoder_in_degree = KeyDataset(expand_dataset,"in_degree")

        src_dataset = PrependAndAppend(
            encoder_token_dataset, dictionary.bos(), dictionary.eos()
        )
        tgt_dataset = PrependAndAppend(
            encoder_target_dataset, dictionary.pad(), dictionary.pad()
        )
        encoder_node_feat = PrependAndAppend(
            encoder_node_feat, dictionary.bos(), dictionary.eos()
        )
        encoder_in_degree = PrependAndAppend(
            encoder_in_degree, dictionary.bos(), dictionary.eos()
        )
        encoder_coord_dataset = PrependAndAppend(encoder_coord_dataset, 0.0, 0.0)
        encoder_distance_dataset = DistanceDataset(encoder_coord_dataset)
        # src_dataset[0]=tensor([ 1,  4,  4,  4,  4,  4,  4,  4, 30,  4,  4,  4,  4,  4,  4,  4,  5, 30, 6,  2]) # mask_idx=30
        edge_type = EdgeTypeDataset(src_dataset, len(dictionary)) # edge_type=len(dictionary)=31 edge_type[0].shape=[20,20] max<=31*31
        # coord_dataset = FromNumpyDataset(coord_dataset) #shape=[18,3]
        # coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0) # shape[20,3] [ 0.0000,  0.0000,  0.0000],at head and tail

        # distance_dataset = DistanceDataset(coord_dataset) # shape[20,20]
    
        # }
        return {
            "src_tokens": src_dataset,
            # "src_coord": encoder_coord_dataset,
            # "src_distance": encoder_distance_dataset,
            "src_edge_type": edge_type,
            # 'src_adj_feat': encoder_adj_feat_dataset,
            'src_edge_input': encoder_edge_input_dataset,
            'src_spatial_pos': encoder_spatial_pos_dataset,
            'src_node_feat': encoder_node_feat,
            'src_in_degree': encoder_in_degree,
        }, {
            "tokens_target": tgt_dataset,
            # "distance_target": distance_dataset,
            # "coord_target": coord_dataset,
            "smi_name": smi_dataset,
            'spatial_pos_target': target_spatial_pos,
        }

    net_input, target = one_dataset(raw_dataset, seed, seed)
    dataset = {"net_input": net_input, "target": target}
    dataset = NestedDictionaryDataset(dataset)
    return dataset


if __name__ == "__main__":
    dictionary = Dictionary.load('/home/stw/dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    cfg = Cfg("run.yml")
    cfg.pretrain_args.seed = 1
    if cfg.pretrain_args.only_polar > 0:
        cfg.pretrain_args.remove_polar_hydrogen = True
    elif cfg.pretrain_args.only_polar < 0:
        cfg.pretrain_args.remove_polar_hydrogen = False
    else:
        cfg.pretrain_args.remove_hydrogen = True
        cfg.pretrain_args.remove_polar_hydrogen = True
    
    lmdb_data = load_2d_dataset(dictionary, mask_idx, 'train', cfg.pretrain_args)
    
    device = torch.device('cuda')
    dataloader = DataLoader(lmdb_data, batch_size=8, shuffle=False, num_workers=0, collate_fn=lambda batch: collate_2d_fn(batch, dictionary, device))
    # dataloader = DataLoader(lmdb_data, batch_size=32, shuffle=True, num_workers=0)
    for batch in tqdm(dataloader, desc=f"Training Epoch {0}/{5}", unit="batch"):
        print(batch)