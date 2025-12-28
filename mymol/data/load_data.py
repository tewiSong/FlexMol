# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import lmdb
import pickle
from typing import List, NamedTuple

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


def pad_2d_unsqueeze(x, padlen):
    """Pad 2D node features"""
    xlen, xdim = x.size()
    if xlen < padlen:
        new_x = x.new_zeros([padlen, xdim], dtype=x.dtype)
        new_x[:xlen, :] = x
        x = new_x
    return x.unsqueeze(0)


def collate_tokens_2d(values, pad_idx, left_pad=False, pad_to_length=None, pad_to_multiple=1):
    """Convert a list of 1d tensors into a padded 2d tensor.
    All tensors are kept on CPU; device movement is handled by the collate function.
    """
    size = max(v.size(0) for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    
    # Create result tensor on CPU (device movement handled by collate function)
    res = values[0].new(len(values), size, size).fill_(pad_idx)

    def copy_tensor(src, dst):
        assert dst.numel() == src.numel()
        dst.copy_(src)

    for i, v in enumerate(values):
        copy_tensor(v, res[i][size - len(v):, size - len(v):] if left_pad else res[i][:len(v), :len(v)])
    
    return res


def pad_3d_unsqueeze(x, padlen1, padlen2, padlen3):
    """Pad 3D edge features"""
    x = x + 1
    xlen1, xlen2, xlen3, xlen4 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = x.new_zeros([padlen1, padlen2, padlen3, xlen4], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3, :] = x
        x = new_x
    return x.unsqueeze(0)


def collate_2d_fn(batch, dictionary, device='cuda'):
    """Collate function for 2D data"""
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dictionary.pad())
    
    max_num_atoms = max(item['net_input.src_edge_input'].shape[0] for item in batch)  
    max_dist = max(d['net_input.src_edge_input'].size(-2) for d in batch)
    src_edge_input = torch.cat([pad_3d_unsqueeze(
        d['net_input.src_edge_input'], max_num_atoms, max_num_atoms, max_dist) for d in batch])

    src_spatial_pos = [d['net_input.src_spatial_pos'] for d in batch]
    src_spatial_pos = collate_tokens_2d(src_spatial_pos, pad_idx=0)

    src_node_feat = torch.cat([pad_2d_unsqueeze(
        d['net_input.src_node_feat'], max_num_atoms) for d in batch])

    src_in_degree = [d['net_input.src_in_degree'] for d in batch]
    src_in_degree = pad_sequence(src_in_degree, batch_first=True, padding_value=dictionary.pad())

    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    tokens_target = [d['target.tokens_target'] for d in batch]
    tokens_target = pad_sequence(tokens_target, batch_first=True, padding_value=dictionary.pad())

    spatial_pos_target = [d['target.spatial_pos_target'] for d in batch]
    spatial_pos_target = collate_tokens_2d(spatial_pos_target, pad_idx=0)

    smi_name = [d['target.smi_name'] for d in batch]

    net_input, target = {
        "src_tokens": src_tokens.to(device),
        "src_edge_type": src_edge_type.to(device),
        "src_edge_input": src_edge_input.to(device),
        "src_spatial_pos": src_spatial_pos.to(device),
        "src_node_feat": src_node_feat.to(device),
        "src_in_degree": src_in_degree.to(device),
    }, {
        "tokens_target": tokens_target.to(device),
        "spatial_pos_target": spatial_pos_target.to(device),
        "smi_name": smi_name,
    }

    return {"net_input": net_input, "target": target}


def collate_2d3d_fn(batch, dictionary, device='cuda'):
    """Collate function for 2D+3D data.
    All tensors are kept on CPU; PyTorch Lightning will automatically move them to the correct device.
    """
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dictionary.pad())
    
    src_coord = [d['net_input.src_coord'] for d in batch]
    src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)
    
    max_num_atoms = max(item['net_input.src_edge_input'].shape[0] for item in batch)  
    max_dist = max(d['net_input.src_edge_input'].size(-2) for d in batch)
    src_edge_input = torch.cat([pad_3d_unsqueeze(
        d['net_input.src_edge_input'], max_num_atoms, max_num_atoms, max_dist) for d in batch])

    src_spatial_pos = [d['net_input.src_spatial_pos'] for d in batch]
    src_spatial_pos = collate_tokens_2d(src_spatial_pos, pad_idx=0)

    src_node_feat = torch.cat([pad_2d_unsqueeze(
        d['net_input.src_node_feat'], max_num_atoms) for d in batch])

    src_in_degree = [d['net_input.src_in_degree'] for d in batch]
    src_in_degree = pad_sequence(src_in_degree, batch_first=True, padding_value=dictionary.pad())

    src_distance = [d['net_input.src_distance'] for d in batch]
    src_distance = collate_tokens_2d(src_distance, pad_idx=0)
    
    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    tokens_target = [d['target.tokens_target'] for d in batch]
    tokens_target = pad_sequence(tokens_target, batch_first=True, padding_value=dictionary.pad())

    distance_target = [d['target.distance_target'] for d in batch]
    distance_target = collate_tokens_2d(distance_target, pad_idx=0)
    
    coord_target = [d['target.coord_target'] for d in batch]
    coord_target = pad_sequence(coord_target, batch_first=True, padding_value=dictionary.pad())

    spatial_pos_target = [d['target.spatial_pos_target'] for d in batch]
    spatial_pos_target = collate_tokens_2d(spatial_pos_target, pad_idx=0)

    smi_name = [d['target.smi_name'] for d in batch]

    # Keep all tensors on CPU; PyTorch Lightning will automatically move them to the correct device
    net_input, target = {
        "src_tokens": src_tokens,
        "src_coord": src_coord,
        "src_distance": src_distance,
        "src_edge_type": src_edge_type,
        "src_edge_input": src_edge_input,
        "src_spatial_pos": src_spatial_pos,
        "src_node_feat": src_node_feat,
        "src_in_degree": src_in_degree,
    }, {
        "tokens_target": tokens_target,
        "distance_target": distance_target,
        "coord_target": coord_target,
        "spatial_pos_target": spatial_pos_target,
        "smi_name": smi_name,
    }

    return {"net_input": net_input, "target": target}


def load_2d_dataset(dictionary, mask_idx, split, args):
    """Load 2D dataset for pretraining (expects prepared LMDB under unimol_2d_path)."""
    possible_paths = [
        os.path.join(args.unimol_2d_path, f'{split}.lmdb'),
        os.path.join(args.unimol_2d_path, f'{split}2.lmdb'),
    ]
    split_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if split_path is None:
        raise FileNotFoundError(
            f"2D dataset missing for split='{split}'. Tried: {possible_paths}. "
            f"Please build it via process_only_modal.py (modes=only2d)."
        )

    raw_dataset = LMDBDataset(split_path)
    noise_type = 'uniform'
    noise = 1.0
    seed = getattr(args, 'seed', 1)
    max_atoms = args.max_atoms
    max_seq_len = 512
    mask_prob = 0.15

    def one_dataset(raw_dataset, coord_seed, mask_seed):
        smi_dataset = KeyDataset(raw_dataset, "smi")
        dataset = CroppingDataset2D(raw_dataset, seed, "atoms", max_atoms)
        
        token_dataset = KeyDataset(dataset, "atoms")
        token_dataset = TokenizeDataset(token_dataset, dictionary, max_seq_len=max_seq_len)
        
        edge_input_dataset = KeyDataset(dataset, "edge_input")
        spatial_pos_dataset = KeyDataset(dataset, "spatial_pos")
        node_feat_dataset = KeyDataset(dataset, "x")
        in_degree_dataset = KeyDataset(dataset, "in_degree")
        
        expand_dataset = MaskPointsDataset2D(
            token_dataset,
            node_feat_dataset,
            in_degree_dataset,
            edge_input_dataset,
            spatial_pos_dataset,
            vocab_size=len(dictionary),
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
        encoder_edge_input_dataset = KeyDataset(expand_dataset, "edge_input")
        encoder_spatial_pos_dataset = KeyDataset(expand_dataset, "spatial_pos")
        target_spatial_pos = KeyDataset(expand_dataset, "target_spatial_pos")
        encoder_node_feat = KeyDataset(expand_dataset, "x")
        encoder_in_degree = KeyDataset(expand_dataset, "in_degree")

        src_dataset = PrependAndAppend(encoder_token_dataset, dictionary.bos(), dictionary.eos())
        tgt_dataset = PrependAndAppend(encoder_target_dataset, dictionary.pad(), dictionary.pad())
        encoder_node_feat = PrependAndAppend(encoder_node_feat, dictionary.bos(), dictionary.eos())
        encoder_in_degree = PrependAndAppend(encoder_in_degree, dictionary.bos(), dictionary.eos())
        
        edge_type = EdgeTypeDataset(src_dataset, len(dictionary))

        return {
            "src_tokens": src_dataset,
            "src_edge_type": edge_type,
            'src_edge_input': encoder_edge_input_dataset,
            'src_spatial_pos': encoder_spatial_pos_dataset,
            'src_node_feat': encoder_node_feat,
            'src_in_degree': encoder_in_degree,
        }, {
            "tokens_target": tgt_dataset,
            "smi_name": smi_dataset,
            'spatial_pos_target': target_spatial_pos,
        }

    net_input, target = one_dataset(raw_dataset, seed, seed)
    dataset = {"net_input": net_input, "target": target}
    dataset = NestedDictionaryDataset(dataset)
    return dataset


def load_3d_dataset(dictionary, mask_idx, split, args):
    """Load 3D dataset for pretraining.
    Supports either LMDB at unimol_3d_path/{train,valid}.lmdb or PKL at unimol_3d_path/{train,valid}.pkl.
    """
    base = args.unimol_3d_path
    candidates = []
    if split == 'train':
        candidates = [os.path.join(base, 'train.lmdb'), os.path.join(base, 'train.pkl')]
    else:
        candidates = [os.path.join(base, 'valid.lmdb'), os.path.join(base, 'valid.pkl')]
    split_path = next((p for p in candidates if os.path.exists(p)), None)
    if split_path is None:
        raise FileNotFoundError(
            f"3D dataset missing for split='{split}'. Tried: {candidates}. "
            f"Please build it via process_only_modal.py (modes=only3d)."
        )

    if split_path.endswith('.lmdb'):
        raw_dataset = LMDBDataset(split_path)
    else:
        # Try V2 then V3
        try:
            raw_dataset = PickleDatasetV2(split_path)
        except Exception:
            raw_dataset = PickleDatasetV3(split_path)
    
    noise_type = 'uniform'
    noise = 1.0
    seed = getattr(args, 'seed', 1)
    max_atoms = args.max_atoms
    max_seq_len = 512
    mask_prob = 0.15

    def one_dataset(raw_dataset, coord_seed, mask_seed):
        smi_dataset = KeyDataset(raw_dataset, "smi")
        dataset = Add2DConformerDataset2D3D(raw_dataset, "smi", "atoms", "coordinates")
        dataset = CroppingDataset(dataset, seed, "atoms", "coordinates", max_atoms)
        dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
        
        token_dataset = KeyDataset(dataset, "atoms")
        token_dataset = TokenizeDataset(token_dataset, dictionary, max_seq_len=max_seq_len)
        coord_dataset = KeyDataset(dataset, "coordinates")

        edge_input_dataset = KeyDataset(dataset, "edge_input")
        spatial_pos_dataset = KeyDataset(dataset, "spatial_pos")
        node_feat_dataset = KeyDataset(dataset, "x")
        in_degree_dataset = KeyDataset(dataset, "in_degree")
        
        expand_dataset = MaskPointsDataset3D(
            dataset=token_dataset,
            coord_dataset=coord_dataset,
            vocab=dictionary,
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
        encoder_edge_input_dataset = KeyDataset(expand_dataset, "edge_input")
        encoder_spatial_pos_dataset = KeyDataset(expand_dataset, "spatial_pos")
        target_spatial_pos = KeyDataset(expand_dataset, "target_spatial_pos")
        encoder_node_feat = KeyDataset(expand_dataset, "x")
        encoder_in_degree = KeyDataset(expand_dataset, "in_degree")

        src_dataset = PrependAndAppend(encoder_token_dataset, dictionary.bos(), dictionary.eos())
        tgt_dataset = PrependAndAppend(encoder_target_dataset, dictionary.pad(), dictionary.pad())
        encoder_node_feat = PrependAndAppend(encoder_node_feat, dictionary.bos(), dictionary.eos())
        encoder_in_degree = PrependAndAppend(encoder_in_degree, dictionary.bos(), dictionary.eos())

        # Coordinates: align with original pipeline
        # - src_coord/src_distance come from masked/noisy coordinates (expand_dataset)
        # - coord_target/distance_target come from original coordinates (dataset)
        from .pytorch_datasets import PrependCoordDataset, AppendCoordDataset, FromNumpyDataset

        # net_input (masked/noisy)
        src_coord_dataset = PrependCoordDataset(encoder_coord_dataset)
        src_coord_dataset = AppendCoordDataset(src_coord_dataset)
        src_distance_dataset = DistanceDataset(src_coord_dataset)

        # target (clean/original)
        coord_target_dataset = FromNumpyDataset(coord_dataset)
        coord_target_dataset = PrependCoordDataset(coord_target_dataset)
        coord_target_dataset = AppendCoordDataset(coord_target_dataset)
        distance_target_dataset = DistanceDataset(coord_target_dataset)
        
        edge_type = EdgeTypeDataset(src_dataset, len(dictionary))

        return {
            "src_tokens": src_dataset,
            "src_coord": src_coord_dataset,
            "src_distance": src_distance_dataset,
            "src_edge_type": edge_type,
            'src_edge_input': encoder_edge_input_dataset,
            'src_spatial_pos': encoder_spatial_pos_dataset,
            'src_node_feat': encoder_node_feat,
            'src_in_degree': encoder_in_degree,
        }, {
            "tokens_target": tgt_dataset,
            "distance_target": distance_target_dataset,
            "coord_target": coord_target_dataset,
            "smi_name": smi_dataset,
            'spatial_pos_target': target_spatial_pos,
        }

    net_input, target = one_dataset(raw_dataset, seed, seed)
    dataset = {"net_input": net_input, "target": target}
    dataset = NestedDictionaryDataset(dataset)
    return dataset


def load_2d3d_dataset(dictionary, mask_idx, split, args):
    """Load 2D+3D dataset for pretraining (expects existing LMDB at args.data_path)."""
    split_path = args.data_path
    if not os.path.exists(split_path):
        raise FileNotFoundError(
            f"2D+3D dataset not found at {split_path}. Please point pretrain_args.data_path to an existing LMDB."
        )

    raw_dataset = LMDBDataset(split_path)
    
    noise_type = getattr(args, 'noise_type', 'uniform')
    noise = getattr(args, 'noise', 1.0)
    seed = getattr(args, 'seed', 1)
    max_atoms = args.max_atoms
    max_seq_len = 512
    mask_prob = getattr(args, 'mask_prob', 0.15)

    def one_dataset(raw_dataset, coord_seed, mask_seed):
        smi_dataset = KeyDataset(raw_dataset, "smi")
        dataset = Add2DConformerDataset2D3D(raw_dataset, "smi", "atoms", "coordinates")
        dataset = CroppingDataset(dataset, seed, "atoms", "coordinates", max_atoms)
        dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
        
        token_dataset = KeyDataset(dataset, "atoms")
        token_dataset = TokenizeDataset(token_dataset, dictionary, max_seq_len=max_seq_len)
        coord_dataset = KeyDataset(dataset, "coordinates")

        edge_input_dataset = KeyDataset(dataset, "edge_input")
        spatial_pos_dataset = KeyDataset(dataset, "spatial_pos")
        node_feat_dataset = KeyDataset(dataset, "x")
        in_degree_dataset = KeyDataset(dataset, "in_degree")
        
        expand_dataset = MaskPointsDataset(
            token_dataset,
            coord_dataset,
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
        encoder_edge_input_dataset = KeyDataset(expand_dataset, "edge_input")
        encoder_spatial_pos_dataset = KeyDataset(expand_dataset, "spatial_pos")
        target_spatial_pos = KeyDataset(expand_dataset, "target_spatial_pos")
        encoder_node_feat = KeyDataset(expand_dataset, "x")
        encoder_in_degree = KeyDataset(expand_dataset, "in_degree")

        src_dataset = PrependAndAppend(encoder_token_dataset, dictionary.bos(), dictionary.eos())
        tgt_dataset = PrependAndAppend(encoder_target_dataset, dictionary.pad(), dictionary.pad())
        encoder_node_feat = PrependAndAppend(encoder_node_feat, dictionary.bos(), dictionary.eos())
        encoder_in_degree = PrependAndAppend(encoder_in_degree, dictionary.bos(), dictionary.eos())
        # coord_dataset is already a KeyDataset returning tensor, no need for FromNumpyDataset
        # For coordinates, add full coordinate point [0.0, 0.0, 0.0] instead of single 0.0
        from .pytorch_datasets import PrependCoordDataset, AppendCoordDataset
        coord_dataset = PrependCoordDataset(coord_dataset)
        coord_dataset = AppendCoordDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        
        edge_type = EdgeTypeDataset(src_dataset, len(dictionary))

        return {
            "src_tokens": src_dataset,
            "src_coord": coord_dataset,
            "src_distance": distance_dataset,
            "src_edge_type": edge_type,
            'src_edge_input': encoder_edge_input_dataset,
            'src_spatial_pos': encoder_spatial_pos_dataset,
            'src_node_feat': encoder_node_feat,
            'src_in_degree': encoder_in_degree,
        }, {
            "tokens_target": tgt_dataset,
            "distance_target": distance_dataset,
            "coord_target": coord_dataset,
            "smi_name": smi_dataset,
            'spatial_pos_target': target_spatial_pos,
        }

    net_input, target = one_dataset(raw_dataset, seed, seed)
    dataset = {"net_input": net_input, "target": target}
    dataset = NestedDictionaryDataset(dataset)
    return dataset
