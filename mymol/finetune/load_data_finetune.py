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
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawArrayDataset,
    FromNumpyDataset,
)
from mymol.data.lmdb_dataset import LMDBDataset

# Add missing classes that are needed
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
    RightPadDatasetCoord,
    data_utils,
)
from mymol.data.tta_dataset import TTADataset
from mymol.data import *
from mymol.data.pytorch_datasets import PrependCoordDataset, AppendCoordDataset
from mymol.data import PadEdgeInputDataset, PadSTPDataset


from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
# from torch.utils.data.dataloader import default_collate
import torch
from typing import List, NamedTuple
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
    """Pad 3D edge features [N, N, D, C] to [1, padlen1, padlen2, padlen3, C]."""
    x = x + 1  # align with pretrain preprocessing that shifts bins by +1
    xlen1, xlen2, xlen3, xlen4 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = x.new_zeros([padlen1, padlen2, padlen3, xlen4], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3, :] = x
        x = new_x
    return x.unsqueeze(0)
    
def collate_fn(batch, dict, device='cuda'):
    # if split =='train':
    #     atoms = [d['atoms'] for d in batch]
    #     coordinates = [d['coordinates'] for d in batch]
    #     dataset = {"atoms": atoms, "coordinates": coordinates}

    # else:
            
    # Core required inputs
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dict.pad())

    src_coord = [d['net_input.src_coord'] for d in batch]
    src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)

    src_distance = [d['net_input.src_distance'] for d in batch]
    src_distance = collate_tokens_2d(src_distance, pad_idx=0)

    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    # Optional 2D graph inputs (if present in dataset)
    has_edge_input = 'net_input.src_edge_input' in batch[0]
    has_spatial_pos = 'net_input.src_spatial_pos' in batch[0]
    if has_edge_input:
        # Pad to common shape [B, N, N, D, C] by stacking per-sample tensors
        max_num_atoms = max(item['net_input.src_edge_input'].shape[0] for item in batch)
        max_dist = max(d['net_input.src_edge_input'].size(-2) for d in batch)
        src_edge_input = torch.cat([
            pad_3d_unsqueeze(d['net_input.src_edge_input'], max_num_atoms, max_num_atoms, max_dist)
            for d in batch
        ])
    else:
        src_edge_input = None

    if has_spatial_pos:
        src_spatial_pos = [d['net_input.src_spatial_pos'] for d in batch]
        src_spatial_pos = collate_tokens_2d(src_spatial_pos, pad_idx=0)
    else:
        src_spatial_pos = None

    
    # Normalize targets strictly to [B, num_classes]
    raw_targets = [d['target.finetune_target'] for d in batch]
    processed_targets = []
    target_lens = []
    for t in raw_targets:
        if isinstance(t, torch.Tensor):
            tt = t.detach().cpu()
        else:
            tt = torch.as_tensor(t)
        if tt.dim() == 0:
            tt = tt.view(1)
        else:
            tt = tt.view(-1)
        processed_targets.append(tt)
        target_lens.append(tt.numel())
    # All samples must have the same number of classes
    if len(set(target_lens)) != 1:
        raise ValueError(
            f"Inconsistent target lengths in batch: {target_lens}. "
            f"Ensure each sample provides a fixed-size vector of targets."
        )
    finetune_target = torch.stack(processed_targets, dim=0)
    # Strict alignment check: targets and inputs must share the same batch size
    if finetune_target.size(0) != src_tokens.size(0):
        raise ValueError(
            f"Collate mismatch: targets B={finetune_target.size(0)} vs src_tokens B={src_tokens.size(0)}. "
            f"This indicates upstream dataset length misalignment."
        )
    # finetune_target = pad_sequence(finetune_target, batch_first=True, padding_value=dict.pad())

    smi_name = [d['smi_name'] for d in batch]

    # Node-level features (required by model's AtomFeature)
    # Prefer dataset-provided node features if present; otherwise fall back to tokens
    if 'net_input.src_node_feat' in batch[0]:
        src_node_feat_list = [d['net_input.src_node_feat'] for d in batch]
        src_node_feat = pad_sequence(src_node_feat_list, batch_first=True, padding_value=dict.pad())
    else:
        # derive from tokens to ensure length alignment with BOS/EOS
        src_node_feat = src_tokens.clone()
    # 2) In-degree: prefer dataset-provided; else derive from spatial_pos if available; else zeros
    if 'net_input.src_in_degree' in batch[0]:
        src_in_degree = [d['net_input.src_in_degree'] for d in batch]
        src_in_degree = pad_sequence(src_in_degree, batch_first=True, padding_value=dict.pad())
    elif src_spatial_pos is not None:
        # spatial_pos is [B, L, L] with zeros on pads/BOS/EOS self-diagonal remains 0
        src_in_degree = (src_spatial_pos > 0).sum(dim=-1).long()
    else:
        src_in_degree = torch.zeros_like(src_tokens)

    net_input = {
        "src_tokens": src_tokens.to(device),
        "src_coord": src_coord.to(device),
        "src_distance": src_distance.to(device),
        "src_edge_type": src_edge_type.to(device),
        "src_node_feat": src_node_feat.to(device),
        "src_in_degree": src_in_degree.to(device),
    }
    if src_edge_input is not None:
        net_input["src_edge_input"] = src_edge_input.to(device)
    if src_spatial_pos is not None:
        net_input["src_spatial_pos"] = src_spatial_pos.to(device)

    target = {"finetune_target": finetune_target.to(device)}

    dataset = {"net_input": net_input, "target": target, "smi_name": smi_name,}
        
    return dataset



def load_dataset(dictionary, task, split, args):
    """Load a given dataset split.
    Args:
        split (str): name of the split (e.g., train, valid, test)
    """
    split_path = os.path.join(args.molecular_property_path, task, f'{split}.lmdb')

    remove_hydrogen = args.remove_hydrogen
    remove_polar_hydrogen = args.remove_polar_hydrogen
    seed = args.seed
    max_atoms = args.max_atoms
    max_seq_len = 512
    conf_size = args.conf_size

    raw_dataset = LMDBDataset(split_path)

    if split == 'train':
        # Train: targets/smi 应来自原始 LMDB（与样本索引一致），
        # 构型采样只改变坐标，不改变样本索引，保证一一对齐。
        sample_dataset = ConformerSampleDataset(raw_dataset, seed, "atoms", "coordinates")
        dataset = AtomTypeDataset(raw_dataset, sample_dataset)
        tgt_dataset = KeyDataset(raw_dataset, "target")
        smi_dataset = KeyDataset(raw_dataset, "smi")
    else:
        dataset = TTADataset(
            raw_dataset, seed, "atoms", "coordinates", conf_size
        )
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

    def PrependAndAppendTokens(dataset, pre_token, app_token):
        dataset = PrependTokenDataset(dataset, pre_token)
        return AppendTokenDataset(dataset, app_token)

    # For tokens, prepend/append special tokens
    src_dataset = PrependAndAppendTokens(src_dataset, dictionary.bos(), dictionary.eos())

    edge_type = EdgeTypeDataset(src_dataset, len(dictionary))
    # For coordinates, prepend/append a row [0.0, 0.0, 0.0]
    coord_dataset = FromNumpyDataset(coord_dataset)
    coord_dataset = PrependCoordDataset(coord_dataset)
    coord_dataset = AppendCoordDataset(coord_dataset)
    distance_dataset = DistanceDataset(coord_dataset)

    # 2D graph inputs if present in LMDB 
    def _has_field(ds, key):
        try:
            _ = ds[0][key]
            return True
        except Exception:
            return False
    edge_input_dataset = None
    spatial_pos_dataset = None
    node_feat_dataset = None
    in_degree_dataset = None
    if _has_field(dataset, "edge_input") and _has_field(dataset, "spatial_pos"):
        edge_input_dataset = PadEdgeInputDataset(KeyDataset(dataset, "edge_input"))
        spatial_pos_dataset = PadSTPDataset(KeyDataset(dataset, "spatial_pos"))
    if _has_field(dataset, "x"):
        node_feat_dataset = KeyDataset(dataset, "x")
    if _has_field(dataset, "in_degree"):
        in_degree_dataset = KeyDataset(dataset, "in_degree")

    net_input = {
        "src_tokens": src_dataset,
        "src_coord": coord_dataset,
        "src_distance": distance_dataset,
        "src_edge_type": edge_type,
    }
    # Attach 2D graph features when available
    if edge_input_dataset is not None and spatial_pos_dataset is not None:
        net_input["src_edge_input"] = edge_input_dataset
        net_input["src_spatial_pos"] = spatial_pos_dataset
    # Attach node features if available (collate will ensure alignment with tokens)
    if node_feat_dataset is not None:
        net_input["src_node_feat"] = node_feat_dataset
    if in_degree_dataset is not None:
        net_input["src_in_degree"] = in_degree_dataset

    target = {
        "finetune_target": RawLabelDataset(tgt_dataset),
    }

    dataset = {"net_input": net_input, "target": target, "smi_name": RawArrayDataset(smi_dataset),}
    dataset = NestedDictionaryDataset(dataset)
    return dataset
        
