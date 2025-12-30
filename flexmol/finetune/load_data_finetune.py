# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os


import numpy as np
# Use native PyTorch implementations
from flexmol.data.flexmol_datasets import (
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
from flexmol.data.lmdb_dataset import LMDBDataset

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
from flexmol.data import (
    KeyDataset,
    ConformerSampleDataset,
    ConformerSample2D3DDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RemoveHydrogenDataset,
    AtomTypeDataset,
    NormalizeDataset,
    CroppingDataset,
    RightPadDatasetCoord,
    data_utils,
)
from flexmol.data.tta_dataset import TTADataset
from flexmol.data import *
from flexmol.data.flexmol_datasets import PrependCoordDataset, AppendCoordDataset
from flexmol.data import PadEdgeInputDataset, PadSTPDataset


from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
# from torch.utils.data.dataloader import default_collate
import torch
from typing import List, NamedTuple
from flexmol.data import PickleDataset



    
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
    
def collate_fn(batch, dict, device='cpu'): # Changed default to cpu for Lightning compliance
    # ... (skipping tokens/coords/distance logic as they are likely fine)
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dict.pad())

    src_coord = [d['net_input.src_coord'] for d in batch]
    src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)

    src_distance = [d['net_input.src_distance'] for d in batch]
    src_distance = collate_tokens_2d(src_distance, pad_idx=0)

    src_edge_type = [d['net_input.src_edge_type'] for d in batch]
    src_edge_type = collate_tokens_2d(src_edge_type, pad_idx=0)

    # Optional 2D graph inputs
    has_edge_input = 'net_input.src_edge_input' in batch[0]
    has_spatial_pos = 'net_input.src_spatial_pos' in batch[0]
    if has_edge_input:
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

    # ROOT CAUSE FIX: Strictly handle target types and shapes for classification vs regression
    raw_targets = [d['target.finetune_target'] for d in batch]
    processed_targets = []
    
    for t in raw_targets:
        tt = torch.as_tensor(t)
        # Flatten to ensure it's not [1] but a scalar-like tensor
        tt = tt.view(-1)
        processed_targets.append(tt)
        
    finetune_target = torch.stack(processed_targets, dim=0).view(-1)
    
    # Root Cause: CrossEntropy (NLLLoss) MUST have Long labels.
    # We check the values: if they are integers (0, 1), we cast to long.
    if finetune_target.numel() > 0:
        if (finetune_target == finetune_target.round()).all():
            finetune_target = finetune_target.long()
        else:
            finetune_target = finetune_target.float()

    smi_name = [d['smi_name'] for d in batch]

    if 'net_input.src_node_feat' in batch[0]:
        src_node_feat_list = [d['net_input.src_node_feat'] for d in batch]
        src_node_feat = pad_sequence(src_node_feat_list, batch_first=True, padding_value=dict.pad())
    else:
        src_node_feat = src_tokens.clone()

    if 'net_input.src_in_degree' in batch[0]:
        src_in_degree = [d['net_input.src_in_degree'] for d in batch]
        src_in_degree = pad_sequence(src_in_degree, batch_first=True, padding_value=dict.pad())
    elif src_spatial_pos is not None:
        src_in_degree = (src_spatial_pos > 0).sum(dim=-1).long()
    else:
        src_in_degree = torch.zeros_like(src_tokens)

    # REMOVED .to(device) - Let Lightning handles device placement
    net_input = {
        "src_tokens": src_tokens,
        "src_coord": src_coord,
        "src_distance": src_distance,
        "src_edge_type": src_edge_type,
        "src_node_feat": src_node_feat,
        "src_in_degree": src_in_degree,
    }
    if src_edge_input is not None:
        net_input["src_edge_input"] = src_edge_input
    if src_spatial_pos is not None:
        net_input["src_spatial_pos"] = src_spatial_pos

    target = {"finetune_target": finetune_target}
    return {"net_input": net_input, "target": target, "smi_name": smi_name}



def load_dataset(dictionary, task, split, args):
    """Load a given dataset split.
    Args:
        split (str): name of the split (e.g., train, valid, test)
    """
    split_path = os.path.join(args.molecular_property_path, task, f'{split}.lmdb')

    remove_hydrogen = getattr(args, "remove_hydrogen", False)
    remove_polar_hydrogen = getattr(args, "remove_polar_hydrogen", False)
    seed = getattr(args, "seed", 42)
    max_atoms = getattr(args, "max_atoms", 256)
    max_seq_len = 512
    conf_size = getattr(args, "conf_size", 11)

    raw_dataset = LMDBDataset(split_path)

    if split == 'train':
        # ROOT CAUSE FIX: Select the correct sampler based on whether 2D features are needed
        if getattr(args, 'train_with_2d', False):
            sample_dataset = ConformerSample2D3DDataset(raw_dataset, seed, "atoms", "coordinates")
        else:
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
    # ROOT CAUSE FIX: Ensure dictionary is passed correctly and max_seq_len is handled
    src_dataset = TokenizeDataset(src_dataset, dictionary)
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
    # ROOT CAUSE FIX: Check existence on raw_dataset to avoid complex wrapper indexing issues
    def _has_field_raw(ds, key):
        try:
            # Check the first item of the underlying LMDB
            if hasattr(ds, 'dataset'):
                return _has_field_raw(ds.dataset, key)
            item = ds[0]
            return key in item
        except Exception:
            return False

    edge_input_dataset = None
    spatial_pos_dataset = None
    node_feat_dataset = None
    in_degree_dataset = None
    
    # Use raw_dataset for field detection as it's the source of truth
    if _has_field_raw(raw_dataset, "edge_input") and _has_field_raw(raw_dataset, "spatial_pos"):
        edge_input_dataset = PadEdgeInputDataset(KeyDataset(dataset, "edge_input"))
        spatial_pos_dataset = PadSTPDataset(KeyDataset(dataset, "spatial_pos"))
    if _has_field_raw(raw_dataset, "x"):
        node_feat_dataset = KeyDataset(dataset, "x")
    if _has_field_raw(raw_dataset, "in_degree"):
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
    # Attach node features if available (align with tokens by adding BOS/EOS)
    if node_feat_dataset is not None:
        node_feat_dataset = PrependAndAppendTokens(node_feat_dataset, dictionary.bos(), dictionary.eos())
        net_input["src_node_feat"] = node_feat_dataset
    if in_degree_dataset is not None:
        in_degree_dataset = PrependAndAppendTokens(in_degree_dataset, dictionary.bos(), dictionary.eos())
        net_input["src_in_degree"] = in_degree_dataset

    # ROOT CAUSE FIX: Ensure target and smi_name datasets are correctly wrapped and have __len__
    target = {
        "finetune_target": RawLabelDataset(tgt_dataset),
    }

    # Use RawArrayDataset only for non-Dataset objects. smi_dataset is already a KeyDataset.
    dataset = {
        "net_input": net_input, 
        "target": target, 
        "smi_name": smi_dataset,
    }
    dataset = NestedDictionaryDataset(dataset)
    return dataset
        
