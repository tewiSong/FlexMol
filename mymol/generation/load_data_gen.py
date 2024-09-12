# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
sys.path.append("/home/stw/plMyMol")

import logging
import os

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
    RawArrayDataset,
    FromNumpyDataset,
)
from mymol.data import (
    KeyDataset,
    DistanceDataset,
    EdgeTypeDataset,
    NormalizeDataset,
    RightPadDatasetCoord,
    ConformerSampleConfGDataset,
    ConformerSampleConfGV2Dataset,
    data_utils,
)
# from unicore.tasks import UnicoreTask, register_task
# from unicore import checkpoint_utils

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

# logger = logging.getLogger(__name__)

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

    
def collate_with2d_fn(batch, dict, device='cuda'):
    src_tokens = [d['net_input.src_tokens'] for d in batch]
    # src_tokens = batch[:]['net_input.src_tokens']
    src_tokens = pad_sequence(src_tokens, batch_first=True, padding_value=dict.pad())
    src_coord = [d['net_input.src_coord'] for d in batch]
    src_coord = pad_sequence(src_coord, batch_first=True, padding_value=0)
    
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

    spatial_pos_target = [d['target.spatial_pos_target'] for d in batch]
    spatial_pos_target = collate_tokens_2d(spatial_pos_target, pad_idx=0)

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
            # "src_adj_feat": src_adj_feat.to(device),
            "src_edge_input":src_edge_input.to(device),
            "src_spatial_pos":src_spatial_pos.to(device),
            "src_node_feat":src_node_feat.to(device),
            "src_in_degree":src_in_degree.to(device),
        }, {
            "tokens_target": tokens_target.to(device),
            "distance_target": distance_target.to(device),
            "coord_target": coord_target.to(device),
            "spatial_pos_target": spatial_pos_target.to(device),
            "smi_name": smi_name,
        }

    dataset = {"net_input": net_input, "target": target}
    
    return dataset






def load_dataset(self, split, **kwargs):
    """Load a given dataset split.
    Args:
        split (str): name of the data scoure (e.g., bppp)
    """
    split_path = os.path.join(self.args.data, self.args.task_name, split + ".lmdb")
    dataset = LMDBDataset(split_path)
    smi_dataset = KeyDataset(dataset, "smi")
    src_dataset = KeyDataset(dataset, "atoms")
    if not split.startswith("test"):
        sample_dataset = ConformerSampleConfGV2Dataset(
            dataset,
            self.args.seed,
            "atoms",
            "coordinates",
            "target",
            self.args.beta,
            self.args.smooth,
            self.args.topN,
        )
    else:
        sample_dataset = ConformerSampleConfGDataset(
            dataset, self.args.seed, "atoms", "coordinates", "target"
        )
    sample_dataset = NormalizeDataset(sample_dataset, "coordinates")
    sample_dataset = NormalizeDataset(sample_dataset, "target")
    src_dataset = TokenizeDataset(
        src_dataset, self.dictionary, max_seq_len=self.args.max_seq_len
    )
    coord_dataset = KeyDataset(sample_dataset, "coordinates")
    tgt_coord_dataset = KeyDataset(sample_dataset, "target")

    def PrependAndAppend(dataset, pre_token, app_token):
        dataset = PrependTokenDataset(dataset, pre_token)
        return AppendTokenDataset(dataset, app_token)

    tgt_coord_dataset = FromNumpyDataset(tgt_coord_dataset)
    tgt_coord_dataset = PrependAndAppend(tgt_coord_dataset, 0.0, 0.0)
    tgt_distance_dataset = DistanceDataset(tgt_coord_dataset)

    src_dataset = PrependAndAppend(
        src_dataset, self.dictionary.bos(), self.dictionary.eos()
    )
    edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
    coord_dataset = FromNumpyDataset(coord_dataset)
    coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
    distance_dataset = DistanceDataset(coord_dataset)

    nest_dataset = NestedDictionaryDataset(
        {
            "net_input": {
                "src_tokens": RightPadDataset(
                    src_dataset,
                    pad_idx=self.dictionary.pad(),
                ),
                "src_coord": RightPadDatasetCoord(
                    coord_dataset,
                    pad_idx=0,
                ),
                "src_distance": RightPadDataset2D(
                    distance_dataset,
                    pad_idx=0,
                ),
                "src_edge_type": RightPadDataset2D(
                    edge_type,
                    pad_idx=0,
                ),
            },
            "target": {
                "coord_target": RightPadDatasetCoord(
                    tgt_coord_dataset,
                    pad_idx=0,
                ),
                "distance_target": RightPadDataset2D(
                    tgt_distance_dataset,
                    pad_idx=0,
                ),
            },
            "smi_name": RawArrayDataset(smi_dataset),
        },
    )
    return nest_dataset


    # def build_model(self, args):
    #     from unicore import models

    #     model = models.build_model(args, self)
    #     if args.finetune_mol_model is not None:
    #         print("load pretrain model weight from...", args.finetune_mol_model)
    #         state = checkpoint_utils.load_checkpoint_to_cpu(
    #             args.finetune_mol_model,
    #         )
    #         model.unimol.load_state_dict(state["model"], strict=False)
    #     return model
