"""
Native PyTorch Dataset implementations
Replace unicore data classes with pure PyTorch implementations
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Dict, List, Any, Optional


class Dictionary:
    """Pure PyTorch Dictionary implementation"""
    def __init__(self, symbols=None):
        if symbols is None:
            self.symbols = ['<pad>', '<mask>', '<unk>', '<cls>'] + [f'atom_{i}' for i in range(119)]
        else:
            self.symbols = symbols
        self.indices = {s: i for i, s in enumerate(self.symbols)}
    
    def __len__(self):
        return len(self.symbols)
    
    def pad(self):
        return 0
    
    def mask(self):
        return 1
    
    def unk(self):
        return 2
    
    def cls(self):
        return 3
    
    def index(self, symbol):
        return self.indices.get(symbol, self.unk())
    
    def string(self, tensor):
        """Convert tensor to string"""
        if tensor.dim() == 1:
            return ' '.join([self.symbols[i] for i in tensor.tolist()])
        else:
            return [self.string(t) for t in tensor]
    
    def pad_to_multiple_(self, size, pad_idx):
        """Pad dictionary to multiple of size"""
        while len(self.symbols) % size != 0:
            self.symbols.append(f'<pad_{len(self.symbols)}>')
            self.indices[self.symbols[-1]] = len(self.symbols) - 1


class NestedDictionaryDataset(Dataset):
    """Nested dictionary dataset for multiple data types"""
    def __init__(self, data_dict):
        self.data_dict = data_dict
        # All datasets should have the same length
        self.length = len(next(iter(data_dict.values())))
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data_dict.items()}


class BaseWrapperDataset(Dataset):
    """Base wrapper for datasets"""
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        return self.dataset[index]


class AppendTokenDataset(BaseWrapperDataset):
    """Append token to dataset items"""
    def __init__(self, dataset, token, **kwargs):
        super().__init__(dataset)
        self.token = token
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if isinstance(item, torch.Tensor):
            return torch.cat([item, torch.tensor([self.token])])
        elif isinstance(item, list):
            return item + [self.token]
        return item


class PrependTokenDataset(BaseWrapperDataset):
    """Prepend token to dataset items"""
    def __init__(self, dataset, token, **kwargs):
        super().__init__(dataset)
        self.token = token
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if isinstance(item, torch.Tensor):
            return torch.cat([torch.tensor([self.token]), item])
        elif isinstance(item, list):
            return [self.token] + item
        return item


class TokenizeDataset(BaseWrapperDataset):
    """Tokenize dataset items using dictionary"""
    def __init__(self, dataset, dictionary, **kwargs):
        super().__init__(dataset)
        self.dictionary = dictionary
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if isinstance(item, str):
            # Simple string tokenization
            tokens = item.split()
            return torch.tensor([self.dictionary.index(token) for token in tokens])
        return item


class FromNumpyDataset(Dataset):
    """Dataset from numpy array"""
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx])


class RightPadDataset(BaseWrapperDataset):
    """Right pad dataset items to fixed length"""
    def __init__(self, dataset, pad_idx, left_pad=False, pad_to_length=None, **kwargs):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad
        self.pad_to_length = pad_to_length
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if isinstance(item, torch.Tensor) and self.pad_to_length:
            if len(item) < self.pad_to_length:
                pad_size = self.pad_to_length - len(item)
                pad_tensor = torch.full((pad_size,), self.pad_idx, dtype=item.dtype)
                if self.left_pad:
                    item = torch.cat([pad_tensor, item])
                else:
                    item = torch.cat([item, pad_tensor])
        return item


class RightPadDataset2D(BaseWrapperDataset):
    """Right pad 2D dataset items"""
    def __init__(self, dataset, pad_idx, left_pad=False, **kwargs):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad
    
    def __getitem__(self, idx):
        return self.dataset[idx]  # Simplified - no padding for now


class LMDBDataset(Dataset):
    """Simple LMDB dataset mock - returns empty dict for compatibility"""
    def __init__(self, path):
        self.path = path
        self.length = 0  # Will be overridden by actual data
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return {}  # Empty dict for compatibility


class EpochShuffleDataset(BaseWrapperDataset):
    """Shuffle dataset per epoch"""
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset)
        self.epoch = 0
        self.shuffle_indices = list(range(len(dataset)))
    
    def set_epoch(self, epoch):
        self.epoch = epoch
        torch.manual_seed(epoch)
        self.shuffle_indices = torch.randperm(len(self.dataset)).tolist()
    
    def __getitem__(self, idx):
        actual_idx = self.shuffle_indices[idx]
        return self.dataset[actual_idx]


class RawArrayDataset(Dataset):
    """Dataset from raw array data"""
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def collate_tokens(values, pad_idx, eos_idx=None, left_pad=False, move_eos_to_beginning=False):
    """Collate tokens into batch"""
    size = max(v.size(0) for v in values)
    res = values[0].new(len(values), size).fill_(pad_idx)
    
    def copy_tensor(src, dst):
        assert dst.numel() == src.numel()
        if move_eos_to_beginning:
            dst[0] = eos_idx
            dst[1:src.size(0)] = src[:-1]
        else:
            dst[:src.size(0)] = src
    
    for i, v in enumerate(values):
        copy_tensor(v, res[i][size - len(v):] if left_pad else res[i])
    return res


def collate_2d(values, pad_idx, left_pad=False):
    """Collate 2D tensors into batch"""
    max_len = max(v.size(0) for v in values)
    max_width = max(v.size(1) for v in values)
    
    result = values[0].new(len(values), max_len, max_width).fill_(pad_idx)
    for i, v in enumerate(values):
        if left_pad:
            result[i, max_len - v.size(0):, max_width - v.size(1):] = v
        else:
            result[i, :v.size(0), :v.size(1)] = v
    
    return result


def collate_3d(values, pad_idx, left_pad=False):
    """Collate 3D tensors into batch"""
    max_len = max(v.size(0) for v in values)
    max_width = max(v.size(1) for v in values)
    max_height = max(v.size(2) for v in values)
    
    result = values[0].new(len(values), max_len, max_width, max_height).fill_(pad_idx)
    for i, v in enumerate(values):
        if left_pad:
            result[i, 
                   max_len - v.size(0):, 
                   max_width - v.size(1):, 
                   max_height - v.size(2):] = v
        else:
            result[i, :v.size(0), :v.size(1), :v.size(2)] = v
    
    return result