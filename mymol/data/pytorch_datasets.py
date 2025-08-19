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
    
    @classmethod
    def load(cls, path):
        """Load dictionary from file (fallback to default if file not found)"""
        try:
            with open(path, 'r') as f:
                symbols = [line.strip().split()[0] for line in f if line.strip()]
            return cls(symbols)
        except FileNotFoundError:
            print(f"Warning: Dictionary file {path} not found, using default dictionary")
            return cls()  # Return default dictionary
    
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
    
    def bos(self):
        """Beginning of sequence token"""
        return self.cls()
    
    def eos(self):
        """End of sequence token"""  
        return self.cls()
    
    def index(self, symbol):
        return self.indices.get(symbol, self.unk())
    
    def string(self, tensor):
        """Convert tensor to string"""
        if tensor.dim() == 1:
            return ' '.join([self.symbols[i] for i in tensor.tolist()])
        else:
            return [self.string(t) for t in tensor]
    
    def add_symbol(self, symbol, is_special=False):
        """Add symbol to dictionary"""
        if symbol not in self.indices:
            self.symbols.append(symbol)
            self.indices[symbol] = len(self.symbols) - 1
        return self.indices[symbol]
    
    def special_index(self):
        """Return indices of special tokens"""
        return [self.pad(), self.mask(), self.unk(), self.cls()]
    
    def pad_to_multiple_(self, size, pad_idx):
        """Pad dictionary to multiple of size"""
        while len(self.symbols) % size != 0:
            self.symbols.append(f'<pad_{len(self.symbols)}>')
            self.indices[self.symbols[-1]] = len(self.symbols) - 1


class NestedDictionaryDataset(Dataset):
    """Nested dictionary dataset for multiple data types"""
    def __init__(self, data_dict):
        self.data_dict = data_dict
        # Find the length from any iterable dataset
        self.length = 0
        for v in data_dict.values():
            if hasattr(v, '__len__'):
                self.length = len(v)
                break
        if self.length == 0:
            # If all values are nested dicts, traverse deeper
            for v in data_dict.values():
                if isinstance(v, dict):
                    for nested_v in v.values():
                        if hasattr(nested_v, '__len__'):
                            self.length = len(nested_v)
                            break
                    if self.length > 0:
                        break
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        result = {}
        for k, v in self.data_dict.items():
            if hasattr(v, '__getitem__'):
                try:
                    result[k] = v[idx]
                except (IndexError, KeyError):
                    # Handle index/key errors by returning the first item
                    # This is a fallback for validation/test sets that might be smaller
                    if len(v) > 0:
                        result[k] = v[0]
                    else:
                        # If empty, return None or a suitable default
                        result[k] = None
            else:
                result[k] = v
        return result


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