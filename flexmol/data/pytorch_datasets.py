"""
Native PyTorch Dataset implementations
Replace unicore data classes with pure PyTorch implementations
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
from typing import Dict, List, Any, Optional


class Dictionary:
    """Pure PyTorch Dictionary implementation"""
    def __init__(self, symbols=None):
        if symbols is None:
            # Clean default: only basic special tokens
            self.symbols = ['[PAD]', '[CLS]', '[SEP]', '[UNK]']
        else:
            self.symbols = symbols
        self.indices = {s: i for i, s in enumerate(self.symbols)}
    
    @classmethod
    def load(cls, path):
        """Load dictionary from file. Throws error if not found to prevent silent failures."""
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Dictionary file NOT found at: {path}. Check your run.yml configuration.")
            
        with open(path, 'r') as f:
            symbols = [line.strip().split()[0] for line in f if line.strip()]
        return cls(symbols)
    
    def __len__(self):
        return len(self.symbols)
    
    def pad(self):
        return self.index('[PAD]')
    
    def mask(self):
        return self.index('[MASK]')
    
    def unk(self):
        return self.index('[UNK]')
    
    def cls(self):
        return self.index('[CLS]')
    
    def bos(self):
        """Beginning of sequence token"""
        return self.cls()
    
    def eos(self):
        """End of sequence token"""  
        return self.index('[SEP]')
    
    def index(self, symbol):
        """Find index of symbol. Robust against recursion."""
        if symbol in self.indices:
            return self.indices[symbol]
        # Only call unk() if the symbol is NOT [UNK] itself to avoid recursion
        if symbol == '[UNK]':
            raise KeyError("Mandatory token '[UNK]' missing from dictionary!")
        return self.unk()
    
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
    """Nested dictionary dataset for multiple data types.

    Correctly infers dataset length from leaf datasets (not from dict sizes),
    and indexes each leaf consistently without silent fallbacks that mask bugs.
    """
    def __init__(self, data_dict):
        self.data_dict = data_dict

        # Recursively find the length from the leaf datasets
        def _find_length(obj, path=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    l = _find_length(v, f"{path}.{k}" if path else k)
                    if l is not None:
                        return l
                return None
            
            # Check if it's a dataset or array-like
            if hasattr(obj, '__len__'):
                try:
                    length = len(obj)
                    return length
                except (TypeError, AttributeError):
                    pass
            
            return None

        self.length = _find_length(self.data_dict)
        if self.length is None:
            # Fallback for debugging: print structure if length inference fails
            struct = {k: type(v).__name__ for k, v in self.data_dict.items()}
            raise ValueError(f"Could not infer dataset length from nested structure. Keys: {list(struct.keys())}")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        result = {}

        def _index_into(prefix, obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _index_into(f"{prefix}.{k}" if prefix else k, v)
            else:
                # Leaf – expect it to be indexable
                if hasattr(obj, '__getitem__') and not isinstance(obj, (str, bytes)):
                    result[prefix] = obj[idx]
                else:
                    # Scalar or constant shared across samples
                    result[prefix] = obj

        _index_into("", self.data_dict)
        return result

    def set_epoch(self, epoch):
        self.epoch = epoch
        def _set_epoch_recursive(obj):
            if isinstance(obj, dict):
                for v in obj.values():
                    _set_epoch_recursive(v)
            elif hasattr(obj, 'set_epoch'):
                obj.set_epoch(epoch)
        _set_epoch_recursive(self.data_dict)


class BaseWrapperDataset(Dataset):
    """Base wrapper for datasets"""
    def __init__(self, dataset):
        self.dataset = dataset
        self.epoch = 0
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        return self.dataset[index]

    def set_epoch(self, epoch):
        # Store epoch locally and forward if underlying dataset supports it
        self.epoch = 0 if epoch is None else epoch
        if hasattr(self.dataset, 'set_epoch'):
            try:
                self.dataset.set_epoch(self.epoch)
            except Exception:
                pass


class AppendTokenDataset(BaseWrapperDataset):
    """Append token to dataset items (e.g., EOS token to a sequence)"""
    def __init__(self, dataset, token, **kwargs):
        super().__init__(dataset)
        self.token = token
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if isinstance(item, torch.Tensor):
            # Ensure token tensor matches item's feature dimension if multi-dimensional
            if item.dim() > 1:
                # item: [L, D], token_tensor: [1, D]
                D = item.size(-1)
                token_tensor = item.new_full((1, D), self.token)
                return torch.cat([item, token_tensor], dim=0)
            else:
                # item: [L], token_tensor: [1]
                token_tensor = item.new_full((1,), self.token)
                return torch.cat([item, token_tensor], dim=0)
        elif isinstance(item, list):
            return item + [self.token]
        return item


class PrependTokenDataset(BaseWrapperDataset):
    """Prepend token to dataset items (e.g., BOS token to a sequence)"""
    def __init__(self, dataset, token, **kwargs):
        super().__init__(dataset)
        self.token = token
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if isinstance(item, torch.Tensor):
            # Ensure token tensor matches item's feature dimension if multi-dimensional
            if item.dim() > 1:
                # item: [L, D], token_tensor: [1, D]
                D = item.size(-1)
                token_tensor = item.new_full((1, D), self.token)
                return torch.cat([token_tensor, item], dim=0)
            else:
                # item: [L], token_tensor: [1]
                token_tensor = item.new_full((1,), self.token)
                return torch.cat([token_tensor, item], dim=0)
        elif isinstance(item, list):
            return [self.token] + item
        return item


class TokenizeDataset(BaseWrapperDataset):
    """Tokenize dataset items using dictionary, strict by default.

    Supported inputs per sample:
      - numpy array or tensor of numbers -> returned as torch.long
      - numpy array/list/tuple of strings -> mapped via dictionary -> torch.long
      - single string -> split by spaces then mapped -> torch.long

    Any other type will raise TypeError to surface dataset issues early.
    """
    def __init__(self, dataset, dictionary, strict=True, **kwargs):
        super().__init__(dataset)
        self.dictionary = dictionary
        self.strict = strict
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        # single string -> split & map
        if isinstance(item, str):
            tokens = item.split()
            return torch.tensor([self.dictionary.index(t) for t in tokens], dtype=torch.long)
        # numpy array
        if isinstance(item, np.ndarray):
            if item.dtype.kind in ('U', 'S', 'O'):
                flat = item.reshape(-1).tolist()
                ids = [self.dictionary.index(str(t)) for t in flat]
                return torch.tensor(ids, dtype=torch.long)
            return torch.from_numpy(item).long()
        # list/tuple
        if isinstance(item, (list, tuple)):
            if len(item) > 0 and isinstance(item[0], (str, bytes)):
                ids = [self.dictionary.index(str(t)) for t in item]
                return torch.tensor(ids, dtype=torch.long)
            return torch.tensor(item, dtype=torch.long)
        # torch tensor -> ensure long
        if isinstance(item, torch.Tensor):
            return item.long()
        # unknown type
        if self.strict:
            raise TypeError(f"TokenizeDataset received unsupported type {type(item)} at idx={idx}")
        # non-strict fallback: try string mapping
        ids = [self.dictionary.index(str(item))]
        return torch.tensor(ids, dtype=torch.long)


class FromNumpyDataset(Dataset):
    """Dataset from numpy array"""
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx])


class PrependCoordDataset(BaseWrapperDataset):
    """Prepend coordinate point [0.0, 0.0, 0.0] to coordinate dataset"""
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset)
        self.bos_coord = torch.tensor([0.0, 0.0, 0.0])
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        # Convert to torch tensor if needed
        if not isinstance(item, torch.Tensor):
            item = torch.from_numpy(np.array(item)).float()
        # Ensure item is of shape [N, 3]
        if item.dim() == 1 and item.numel() % 3 == 0:
            item = item.view(-1, 3)
        elif item.dim() > 2:
            item = item.view(-1, 3)
        # Prepend BOS coordinate row [0.0, 0.0, 0.0]
        return torch.cat([self.bos_coord.unsqueeze(0), item], dim=0)


class AppendCoordDataset(BaseWrapperDataset):
    """Append coordinate point [0.0, 0.0, 0.0] to coordinate dataset"""
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset)
        self.eos_coord = torch.tensor([0.0, 0.0, 0.0])
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        # Convert to torch tensor if needed
        if not isinstance(item, torch.Tensor):
            item = torch.from_numpy(np.array(item)).float()
        # Ensure item is of shape [N, 3]
        if item.dim() == 1 and item.numel() % 3 == 0:
            item = item.view(-1, 3)
        elif item.dim() > 2:
            item = item.view(-1, 3)
        # Append EOS coordinate row [0.0, 0.0, 0.0]
        return torch.cat([item, self.eos_coord.unsqueeze(0)], dim=0)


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
