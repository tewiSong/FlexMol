# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import lmdb
import os
import pickle
from functools import lru_cache
import logging
import sys
import copy
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Compatibility fix for NumPy version mismatch in pickle files
# This handles the case where data was pickled with NumPy 2.x but loaded with NumPy 1.x
class NumPyCompatibleUnpickler(pickle.Unpickler):
    """Custom unpickler that handles NumPy version compatibility issues"""
    def find_class(self, module, name):
        # Handle NumPy 2.x to 1.x compatibility
        # NumPy 2.x uses numpy._core.* while NumPy 1.x uses numpy.core.*
        if module.startswith('numpy._core.'):
            # Map numpy._core.* to numpy.core.* for NumPy 1.x compatibility
            new_module = module.replace('numpy._core.', 'numpy.core.')
            try:
                return super().find_class(new_module, name)
            except (AttributeError, ModuleNotFoundError):
                # If that fails, try to get from numpy directly
                try:
                    import numpy as np
                    # Try common mappings
                    if name in ['ndarray', 'array', 'dtype', 'array']:
                        return getattr(np, name)
                    # Try to get from numpy.core
                    from numpy.core import numeric
                    if hasattr(numeric, name):
                        return getattr(numeric, name)
                except (ImportError, AttributeError):
                    pass
        return super().find_class(module, name)


class LMDBDataset(Dataset):
    def __init__(self, db_path):
        self.db_path = db_path
        assert os.path.isfile(self.db_path), "{} not found".format(self.db_path)
        env = self.connect_db(self.db_path, save_to_self=True)
        with env.begin() as txn:
            self._keys = list(txn.cursor().iternext(values=False))
        self._cache = {}

    def __len__(self):
        return len(self._keys)

    @staticmethod
    @lru_cache(maxsize=32)
    def _cached_env(db_path):
        # ROOT CAUSE FIX: Auto-detect if path is a directory or a single file
        is_subdir = os.path.isdir(db_path)
        return lmdb.open(
            db_path,
            subdir=is_subdir,
            max_readers=1,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def connect_db(self, db_path, save_to_self=False):
        env = self._cached_env(db_path)
        if save_to_self or not hasattr(self, "env"):
            self.env = env
        return env

    def __getitem__(self, idx):
        # ROOT CAUSE FIX: Use instance-level cache instead of class-level @lru_cache.
        if idx in self._cache:
            return copy.deepcopy(self._cache[idx])

        if not hasattr(self, "env"):
            self.connect_db(self.db_path, save_to_self=True)
        
        key = self._keys[idx]
        datapoint_pickled = self.env.begin().get(key)
        try:
            data = pickle.loads(datapoint_pickled)
        except (ModuleNotFoundError, AttributeError) as e:
            import io
            unpickler = NumPyCompatibleUnpickler(io.BytesIO(datapoint_pickled))
            data = unpickler.load()

        self._cache[idx] = data
        return copy.deepcopy(data)
