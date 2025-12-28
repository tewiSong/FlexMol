# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import lmdb
import os
import pickle
from functools import lru_cache
import logging
import sys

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


class LMDBDataset:
    def __init__(self, db_path):
        self.db_path = db_path
        assert os.path.isfile(self.db_path), "{} not found".format(self.db_path)
        env = self.connect_db(self.db_path)
        with env.begin() as txn:
            self._keys = list(txn.cursor().iternext(values=False))

    def connect_db(self, lmdb_path, save_to_self=False):
        env = lmdb.open(
            lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
        )
        if not save_to_self:
            return env
        else:
            self.env = env

    def __len__(self):
        return len(self._keys)

    @lru_cache(maxsize=128)
    def __getitem__(self, idx):
        """Fetch item by index using the actual LMDB key list.

        Note: Many LMDB datasets do not use contiguous string keys like "0", "1", ...
        Using the recorded key list ensures we iterate the full dataset correctly
        instead of accidentally reading only a tiny prefix or missing entries.
        """
        if not hasattr(self, "env"):
            self.connect_db(self.db_path, save_to_self=True)
        # Use the recorded LMDB keys to access the datum
        key = self._keys[idx]
        datapoint_pickled = self.env.begin().get(key)
        try:
            # Try standard pickle loading first
            data = pickle.loads(datapoint_pickled)
        except (ModuleNotFoundError, AttributeError) as e:
            # Handle NumPy version compatibility issues
            if 'numpy._core' in str(e) or 'numpy' in str(e):
                try:
                    # Use custom unpickler for NumPy compatibility
                    import io
                    unpickler = NumPyCompatibleUnpickler(io.BytesIO(datapoint_pickled))
                    data = unpickler.load()
                except Exception as e2:
                    # If custom unpickler fails, log and re-raise
                    logger.error(f"Failed to unpickle data at index {idx} with NumPy compatibility fix: {e}, {e2}")
                    raise e2
            else:
                raise
        return data
