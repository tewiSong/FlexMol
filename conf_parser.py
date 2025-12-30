"""
Configuration parser for the project
"""

import yaml
import os.path as osp


class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __repr__(self):
        return str(self.__dict__)


class Cfg:
    def __init__(self, file_name):
        file_path = osp.join('conf', file_name)
        with open(file_path, "r") as f:
            conf = yaml.safe_load(f)
            self.pretrain_args = DictToObject(conf.get('pretrain_args', {}))
            self.preprocess_args = DictToObject(conf.get('preprocess_args', {}))
            self.finetune_args = DictToObject(conf.get('finetune_args', {}))
            self.generation_args = DictToObject(conf.get('generation_args', {}))
            self.pretrain_3d_args = DictToObject(conf.get('pretrain_3d_args', {}))
            self.pretrain_2d_args = DictToObject(conf.get('pretrain_2d_args', {}))