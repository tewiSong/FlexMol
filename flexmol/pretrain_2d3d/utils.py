import yaml
import os.path as osp
import os


def get_root_dir():
    dirname = os.getcwd()
    dirname_split = dirname.split("/")
    index = dirname_split.index("plMyMol")
    dirname = "/".join(dirname_split[:index + 1])
    return dirname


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
            # self.model_args = DictToObject(conf.get('model_args', {}))
            # self.run_args = DictToObject(conf.get('run_args', {}))
            # self.dataset_args = DictToObject(conf.get('dataset_args', {}))
            self.pretrain_args = DictToObject(conf.get('pretrain_args', {}))
            self.finetune_args = DictToObject(conf.get('finetune_args', {}))
            self.pretrain_2d_args = DictToObject(conf.get('pretrain_2d_args', {}))
            self.pretrain_3d_args = DictToObject(conf.get('pretrain_3d_args', {}))

            