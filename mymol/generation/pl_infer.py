#!/usr/bin/env python3 -u
# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
import pickle
import torch
from unicore import checkpoint_utils, distributed_utils, options, utils
from unicore.logging import progress_bar
from unicore import tasks
import argparse
from mymol.generation import load_dataset
from torch.utils.data import DataLoader
from mymol.generation import collate_fn
from mymol.models import UnimolConfGModel
from mymol.losses import MolConfGLoss
from unicore.data import Dictionary
import yaml
import os.path as osp
from tqdm import tqdm

class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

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
            self.generation_args = DictToObject(conf.get('generation_args', {}))



logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("unimol.inference")


def main():
    parser = argparse.ArgumentParser(description="Molecule inference")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for inference")
    parser.add_argument("--path", type=str, default='tb_logs/generation/qm9/version_27/checkpoints/best-checkpoint.ckpt', help="Path to the checkpoint file")
    parser.add_argument("--results_path", type=str, default='mymol/generation', help="Path to save results")
    parser.add_argument("--task_name", type=str, help="Task name for molecule generation")
    parser.add_argument("--valid_subset", type=str, default="test", help="Validation dataset")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of workers for dataloader")
    parser.add_argument("--fp16", type=bool, default=True, help="Use FP16 precision")
    parser.add_argument("--device_id", type=int, default=0, help="CUDA device ID")
    parser.add_argument("--cpu", action="store_true", help="Force CPU usage")
    args =  parser.parse_args()

    assert (
        args.batch_size is not None
    ), "Must specify batch size either with --batch-size"

    use_fp16 = args.fp16
    use_cuda = torch.cuda.is_available() and not args.cpu

    if use_cuda:
        torch.cuda.set_device(args.device_id)

    # if args.distributed_world_size > 1:
    #     data_parallel_world_size = distributed_utils.get_data_parallel_world_size()
    #     data_parallel_rank = distributed_utils.get_data_parallel_rank()
    # else:
    #     data_parallel_world_size = 1
    #     data_parallel_rank = 0
    cfg = Cfg("run.yml")
    # Load model
    logger.info("loading model(s) from {}".format(args.path))
    # state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    # task = tasks.setup_task(args)
    # model = task.build_model(args)
    # model.load_state_dict(state["model"], strict=False)

    dictionary = Dictionary.load('../dataset/unimol_pretrain/dict.txt')
    mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
    loss = MolConfGLoss(dictionary, cfg.generation_args)
    model = UnimolConfGModel(cfg.generation_args, dictionary)
    if use_cuda:
        model = model.cuda()
        if use_fp16:
            model.half()

    # Move models to GPU
    if use_cuda:
        model.cuda()
        # fp16 only supported on CUDA for fused kernels
        if use_fp16:
            model.half()

    # Print args
    logger.info(args)


    # for subset in args.valid_subset.split(","):
    #     try:
    #         task.load_dataset(subset, combine=False, epoch=1)
    #         dataset = task.dataset(subset)
    #     except KeyError:
    #         raise Exception("Cannot find dataset: " + subset)
    
    lmdb_data_test = load_dataset(dictionary, split='test', args=cfg.generation_args)
    dataloader = DataLoader(lmdb_data_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=lambda batch: collate_fn(batch, dictionary))

    if not os.path.exists(args.results_path):
        os.makedirs(args.results_path)
    # try:
    #     fname = (args.path).split("/")[-2]
    # except:
    #     fname = 'infer'


    fname = 'infer'
    save_path = os.path.join(args.results_path, fname + "_test" + ".out.pkl")


    log_outputs = []
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():
        for batch in tqdm(dataloader):
            if use_cuda:
                outputs_valid = model(**batch['net_input'])
                _, sample_size, logging_output = loss(output=outputs_valid, sample=batch)

            log_outputs.append(logging_output)
    # Initialize data iterator
    # itr = task.get_batch_iterator(
    #     dataset=dataset,
    #     batch_size=args.batch_size,
    #     ignore_invalid_inputs=True,
    #     required_batch_size_multiple=args.required_batch_size_multiple,
    #     seed=args.seed,
    #     num_shards=data_parallel_world_size,
    #     shard_id=data_parallel_rank,
    #     num_workers=args.num_workers,
    #     data_buffer_size=args.data_buffer_size,
    # ).next_epoch_itr(shuffle=False)
    # progress = progress_bar.progress_bar(
    #     itr,
    #     log_format=args.log_format,
    #     log_interval=args.log_interval,
    #     prefix=f"valid on '{subset}' subset",
    #     default_log_format=("tqdm" if not args.no_progress_bar else "simple"),
    # )
    # log_outputs = []
    # for i, sample in enumerate(progress):
    #     sample = utils.move_to_cuda(sample) if use_cuda else sample
    #     if len(sample) == 0:
    #         continue
    #     _, _, log_output = task.valid_step(sample, model, loss, test=True)
    #     progress.log({}, step=i)
    #     log_outputs.append(log_output)
    pickle.dump(log_outputs, open(save_path, "wb"))
    logger.info("Done inference! ")




if __name__ == "__main__":
    main()
