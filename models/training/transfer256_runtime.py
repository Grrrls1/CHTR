"""Recorded runtime retuning and deterministic CPU prefetch for Transfer256."""
import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.datasets.single_stroke import collate_single_strokes
from models.networks.single_stroke import MODE
from models.training.single_stroke import signature


def validate_runtime_change(checkpoint, config, catalog):
    old = checkpoint['config']
    if checkpoint.get('training_mode') != MODE or checkpoint.get('signature') != signature(old, catalog):
        raise ValueError('runtime change requires a valid original data/model signature')
    allowed = {'microbatch_size', 'eval_batch_size', 'epochs', 'threads',
               'num_workers', 'eval_num_workers', 'prefetch_factor', 'pin_memory'}
    changed = {key for key in old.keys() | config.keys() if old.get(key) != config.get(key)}
    if changed - allowed:
        raise ValueError('runtime change altered protected settings: ' + ', '.join(sorted(changed-allowed)))
    if config['epochs'] < checkpoint['epoch']:
        raise ValueError('new epoch cap is below completed training')
    return {key: dict(old=old.get(key), new=config.get(key)) for key in sorted(changed)}


def worker_init(worker_id):
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


class MicrobatchSampler:
    def __init__(self, order, indices, cursor, effective, microbatch):
        self.order, self.indices, self.cursor = order, indices, cursor
        self.effective, self.microbatch = effective, microbatch

    def __iter__(self):
        for begin in range(self.cursor, len(self.order), self.effective):
            group = self.order[begin:begin+self.effective]
            for offset in range(0, len(group), self.microbatch):
                yield [self.indices[position] for position in group[offset:offset+self.microbatch]]

    def __len__(self):
        remaining = len(self.order)-self.cursor
        complete, tail = divmod(remaining, self.effective)
        return complete * math.ceil(self.effective/self.microbatch) + math.ceil(tail/self.microbatch)


def loader_options(config, workers_key):
    workers = config.get(workers_key, 0)
    if type(workers) is not int or workers < 0:
        raise ValueError('invalid ' + workers_key)
    options = dict(num_workers=workers, pin_memory=config.get('pin_memory', False),
                   worker_init_fn=worker_init,
                   generator=torch.Generator().manual_seed(config.get('seed', 42)))
    if workers:
        options['prefetch_factor'] = config.get('prefetch_factor', 2)
        options['timeout'] = 120
    return options


def training_loader(dataset, order, indices, cursor, config):
    options = loader_options(config, 'num_workers')
    options['generator'].manual_seed(config['seed'] + dataset.render_epoch)
    sampler = MicrobatchSampler(order, indices, cursor, config['batch_size'], config['microbatch_size'])
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_single_strokes, **options)


def validation_loader(dataset, indices, config):
    return DataLoader(Subset(dataset, indices), batch_size=config['eval_batch_size'],
                      collate_fn=validation_collate,
                      **loader_options(config, 'eval_num_workers'))


def validation_collate(samples):
    return samples, collate_single_strokes(samples)


def batch_to_device(batch, device, non_blocking=False):
    return {key: value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor)
            else value for key, value in batch.items()}
