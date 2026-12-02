"""Independent setup and teacher-forced training adapter for the bridge pilot."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.datasets.ordered_stroke import collate_ordered_strokes
from models.datasets.single_stroke import collate_single_strokes
from models.networks.ordered_stroke import MODE as STROKE_MODE
from models.networks.single_stroke import MODE as POINT_MODE
from models.networks.stroke_bridge import MODE, BridgePointModel, BridgeStrokeModel, StrokeCondition
from models.training.single_stroke import local_path, to_device


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def checked_checkpoint(path, expected, mode):
    path = local_path(path)
    actual = sha256(path)
    if actual != expected:
        raise ValueError('checkpoint SHA256 mismatch: ' + str(path))
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('training_mode') != mode:
        raise ValueError('wrong checkpoint mode: ' + str(path))
    return checkpoint


def initialize(config, device):
    if config['training_mode'] != MODE:
        raise ValueError('bridge config requires its own training mode')
    stroke_ck = checked_checkpoint(config['stroke_checkpoint'], config['stroke_checkpoint_sha256'], STROKE_MODE)
    point_ck = checked_checkpoint(config['point_checkpoint'], config['point_checkpoint_sha256'], POINT_MODE)
    # Construct identical base models before initializing optional parameters.
    torch.manual_seed(config['seed'])
    stroke = BridgeStrokeModel(**stroke_ck['config']['model'])
    stroke.load_state_dict(stroke_ck['model'], strict=True)
    stroke.to(device).eval().requires_grad_(False)
    point = BridgePointModel(**point_ck['config']['model'], **config['bridge'])
    point.initialize_base(point_ck['model'])
    point.to(device)
    if config['bridge']['source_dim'] != stroke.dim:
        raise ValueError('bridge source_dim disagrees with frozen stroke model')
    if (config['decode_max_points'] > point.max_points
            or config['decode_max_strokes'] > stroke.max_strokes):
        raise ValueError('decode limits exceed the frozen source capacity')
    return stroke, point, dict(stroke=stroke_ck['config']['model'], point=point_ck['config']['model'])


def load_point_checkpoint(path, device, expected_source_sha256=None):
    checkpoint = torch.load(local_path(path), map_location='cpu', weights_only=False)
    if checkpoint.get('training_mode') != MODE:
        raise ValueError('not an independent bridge checkpoint; initialize legacy weights explicitly')
    config = checkpoint['config']
    if expected_source_sha256 is not None and config['stroke_checkpoint_sha256'] != expected_source_sha256:
        raise ValueError('bridge was trained with a different stroke source')
    point = BridgePointModel(**checkpoint['architecture']['point'], **config['bridge'])
    point.load_state_dict(checkpoint['model'], strict=True)
    return point.to(device), checkpoint


def selected_ids(config, catalog):
    path = local_path(config['screening_manifest'])
    if sha256(path) != config['screening_manifest_sha256']:
        raise ValueError('screening manifest changed')
    manifest = json.loads(path.read_text())
    if sha256(local_path(config['split_file'])) != manifest['parent_split_sha256']:
        raise ValueError('parent split changed')
    selected = {name: manifest[name + '_ids'] for name in ('train', 'val')}
    for name, ids in selected.items():
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(catalog.split[name + '_ids']):
            raise ValueError('screening IDs must be unique members of the original ' + name)
    if set(selected['train']) & set(selected['val']):
        raise ValueError('train/val overlap')
    if (set(selected['train']) | set(selected['val'])) & set(catalog.split['test_ids']):
        raise ValueError('test IDs forbidden in bridge screening')
    return selected


def prepare_teacher_forced_batch(stroke, samples, device, variant, max_points):
    """GT prefixes only for training/diagnosis; never call this in cascade inference.

    Slot k's token and predicted soft mask only see GT masks < k. Current GT
    masks/starts build the unchanged point input and target, not bridge features.
    No geometric augmentation is allowed without transforming BOTH stages.
    """
    if stroke.training or any(parameter.requires_grad for parameter in stroke.parameters()):
        raise ValueError('bridge source must be frozen and eval-mode')
    batch = to_device(collate_ordered_strokes(samples), device)
    conditions = None
    with torch.no_grad():
        output = None if variant == 'none' else stroke(batch['images'], batch['history_masks'], batch['history_active'])
    point_samples, owners = [], []
    for i, sample in enumerate(samples):
        for k, path in enumerate(sample['trajectories_xyw_px']):
            if not 1 <= len(path) <= max_points:
                raise ValueError('GT trajectory exceeds capacity; no truncation')
            point_samples.append(dict(
                image=torch.where(sample['masks'][k][None] >= .5, sample['image'], torch.ones_like(sample['image'])),
                points=torch.as_tensor(np.asarray(path, np.float32) / np.array([255, 255, 256], np.float32)),
                sample_id=sample['sample_id'], stroke_index=k))
            owners.append((i, k))
    if not point_samples:
        raise ValueError('empty training batch')
    if output is not None:
        owner = torch.tensor([i for i, _ in owners], device=device)
        slot = torch.tensor([k for _, k in owners], device=device)
        conditions = StrokeCondition(output['stroke_tokens'][owner, slot].detach())
        if variant == 'token_spatial':
            conditions.pixel_features = output['pixel_features'].index_select(0, owner).detach()
            conditions.mask_probabilities = F.interpolate(output['mask_logits'][owner, slot, None],
                (256, 256), mode='bilinear', align_corners=False)[:, 0].sigmoid().detach()
    return to_device(collate_single_strokes(point_samples), device), conditions


def slice_point_batch(batch, condition, start, stop):
    """Chunk strokes without changing their per-stroke loss normalization."""
    size = len(batch['images'])
    stop = min(stop, size)
    if not 0 <= start < stop:
        raise ValueError('invalid stroke chunk')
    sliced = {key: value[start:stop] if isinstance(value, torch.Tensor) and value.ndim and len(value) == size
              else value[start:stop] if key == 'keys' else value for key, value in batch.items()}
    context = None if condition is None else condition.index_select(torch.arange(start, stop, device=batch['images'].device))
    return sliced, context
