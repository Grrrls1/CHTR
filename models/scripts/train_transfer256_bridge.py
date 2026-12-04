"""Transfer256 bridge continuation with full-data validation and val stopping.

No historical entry point is patched. No test data is used by this runner.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.datasets.ordered_stroke import OrderedStrokeDataset
from models.losses.single_stroke import single_stroke_loss
from models.networks.single_stroke import SingleStrokeModel
from models.networks.stroke_bridge import MODE, recover_bridge_trajectories
from models.training.single_stroke import make_catalog, local_path
from models.training.single_stroke_evaluation import raster, iou
from models.training.two_stage_metrics import compare_trajectories
from models.training.casia_benchmark_metrics import trajectory_metrics
from models.training.ordered_stroke import atomic_checkpoint
from models.training.early_stopping import EarlyStopping
from models.training.stroke_bridge import (initialize, load_point_checkpoint, prepare_teacher_forced_batch,
    selected_ids, sha256, slice_point_batch, write_json)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def runtime_sources():
    names = ['models/scripts/train_transfer256_bridge.py', 'models/networks/stroke_bridge.py',
             'models/training/stroke_bridge.py', 'models/networks/ordered_stroke.py',
             'models/networks/single_stroke.py', 'models/datasets/ordered_stroke.py',
             'models/datasets/single_stroke.py', 'models/datasets/dataset_split.py',
             'models/losses/single_stroke.py', 'models/training/single_stroke.py',
             'models/training/single_stroke_evaluation.py', 'models/training/two_stage_metrics.py',
             'models/training/casia_benchmark_metrics.py', 'models/training/casia_metrics.py',
             'models/training/ordered_stroke.py']
    return {name: sha256(ROOT / name) for name in names}


def validate(config):
    if config['training_mode'] != MODE or config['conditioning_source'] != 'teacher_forced_previous_masks':
        raise ValueError('unsupported mode/conditioning source')
    if config['selection_metric'] != 'image_char_iou' or config.get('augment', False):
        raise ValueError('this pilot uses val ImageCharIoU, no geometric augmentation')
    for key in ('epochs', 'char_microbatch', 'effective_char_batch', 'point_microbatch',
                'point_eval_batch', 'decode_max_points', 'decode_max_strokes', 'threads'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    for key in ('base_learning_rate', 'bridge_learning_rate', 'grad_clip', 'width_weight', 'valid_weight'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(key + ' must be positive and finite')
    if not 0 < config['validity_threshold'] < 1 or not 0 < config['cosine_final_factor'] <= 1:
        raise ValueError('invalid threshold or scheduler factor')
    if config['weight_decay'] < 0 or not math.isfinite(config['weight_decay']):
        raise ValueError('invalid weight decay')


def audit(config, device, output):
    stroke, point, architecture = initialize(config, device)
    set_seed(config['seed'])
    images = torch.rand(1, 1, 256, 256, device=device)
    history = torch.tensor([[[.25, .3, .04], [.3, .35, .04], [.35, .4, .05]]], device=device)
    active = torch.ones(1, 3, dtype=torch.bool, device=device)
    from models.networks.stroke_bridge import StrokeCondition
    with torch.no_grad():
        source = stroke(images, images.new_zeros(1, 0, 256, 256), torch.zeros(1, 0, dtype=torch.bool, device=device))
        context = StrokeCondition(source['stroke_tokens'][:, 0], source['pixel_features'],
            torch.nn.functional.interpolate(source['mask_logits'][:, :1], (256, 256),
                                             mode='bilinear', align_corners=False)[:, 0].sigmoid())
        legacy = SingleStrokeModel(**architecture['point']).to(device).eval()
        legacy.load_state_dict({key: value for key, value in point.state_dict().items() if not key.startswith('bridge_')})
        point.eval()
        old = legacy(images, history, active)
        new = point(images, history, active, context)
        for key in old:
            torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
        old_paths = legacy.generate(images, history[:, 0], max_points=4)
        new_paths = point.generate(images, history[:, 0], max_points=4, condition=context)
        for before, after in zip(old_paths, new_paths):
            torch.testing.assert_close(before['points'], after['points'], rtol=0, atol=0)
            if before['stop_reason'] != after['stop_reason']:
                raise AssertionError('initial generation stopping differs')
    del legacy
    point.train()
    batch = dict(targets=history.roll(-1, 1), active=active,
                 valid=torch.tensor([[True, True, False]], device=device))
    optimizer = torch.optim.AdamW(point.parameters(), lr=1e-4, weight_decay=0.)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction = point(images, history, active, context)
        loss, _ = single_stroke_loss(prediction, batch)
        if not torch.isfinite(loss):
            raise AssertionError('nonfinite loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in point.parameters()):
            raise AssertionError('nonfinite gradients')
        optimizer.step()
    if any(p.grad is not None for p in stroke.parameters()):
        raise AssertionError('frozen source received gradients')
    if point.bridge_variant != 'none':
        gradient = point.bridge_encoder.token[1].weight.grad
        if gradient is None or float(gradient.abs().sum()) == 0:
            raise AssertionError('new condition encoder is disconnected')
    write_json(output, dict(passed=True, device=str(device), bridge=config['bridge'],
        initialization_logits_exact=True, initialization_generation_exact=True,
        two_backward_updates_finite=True, source_frozen=True,
        total_point_parameters=sum(p.numel() for p in point.parameters()),
        added_bridge_parameters=sum(p.numel() for name, p in point.named_parameters() if name.startswith('bridge_')),
        point_capacity=point.max_points, audit_decode_cap=4,
        scope='synthetic engineering audit; not dataset evaluation or a performance result',
        runtime_sources=runtime_sources()))


@torch.no_grad()
def evaluate(stroke, point, dataset, config, device, output):
    """Only the fixed original-val subset. GT is read after image-only prediction."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'predictions').mkdir()
    previous = point.training
    point.eval()
    rows = []
    began = time.monotonic()
    try:
        with (output / 'characters.jsonl').open('w') as stream:
            for index in range(len(dataset)):
                sample = dataset[index]
                result = recover_bridge_trajectories(stroke, point, sample['image'][None].to(device),
                    max_strokes=config['decode_max_strokes'], max_points=config['decode_max_points'],
                    stroke_threshold=config['validity_threshold'], point_threshold=config['validity_threshold'],
                    point_batch_size=config['point_eval_batch'])[0]
                row, paths = compare_trajectories(sample['trajectories_xyw_px'], result['strokes'])
                image = np.rint(sample['image'][0].numpy() * 255).astype(np.uint8)
                foreground = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1].astype(bool)
                predicted = np.logical_or.reduce([raster(path) for path in paths]) if paths else np.zeros((256, 256), bool)
                row.update(sample_id=sample['sample_id'], image_char_iou=iou(foreground, predicted),
                           stroke_count_mae=abs(len(paths) - len(sample['masks'])),
                           stroke_count_exact=float(len(paths) == len(sample['masks'])),
                           **trajectory_metrics(image, sample['trajectories_xyw_px'], paths))
                masks = result['instances']['masks'].cpu().numpy() >= .5
                truth = sample['masks'].numpy() >= .5
                common = min(len(masks), len(truth))
                row['ordered_mask_iou'] = sum(iou(masks[k], truth[k]) for k in range(common)) / max(len(masks), len(truth), 1)
                token = hashlib.sha256(sample['sample_id'].encode()).hexdigest()
                offsets = np.r_[0, np.cumsum([len(path) for path in paths])].astype(np.int64)
                path = output / 'predictions' / (token + '.npz')
                np.savez_compressed(path, points_xyw_px=np.concatenate(paths) if paths else np.empty((0, 3), np.float32),
                    stroke_offsets=offsets, mask_probabilities=result['instances']['masks'].cpu().numpy(),
                    starts_xyw=result['instances']['starts'].cpu().numpy(),
                    stroke_tokens=result['instances']['stroke_tokens'].cpu().numpy(),
                    stop_reasons=np.asarray([r['stop_reason'] for r in result['strokes']], dtype='U16'), image_size=256)
                row.update(prediction=str(path.relative_to(output)), prediction_sha256=sha256(path))
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                rows.append(row)
                if (index + 1) % 10 == 0:
                    print(f'[bridge-val] {index + 1}/{len(dataset)} {time.monotonic() - began:.1f}s', flush=True)
        names = ('image_char_iou', 'ordered_trajectory_iou', 'character_trajectory_iou', 'aiou', 'ldtw_px',
                 'aligned_xy_mae_px', 'aligned_width_mae_px', 'aligned_endpoint_l2_px',
                 'aligned_point_count_mae', 'stroke_count_mae', 'stroke_count_exact', 'ordered_mask_iou')
        summary = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
                   if any(r[key] is not None for r in rows) else None for key in names}
        summary.update(characters=len(rows), split='val', full_parent_split=False,
            aggregation='equal characters; aligned errors omit characters with no aligned stroke',
            undefined_ldtw_characters=sum(row['ldtw_px'] is None for row in rows),
            point_truncated=sum(row['truncated'] for row in rows),
            point_predicted_strokes=sum(row['predicted_strokes'] for row in rows),
            inference_condition='image only; predicted masks, starts, tokens and image features; no GT matching',
            test_used=False, bridge=config['bridge'], seconds=time.monotonic() - began)
        write_json(output / 'summary.json', summary)
        return summary
    finally:
        point.train(previous)


def train(config, device, resume=None):
    output = local_path(config['output_dir'])
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError('new bridge run requires an empty output directory')
    if resume and (local_path(resume).resolve().parent != output.resolve()
                   or local_path(resume).name != 'last.pt'):
        raise ValueError('resume only from the committed last.pt in this run directory')
    catalog = make_catalog(config)
    try:
        ids = selected_ids(config, catalog)
        stroke, point, architecture = initialize(config, device)
        datasets = {name: OrderedStrokeDataset(catalog, name, stroke.max_strokes) for name in ('train', 'val')}
        for name in datasets:
            datasets[name].ids = list(ids[name])
        groups = [dict(params=[p for name, p in point.named_parameters() if not name.startswith('bridge_')],
                       lr=config['base_learning_rate'])]
        added = [p for name, p in point.named_parameters() if name.startswith('bridge_')]
        if added:
            groups.append(dict(params=added, lr=config['bridge_learning_rate']))
        optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
        updates_per_epoch = math.ceil(len(ids['train']) / config['effective_char_batch'])
        total = updates_per_epoch * config['epochs']
        final = config['cosine_final_factor']
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step: final + (1 - final) * (1 + math.cos(math.pi * min(step, total) / total)) / 2)
        sources = runtime_sources()
        stopper = EarlyStopping(config.get('early_stopping'))
        start_epoch = step = 0
        best = None
        if resume:
            ck = torch.load(local_path(resume), map_location='cpu', weights_only=False)
            if (ck.get('training_mode') != MODE or ck['config'] != config or ck['runtime_sources'] != sources
                    or ck['screening_manifest_sha256'] != config['screening_manifest_sha256']):
                raise ValueError('resume mode/config/sources/IDs differ')
            point.load_state_dict(ck['model'], strict=True)
            optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler'])
            start_epoch, step, best = ck['epoch'], ck['step'], ck['best_selection_score']
            stopper.load_state_dict(ck['early_stopping'])
            torch.set_rng_state(ck['torch_rng'].cpu())
            if device.type == 'cuda':
                torch.cuda.set_rng_state_all([state.cpu() for state in ck['cuda_rng']])
        else:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / 'config.json', config)
            write_json(output / 'runtime_sources.json', sources)
            for name in sources:
                destination = output / 'source_snapshot' / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            shutil.copyfile(local_path(config['screening_manifest']), output / 'screening_manifest.json')
        began = time.monotonic()
        for epoch in range(start_epoch, config['epochs']):
            if stopper.should_stop:
                break
            validation_output = output / f'val_epoch_{epoch + 1:03d}'
            if validation_output.exists():
                if not resume:
                    raise ValueError('validation output already exists')
                # A killed job can leave an uncommitted validation folder. Keep
                # it for inspection, then replay from the last committed epoch.
                validation_output.rename(output / f'interrupted_val_epoch_{epoch + 1:03d}_{time.time_ns()}')
            point.train()
            order = list(range(len(datasets['train'])))
            random.Random(config['seed'] + epoch).shuffle(order)
            epoch_loss = count = 0
            for begin in range(0, len(order), config['effective_char_batch']):
                group = order[begin:begin + config['effective_char_batch']]
                # Normalize by actual strokes over the ENTIRE accumulation group.
                strokes = sum(catalog.rows[datasets['train'].ids[index]]['stroke_count'] for index in group)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(group), config['char_microbatch']):
                    samples = [datasets['train'][index] for index in group[offset:offset + config['char_microbatch']]]
                    batch, context = prepare_teacher_forced_batch(stroke, samples, device,
                        point.bridge_variant, point.max_points)
                    for first in range(0, len(batch['images']), config['point_microbatch']):
                        part, condition = slice_point_batch(batch, context, first, first + config['point_microbatch'])
                        prediction = point(part['images'], part['history'], part['active'], condition)
                        loss, _ = single_stroke_loss(prediction, part, config['width_weight'], config['valid_weight'])
                        if not torch.isfinite(loss):
                            raise FloatingPointError('nonfinite loss')
                        n = len(part['images'])
                        (loss * n / strokes).backward()
                        epoch_loss += float(loss.detach()) * n
                        count += n
                norm = torch.nn.utils.clip_grad_norm_(point.parameters(), config['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                step += 1
                if step % 20 == 0:
                    print(f'[bridge-train] epoch={epoch + 1} step={step}/{total} loss={epoch_loss/count:.6f} grad={float(norm):.4f}', flush=True)
            score = evaluate(stroke, point, datasets['val'], config, device, validation_output)
            value = score['image_char_iou']
            stopper.add(1. - value, 1)
            stopper.finish_epoch(epoch + 1)
            improved = best is None or value > best
            if improved:
                best = value
            checkpoint = dict(training_mode=MODE, config=config, architecture=architecture, model=point.state_dict(),
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), early_stopping=stopper.state_dict(), epoch=epoch + 1, step=step,
                best_selection_score=best, selection_metric='val.image_char_iou', validation=score,
                runtime_sources=sources, screening_manifest_sha256=config['screening_manifest_sha256'],
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                conditioning_source=config['conditioning_source'], test_used_for_model_selection=False)
            atomic_checkpoint(output / 'last.pt', checkpoint)
            if improved:
                atomic_checkpoint(output / 'best.pt', checkpoint)
            row = dict(epoch=epoch + 1, step=step, train_loss=epoch_loss/count, validation=score, best=best)
            with (output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            write_json(output / 'training_status.json', dict(state='complete' if stopper.should_stop or epoch + 1 == config['epochs'] else 'running',
                epoch=epoch + 1, step=step, best_selection_score=best, seconds=time.monotonic() - began,
                resume_policy='committed epoch boundaries only', test_executed=False,
                reason='early_stopping' if stopper.should_stop else 'epochs' if epoch + 1 == config['epochs'] else 'running'))
            if stopper.should_stop:
                break
    finally:
        catalog.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=('audit', 'train', 'evaluate'), required=True)
    parser.add_argument('--device')
    parser.add_argument('--output')
    parser.add_argument('--checkpoint')
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = json.loads(local_path(args.config).read_text())
    if args.device:
        config['device'] = args.device
    validate(config)
    device = torch.device(config['device'])
    if device.type == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU work must be submitted through Slurm')
    torch.set_num_threads(config['threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(config['seed'])
    if args.mode == 'audit':
        if not args.output:
            parser.error('audit requires --output')
        if local_path(args.output).exists():
            parser.error('audit output already exists')
        audit(config, device, local_path(args.output))
    elif args.mode == 'train':
        train(config, device, args.resume)
    else:
        if not args.checkpoint or not args.output:
            parser.error('evaluate requires --checkpoint and --output')
        stroke, _, _ = initialize(config, device)
        point, checkpoint = load_point_checkpoint(args.checkpoint, device, config['stroke_checkpoint_sha256'])
        if ({k: v for k, v in checkpoint['config'].items() if k not in ('device', 'threads')}
                != {k: v for k, v in config.items() if k not in ('device', 'threads')}):
            raise ValueError('evaluation config differs from trained checkpoint')
        catalog = make_catalog(config)
        try:
            ids = selected_ids(config, catalog)
            dataset = OrderedStrokeDataset(catalog, 'val', stroke.max_strokes)
            dataset.ids = list(ids['val'])
            evaluate(stroke, point, dataset, config, device, local_path(args.output))
        finally:
            catalog.close()


if __name__ == '__main__':
    main()
