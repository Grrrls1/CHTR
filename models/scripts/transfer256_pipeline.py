"""Isolated CASIA256 -> BOOK256 -> spatial-bridge workflow, with restartable stages."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_RUN = 'models/runs/transfer256/run_20261204_main_v1'
STAGES = ['casia_point', 'casia_stroke', 'book_point', 'book_stroke', 'book_bridge']
TRAINERS = dict(point='train_transfer256_point.py', stroke='train_transfer256_stroke.py',
                bridge='train_transfer256_bridge.py')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(run):
    if run.exists():
        raise ValueError('workflow already exists; refuse to overwrite')
    run.mkdir(parents=True)
    (run / 'configs').mkdir()
    split_path = ROOT / 'models/data_splits/full_character_v1.json'
    split = read(split_path)
    train, val, test = [set(split[k + '_ids']) for k in ('train', 'val', 'test')]
    if train & val or train & test or val & test:
        raise ValueError('overlapping original splits')
    manifest = dict(schema='transfer256-full-book-v1', seed=42,
                    parent_split_sha256=sha(split_path), train_ids=split['train_ids'],
                    val_ids=split['val_ids'], test_ids_included=False,
                    selection='all original train and val; no screening subset',
                    provenance='unchanged original full_character_v1 split')
    write(run / 'book_manifest.json', manifest)
    for stage in STAGES:
        kind = stage.split('_')[1]
        if kind == 'bridge':
            config = read(ROOT / 'models/configs/stroke_bridge_token_spatial.json')
            for key in ('stroke_checkpoint_sha256', 'point_checkpoint_sha256'):
                config.pop(key)
            config.update(epochs=20, char_microbatch=2, point_microbatch=64, point_eval_batch=128,
                          screening_manifest=str(run / 'book_manifest.json'),
                          screening_manifest_sha256=sha(run / 'book_manifest.json'),
                          early_stopping=dict(patience=10, min_epochs=10, min_delta=.0001))
            config['bridge']['source_dim'] = 256
        else:
            suffix = 'single_stroke' if kind == 'point' else 'ordered_stroke'
            template = (f'casia_{suffix}.json' if stage.startswith('casia')
                        else f'calligraphy_{suffix}_finetune.json')
            config = read(ROOT / 'models/configs' / template)
            for key in ('init_checkpoint', 'init_checkpoint_sha256', 'point_checkpoint_sha256'):
                config.pop(key, None)
            config['model']['dim'] = 256
            config.update(epochs=20, threads=1, microbatch_size=64 if kind == 'point' else 4,
                          eval_batch_size=128 if kind == 'point' else 4,
                          cosine_over_training=True, cosine_final_factor=.1,
                          early_stopping=dict(patience=10, min_epochs=10, min_delta=.0001),
                          visualize_characters=10, final_test=False)
            if kind == 'stroke':
                config['point_batch_size'] = 128
            if kind == 'point':
                config.update(num_workers=3, eval_num_workers=3, prefetch_factor=2, pin_memory=True)
            if stage == 'book_point':
                config['learning_rate'] = .0001
            if stage == 'book_stroke':
                config['learning_rate'] = .00003
        config['output_dir'] = str(run / stage)
        write(run / 'configs' / (stage + '.template.json'), config)
    sources = {}
    paths = [ROOT / 'models/scripts' / name for name in TRAINERS.values()]
    paths += [Path(__file__), ROOT / 'models/scripts/transfer256_pipeline.slurm']
    for folder in ('networks', 'training', 'datasets', 'losses', 'visualization'):
        paths += sorted((ROOT / 'models' / folder).rglob('*.py'))
    for path in paths:
        name = str(path.relative_to(ROOT))
        sources[name] = sha(path)
        destination = run / 'source_snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    plan = dict(schema='hiwtr-transfer256-main-v1', date='2026-12-04', stages=STAGES,
                dim=256, source_dim=256, heads=4, spatial_grid=4, condition_tokens=17,
                source_initialization='CASIA P/S trained at native 256 dimensions; no 64-d checkpoint import',
                book_initialization='same-stage CASIA256 best weights only; explicit position prefix expansion',
                bridge_initialization='BOOK256 best S/P; freeze S, update P plus new spatial bridge',
                early_stopping='val selection score; min 10 epochs, patience 10, min_delta .0001',
                limits=dict(pretrain_and_transfer_max_epochs=20, bridge_max_epochs=20),
                train_characters=len(train), val_characters=len(val), test_for_selection=False,
                precision='FP32; TF32 disabled', historical_files_modified=False,
                ablations='deferred; later baselines must match data, initialization and optimization budget',
                sources=sources,
                inputs={str(p.relative_to(run)): sha(p)
                        for p in [run / 'book_manifest.json', *sorted((run / 'configs').glob('*.template.json'))]})
    write(run / 'plan.json', plan)
    write(run / 'status.json', dict(state='prepared', stages=STAGES))
    print(json.dumps(plan, ensure_ascii=False, indent=2))


def verify(run):
    plan = read(run / 'plan.json')
    for name, expected in plan['sources'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('workflow source changed: ' + name)
    for name, expected in plan['inputs'].items():
        if sha(run / name) != expected:
            raise ValueError('workflow input changed: ' + name)
    return plan


def check_zero_bridge_equivalence(point, bridge, images, history, active, condition):
    """Exact copied state/zero residuals; FP32-close outputs and matching stops."""
    import torch
    point.eval()
    bridge.eval()
    baseline_state = point.state_dict()
    bridge_state = {key: value for key, value in bridge.state_dict().items()
                    if not key.startswith('bridge_')}
    if baseline_state.keys() != bridge_state.keys():
        raise AssertionError('bridge base parameter keys differ')
    for key, value in baseline_state.items():
        torch.testing.assert_close(value, bridge_state[key], rtol=0, atol=0,
                                   msg='copied base state differs: ' + key)
    for layer in bridge.bridge_layers:
        if bool(torch.count_nonzero(layer.output.weight)) or bool(torch.count_nonzero(layer.output.bias)):
            raise AssertionError('initial bridge output projection must be exactly zero')
    tolerance = dict(rtol=1e-5, atol=1e-6)
    report = dict(base_state_exact=True, residual_projection_exactly_zero=True,
                  output_tolerance=tolerance, max_absolute_difference={})
    with torch.no_grad():
        before = point(images, history, active)
        after = bridge(images, history, active, condition)
        if before.keys() != after.keys():
            raise AssertionError('point output keys differ')
        for key in before:
            if not bool(torch.isfinite(before[key]).all()) or not bool(torch.isfinite(after[key]).all()):
                raise AssertionError('nonfinite initial point outputs')
            torch.testing.assert_close(before[key], after[key], **tolerance)
            report['max_absolute_difference'][key] = float((before[key] - after[key]).abs().max())
        cap = min(8, point.max_points)
        reference = point.generate(images, history[:, 0], max_points=cap, threshold=.5)
        conditioned = bridge.generate(images, history[:, 0], max_points=cap, threshold=.5, condition=condition)
        for old, new in zip(reference, conditioned):
            if old['stop_reason'] != new['stop_reason'] or old['points'].shape != new['points'].shape:
                raise AssertionError('initial bridge changes point stopping decisions')
            torch.testing.assert_close(old['points'], new['points'], **tolerance)
        report['short_generation_stops_match'] = True
    return report


def audit(run):
    import torch
    from models.networks.single_stroke import SingleStrokeModel
    from models.networks.stroke_bridge import BridgePointModel, BridgeStrokeModel, StrokeCondition
    from models.losses.single_stroke import single_stroke_loss
    from models.losses.ordered_stroke import ordered_stroke_loss
    verify(run)
    if (run / 'audit.json').exists():
        raise ValueError('audit exists; preserve previous artifacts')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    report = dict(device=torch.cuda.get_device_name(0),
                  total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                  precision='FP32', checks=[])

    def measure(name, model, update):
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        began = time.monotonic()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = update()
            if not torch.isfinite(loss):
                raise ValueError('nonfinite ' + name + ' loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        row = dict(name=name, steps=2, loss=float(loss.detach()), gradient_norm=float(norm),
                   seconds=time.monotonic() - began,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   parameters=sum(p.numel() for p in model.parameters()))
        report['checks'].append(row)
        print('[transfer256-audit]', json.dumps(row), flush=True)
        del optimizer

    point = SingleStrokeModel(dim=256, heads=4, encoder_layers=2, decoder_layers=4,
                              max_points=400, dropout=0.).to(device)
    images = torch.rand(4, 1, 256, 256, device=device)
    history = torch.rand(4, 400, 3, device=device)
    active = torch.ones(4, 400, dtype=torch.bool, device=device)
    valid = active.clone(); valid[:, -1] = False
    targets = dict(targets=history.roll(-1, 1), valid=valid, active=active)
    measure('point256_microbatch4_points400', point,
            lambda: single_stroke_loss(point(images, history, active), targets)[0])
    point.eval().requires_grad_(False)
    stroke = BridgeStrokeModel(dim=256, heads=4, encoder_layers=2, decoder_layers=9,
                              max_strokes=64, dropout=0., character_backbone='swin_t',
                              history_chunk_size=16).to(device)
    masks = torch.rand(1, 64, 256, 256, device=device) > .8
    history_masks = masks.float()
    stroke_active = torch.ones(1, 64, dtype=torch.bool, device=device)
    slot_valid = torch.ones(1, 65, dtype=torch.bool, device=device); slot_valid[:, -1] = False
    stroke_batch = dict(valid=slot_valid, active=torch.ones_like(slot_valid),
                        masks=torch.cat([masks.float(), masks[:, :1].float()], 1),
                        boxes=torch.tensor([.1, .1, .9, .9], device=device).expand(1, 65, 4),
                        starts=torch.full((1, 65, 3), .1, device=device))
    measure('stroke256_microbatch1_strokes64', stroke,
            lambda: ordered_stroke_loss(stroke(images[:1], history_masks, stroke_active), stroke_batch)[0])
    stroke.zero_grad(set_to_none=True)
    stroke.eval().requires_grad_(False)
    with torch.no_grad():
        output = stroke(images[:1], history_masks[:, :0], stroke_active[:, :0])
        condition = StrokeCondition(output['stroke_tokens'][:, 0].expand(4, -1),
                                    output['pixel_features'].expand(4, -1, -1, -1),
                                    output['mask_logits'][:, 0].sigmoid().expand(4, -1, -1))
    bridge = BridgePointModel(dim=256, heads=4, encoder_layers=2, decoder_layers=4,
                             max_points=400, dropout=0., source_dim=256,
                             bridge_variant='token_spatial', spatial_grid=4).to(device)
    bridge.initialize_base(point.state_dict())
    bridge.eval()
    with torch.no_grad():
        assert bridge.bridge_encoder(condition).shape == (4, 17, 256)
    report['initial_equivalence'] = check_zero_bridge_equivalence(
        point, bridge, images, history[:, :4], active[:, :4], condition)
    print('[transfer256-initial-equivalence]', json.dumps(report['initial_equivalence']), flush=True)
    del point
    bridge.train()
    measure('bridge256_microbatch4_points400', bridge,
            lambda: single_stroke_loss(bridge(images, history, active, condition), targets)[0])
    gradient = bridge.bridge_encoder.token[1].weight.grad
    if gradient is None or not bool(torch.isfinite(gradient).all()) or not bool(gradient.abs().sum() > 0):
        raise ValueError('bridge condition has no finite nonzero gradient after two updates')
    if any(p.grad is not None for p in stroke.parameters()):
        # Clear only the audit's earlier S-training gradients before checking frozen use.
        raise ValueError('frozen source has retained gradients')
    report.update(passed=True, slurm_job_id=os.environ['SLURM_JOB_ID'],
                  scope='synthetic longest-capacity backward checks; not a quality result or full-run time forecast')
    write(run / 'audit.json', report)


def evaluate_val1000(run, config, output, checkpoint=None):
    import torch
    from models.datasets.ordered_stroke import OrderedStrokeDataset
    from models.training.single_stroke import make_catalog
    from models.training.stroke_bridge import initialize, load_point_checkpoint
    from models.scripts.stroke_bridge_experiment import evaluate
    if (output / 'summary.json').exists():
        return read(output / 'summary.json')
    if output.exists():
        output.rename(output.with_name(output.name + '_interrupted_' + str(time.time_ns())))
    config = json.loads(json.dumps(config))
    if checkpoint is None:
        config['bridge']['bridge_variant'] = 'none'
    stroke, point, _ = initialize(config, 'cuda:0')
    if checkpoint is not None:
        point, _ = load_point_checkpoint(checkpoint, 'cuda:0', config['stroke_checkpoint_sha256'])
    point.eval().requires_grad_(False)
    catalog = make_catalog(config)
    try:
        dataset = OrderedStrokeDataset(catalog, 'val', stroke.max_strokes)
        manifest = read(ROOT / 'models/data_splits/stroke_bridge_screening_20261201.json')
        if len(manifest['val_ids']) != 1000 or not set(manifest['val_ids']) <= set(dataset.ids):
            raise ValueError('invalid shared val1000 manifest')
        dataset.ids = list(manifest['val_ids'])
        return evaluate(stroke, point, dataset, config, torch.device('cuda:0'), output)
    finally:
        catalog.close()


def train(run):
    verify(run)
    if not read(run / 'audit.json')['passed']:
        raise ValueError('GPU audit must pass first')
    for stage in STAGES:
        destination = run / stage
        status_path = destination / 'training_status.json'
        if status_path.exists():
            status = read(status_path)
            if status.get('reason') in ('epochs', 'early_stopping') or status.get('state') == 'complete':
                if not (destination / 'best.pt').is_file():
                    raise ValueError(stage + ' completed without validated best weights')
                continue
        kind = stage.split('_')[1]
        config_path = run / 'configs' / (stage + '.json')
        if not config_path.exists():
            config = read(run / 'configs' / (stage + '.template.json'))
            parents = {}
            if stage == 'casia_stroke':
                parents['point_checkpoint'] = 'casia_point'
            elif stage == 'book_point':
                parents['init_checkpoint'] = 'casia_point'
            elif stage == 'book_stroke':
                parents.update(init_checkpoint='casia_stroke', point_checkpoint='book_point')
            elif stage == 'book_bridge':
                parents.update(stroke_checkpoint='book_stroke', point_checkpoint='book_point')
            for key, parent in parents.items():
                path = run / parent / 'best.pt'
                if not path.is_file():
                    raise ValueError('missing validated parent ' + parent)
                config[key], config[key + '_sha256'] = str(path), sha(path)
            write(config_path, config)
        if stage == 'book_bridge':
            evaluate_val1000(run, read(config_path), run / 'book_transfer_val1000')
        command = [sys.executable, '-u', str(ROOT / 'models/scripts' / TRAINERS[kind]),
                   '--config', str(config_path), '--device', 'cuda:0']
        if kind == 'bridge':
            command += ['--mode', 'train']
        if (destination / 'last.pt').exists():
            command += ['--resume', str(destination / 'last.pt')]
            if kind == 'point' and (run / 'runtime_tuning.json').exists():
                command += ['--allow-runtime-change']
        write(run / 'status.json', dict(state='running', stage=stage,
                                       slurm_job_id=os.environ['SLURM_JOB_ID']))
        subprocess.run(command, cwd=ROOT, check=True)
    final = evaluate_val1000(run, read(run / 'configs/book_bridge.json'),
                             run / 'book_bridge_val1000', run / 'book_bridge/best.pt')
    comparison = dict(
        split='same original val1000; all image-only cascade; no test',
        transfer256=read(run / 'book_transfer_val1000/summary.json'),
        transfer256_spatial_bridge=final,
        full_val256_selected_checkpoint='book_bridge/best.pt',
        ablation_status='future; descriptive comparisons include differing training histories')
    references = dict(
        transfer64=ROOT / 'models/runs/stroke_bridge/eval_20261204_original_transfer_val1000_v1/val1000/summary.json',
        transfer64_continued=ROOT / 'models/runs/stroke_bridge/run_20261201_none_v1/val_epoch_004/summary.json',
        transfer64_spatial_bridge=ROOT / 'models/runs/stroke_bridge/run_20261201_token_spatial_v1/val_epoch_004/summary.json')
    for name, path in references.items():
        if path.exists():
            comparison[name] = read(path)
    write(run / 'final_comparison.json', comparison)
    write(run / 'status.json', dict(state='complete', stages=STAGES, test_executed=False,
                                   final_checkpoint=str(run / 'book_bridge/best.pt')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['prepare', 'audit', 'train'])
    parser.add_argument('--run', default=DEFAULT_RUN)
    args = parser.parse_args()
    run = Path(args.run)
    run = run if run.is_absolute() else ROOT / run
    if args.mode != 'prepare' and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU work must run through Slurm')
    if args.mode == 'prepare':
        prepare(run)
        return
    try:
        if args.mode == 'audit':
            write(run / 'status.json', dict(state='auditing', slurm_job_id=os.environ['SLURM_JOB_ID']))
            audit(run)
            write(run / 'status.json', dict(state='audit_passed', slurm_job_id=os.environ['SLURM_JOB_ID']))
        else:
            train(run)
    except Exception as error:
        state = read(run / 'status.json')
        state.update(state='audit_failed' if args.mode == 'audit' else 'training_failed',
                     slurm_job_id=os.environ['SLURM_JOB_ID'], error_type=type(error).__name__, error=str(error)[:2000])
        write(run / 'status.json', state)
        raise


if __name__ == '__main__':
    main()
