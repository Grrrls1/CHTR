"""Measure candidate batches on the allocated training GPU; discard all updates."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUN = ROOT / 'models/runs/transfer256/run_20261204_main_v1'
OUT = RUN / 'repairs/20261206_throughput/profile'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def prepare():
    import torch
    from models.training.single_stroke import make_catalog
    from models.datasets.single_stroke import SingleStrokeDataset
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((RUN / 'configs/casia_point.json').read_text())
    catalog = make_catalog(config)
    try:
        dataset = SingleStrokeDataset(catalog, 'train', max_points=400)
        dataset.render_epoch = 0
        ids = random.Random(42).sample(range(len(dataset)), 256)
        began = time.monotonic()
        samples = [dataset[index] for index in ids]
        torch.save(samples, OUT / 'real_train_pool.pt')
        write(OUT / 'pool.json', dict(split='train', samples=256,
                                     seconds=time.monotonic()-began,
                                     indices=ids, schema='real-casia-training-samples-v1'))
    finally:
        catalog.close()


def candidate(kind, batch_size, length):
    import torch
    from models.datasets.single_stroke import collate_single_strokes
    from models.networks.single_stroke import SingleStrokeModel
    from models.networks.stroke_bridge import BridgePointModel, BridgeStrokeModel, StrokeCondition
    from models.losses.single_stroke import single_stroke_loss
    from models.losses.ordered_stroke import ordered_stroke_loss
    from models.training.single_stroke import initialize_finetuning
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU profiling requires Slurm')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    name = f'{kind}_b{batch_size}_l{length}'
    result = dict(kind=kind, batch=batch_size, length=length,
                  job_id=os.environ['SLURM_JOB_ID'], device=torch.cuda.get_device_name(0),
                  total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                  scope='compute-only batch timings on a shared GPU; real CASIA images, synthetic stress lengths when specified')
    try:
        if kind == 'stroke':
            model = BridgeStrokeModel(dim=256, heads=4, encoder_layers=2, decoder_layers=9,
                                      max_strokes=64, dropout=0., character_backbone='swin_t').cuda()
            images = torch.rand(batch_size, 1, 256, 256, device='cuda')
            masks = (torch.rand(batch_size, 64, 256, 256, device='cuda') > .8).float()
            active = torch.ones(batch_size, 64, dtype=torch.bool, device='cuda')
            valid = torch.ones(batch_size, 65, dtype=torch.bool, device='cuda'); valid[:, -1] = False
            targets = dict(valid=valid, active=torch.ones_like(valid), masks=torch.cat([masks, masks[:, :1]], 1),
                           boxes=images.new_tensor([.1, .1, .9, .9]).expand(batch_size, 65, 4),
                           starts=images.new_full((batch_size, 65, 3), .1))
            def loss_function():
                return ordered_stroke_loss(model(images, masks, active), targets)[0]
        else:
            settings = dict(dim=256, heads=4, encoder_layers=2, decoder_layers=4, max_points=400, dropout=0.)
            base = SingleStrokeModel(**settings)
            initialize_finetuning(base, dict(model=settings,
                init_checkpoint=str(OUT.parent / 'casia_point_parent_last.pt'), init_position_resize='copy_prefix'))
            model = base
            if kind == 'bridge':
                model = BridgePointModel(**settings, source_dim=256, bridge_variant='token_spatial')
                model.initialize_base(base.state_dict())
                del base
            model = model.cuda()
            pool = torch.load(OUT / 'real_train_pool.pt', map_location='cpu', weights_only=False)
            samples = [dict(pool[i % len(pool)]) for i in range(batch_size)]
            if length:
                for sample in samples:
                    sample['points'] = torch.nn.functional.interpolate(
                        sample['points'].T[None], size=length, mode='linear', align_corners=True)[0].T
            data = collate_single_strokes(samples)
            data = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}
            condition = None
            if kind == 'bridge':
                condition = StrokeCondition(torch.randn(batch_size, 256, device='cuda'),
                    torch.randn(batch_size, 256, 64, 64, device='cuda'),
                    torch.rand(batch_size, 256, 256, device='cuda'))
            def loss_function():
                prediction = (model(data['images'], data['history'], data['active'], condition)
                              if condition is not None else model(data['images'], data['history'], data['active']))
                return single_stroke_loss(prediction, data)[0]
        times = []
        generated_points = None
        if kind == 'eval':
            model.eval()
            with torch.no_grad():
                for index in range(4):
                    torch.cuda.synchronize(); began = time.monotonic()
                    paths = model.generate(data['images'], data['history'][:, 0], max_points=256, threshold=.5)
                    torch.cuda.synchronize()
                    if index:
                        times.append(time.monotonic()-began)
                    else:
                        torch.cuda.reset_peak_memory_stats()
                generated_points = sum(len(path['points']) for path in paths)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            model.train()
            for index in range(4):
                torch.cuda.synchronize(); began = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function()
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite profile loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                if index:
                    times.append(time.monotonic()-began)
                else:
                    torch.cuda.reset_peak_memory_stats()
        median = statistics.median(times)
        result.update(status='passed', measured_steps=3, seconds=times,
                      median_seconds=median, samples_per_second=batch_size/median,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), generated_points=generated_points)
    except torch.OutOfMemoryError as error:
        result.update(status='oom', error=str(error)[:500])
    write(OUT / (name + '.json'), result)
    print(json.dumps(result), flush=True)


def profile():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU profiling requires Slurm')
    cases = [('point', b, 0) for b in (4, 32, 64, 128)]
    cases += [('point', b, length) for length in (256, 400) for b in (64, 128)]
    cases += [('eval', b, 0) for b in (4, 32, 64, 128)]
    cases += [('stroke', b, 64) for b in (1, 2, 4)]
    cases += [('bridge', b, 400) for b in (64, 128)]
    results = []
    for kind, batch, length in cases:
        subprocess.run([sys.executable, '-u', __file__, '--mode', 'candidate', '--kind', kind,
                        '--batch', str(batch), '--length', str(length)], check=True, cwd=ROOT)
        results.append(json.loads((OUT / f'{kind}_b{batch}_l{length}.json').read_text()))
    write(OUT / 'results.json', dict(cases=results, parent_training_updates_discarded=False,
                                    benchmark_updates_discarded=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['prepare', 'profile', 'candidate'])
    parser.add_argument('--kind', choices=['point', 'stroke', 'bridge', 'eval'])
    parser.add_argument('--batch', type=int)
    parser.add_argument('--length', type=int, default=0)
    args = parser.parse_args()
    {'prepare': prepare, 'profile': profile, 'candidate': lambda: candidate(args.kind, args.batch, args.length)}[args.mode]()
