"""Dedicated fixed-subset adapter; reuse the original point trainer unchanged."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tempfile

import lmdb
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.datasets.dataset_split import fingerprint
from models.datasets.single_stroke import StrokeCatalog, SingleStrokeDataset, collate_single_strokes
from models.losses.single_stroke import single_stroke_loss
from models.networks.single_stroke import SingleStrokeModel
from models.training import single_stroke as shared
from models.training import single_stroke_evaluation as evaluation


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class FixedCatalog(StrokeCatalog):
    """A new diagnostic subset split validated against the immutable parent split."""
    def __init__(self, config):
        self.path = str(shared.local_path(config['dataset']))
        self.split_file = str(shared.local_path(config['split_file']))
        assert sha(self.split_file) == config['subset_manifest_sha256']
        self.split = manifest = read(self.split_file)
        assert manifest['schema'] == 'hiwtr-strict1915-parent-subset-v1'
        assert sha(manifest['parent_split']) == manifest['parent_split_sha256']
        assert sha(manifest['strict_source_manifest']) == manifest['strict_source_manifest_sha256']
        parent = read(manifest['parent_split'])
        assert parent['dataset_fingerprint'] == manifest['parent_dataset_fingerprint']
        seen, membership = set(), {}
        for name in ('train', 'val', 'test'):
            ids = manifest[name + '_ids']
            assert ids and len(ids) == len(set(ids)) and not seen.intersection(ids)
            assert set(ids) <= set(parent[name + '_ids']), ('parent split violation', name)
            seen.update(ids)
            membership.update({sid: name for sid in ids})
        assert len(seen) == 1915
        flat = [sid for group in manifest['groups'] for sid in group]
        assert len(flat) == len(set(flat)) and set(flat) == seen
        assert all(len({membership[s] for s in group}) == 1 for group in manifest['groups'])
        self.env = self.env_pid = self.cached_id = self.cached_assets = None
        with self._env().begin() as txn:
            assert set(json.loads(txn.get(b'__ids_ready__'))) == seen
            self.rows = {sid: json.loads(txn.get(sid.encode())) for sid in sorted(seen)}
        self.fingerprint = fingerprint(list(self.rows.values()))
        assert self.fingerprint == manifest['dataset_fingerprint']
        assert all(r['build_status'] == 'trajectory_ready' for r in self.rows.values())


def scoped_evaluate(model, dataset, device, config, output, fixed_ids=None, indices=None, capture=False):
    """Keep original scoring, add explicit subset scope and optional complete XYW cache."""
    output = Path(output)
    positions = list(range(len(dataset)) if indices is None else indices)
    keys = [dataset.key(i) for i in positions]
    original = model.generate
    cursor = 0
    predictions = []

    def generate(images, first_points, max_points=None, threshold=.5):
        nonlocal cursor
        results = original(images, first_points, max_points, threshold)
        folder = output / 'predictions'
        folder.mkdir(exist_ok=True)
        for result in results:
            sid, stroke = keys[cursor]
            token = hashlib.sha256(f'{sid}:{stroke}'.encode()).hexdigest()
            path = folder / (token + '.npz')
            points = result['points'].detach().cpu().numpy() * np.array([255, 255, 256], np.float32)
            np.savez_compressed(path, points_xyw_px=points, sample_id=sid, stroke_index=stroke,
                                stop_reason=result['stop_reason'], image_size=256)
            predictions.append(dict(sample_id=sid, stroke_index=stroke, path=str(path.relative_to(output)), sha256=sha(path)))
            cursor += 1
        return results

    if capture:
        model.generate = generate
    try:
        report = evaluation.evaluate_split(model, dataset, device, config, output, fixed_ids, positions)
    finally:
        model.generate = original
    report.update(full_subset_split=report['full_split'], full_split=False, parent_full_split=False,
        evaluation_scope='strict1915_original_' + dataset.split + '_intersection',
        characters=len({sid for sid, _ in keys}), subset_manifest_sha256=config['subset_manifest_sha256'],
        test_used_for_model_selection=False, diagnostic_gt_conditions=True)
    if capture:
        assert cursor == len(keys)
        write(output / 'prediction_index.json', predictions)
        report['saved_predictions'] = cursor
    write(output / 'summary.json', report)
    return report


def initialized(config, device):
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    model = SingleStrokeModel(**config['model']).to(device)
    lineage = shared.initialize_finetuning(model, config)
    return model, lineage


def audit(config, device, output):
    catalog = FixedCatalog(config)
    try:
        datasets = {name: SingleStrokeDataset(catalog, name, max_points=400) for name in ('train', 'val', 'test')}
        counts = {name: dict(characters=len(ds.ids), strokes=len(ds)) for name, ds in datasets.items()}
        assert counts == dict(train=dict(characters=1522, strokes=7160), val=dict(characters=195, strokes=877), test=dict(characters=198, strokes=953))
        model, lineage = initialized(config, device)
        sample = datasets['train'][0]
        batch = shared.to_device(collate_single_strokes([sample]), device)
        model.train()
        result = model(batch['images'], batch['history'], batch['active'])
        loss, terms = single_stroke_loss(result, batch, config['width_weight'], config['valid_weight'])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert result['points'].shape == batch['targets'].shape
        # A subset must never move an original test item into training.
        with tempfile.TemporaryDirectory(prefix='hiwtr-subset-check-') as temporary:
            changed = read(config['split_file'])
            changed['train_ids'][0] = changed['test_ids'][0]
            path = Path(temporary) / 'bad_split.json'
            write(path, changed)
            bad = dict(config, split_file=str(path), subset_manifest_sha256=sha(path))
            try:
                FixedCatalog(bad)
            except AssertionError:
                pass
            else:
                raise AssertionError('original-test to train leakage was accepted')
            model.eval()
            smoke_output = Path(temporary) / 'one_validation_stroke'
            smoke = scoped_evaluate(model, datasets['val'], device,
                dict(config, decode_max_points=4, eval_batch_size=1, visualize_characters=0),
                smoke_output, fixed_ids=[], indices=[0], capture=True)
            assert smoke['saved_predictions'] == 1 and smoke['full_split'] is False
            index = read(smoke_output / 'prediction_index.json')[0]
            assert (index['sample_id'], index['stroke_index']) == datasets['val'].key(0)
            with np.load(smoke_output / index['path'], allow_pickle=False) as saved:
                assert saved['points_xyw_px'].shape[1] == 3
        write(output, dict(passed=True, device=str(device), counts=counts, finite_loss=float(loss.detach()),
            finite_gradients=True, parent_membership_and_groups='passed', catalog_fingerprint=catalog.fingerprint,
            forbidden_test_to_train_move='rejected', validation_prediction_export_smoke='passed; cap4 diagnostic only',
            initialization=lineage, test_metrics_computed=False))
        print('AUDIT PASS', counts, flush=True)
    finally:
        catalog.close()


def train(config_path, config, resume):
    from models.scripts import train_single_stroke as trainer
    # Runtime-only adapter; original trainer/network/loss/evaluator files stay unchanged.
    shared.make_catalog = FixedCatalog
    trainer.evaluate_split = scoped_evaluate
    sys.argv = ['train_single_stroke.py', '--config', str(config_path)] + (['--resume', resume] if resume else [])
    trainer.main()


def final_evaluation(config, device, run):
    protocol = read(run / 'protocol.json')
    best_path = run / 'train/best.pt'
    assert read(run / 'train/training_status.json')['reason'] in ('epochs', 'early_stopping')
    catalog = FixedCatalog(config)
    try:
        dataset = SingleStrokeDataset(catalog, 'test', max_points=400)
        fixed = evaluation.visualization_ids(dataset, 12)
        rows = []
        for comparator in protocol['final_comparators']:
            name = comparator['id']
            output = run / 'test' / name
            if output.exists():
                output.rename(output.with_name(name + '_previous_' + str(time.time_ns())))
            if name == 'casia_init_400':
                model, lineage = initialized(config, device)
                reference = dict(checkpoint=config['init_checkpoint'], checkpoint_sha256=config['init_checkpoint_sha256'], initialization=lineage)
            else:
                source = best_path if name == 'strict1915_best' else Path(comparator['path'])
                if name != 'strict1915_best':
                    assert sha(source) == comparator['sha256']
                model, ck = shared.load_model(source, device)
                if name == 'strict1915_best':
                    assert ck['signature'] == shared.signature(config, catalog)
                assert model.max_points == 400
                reference = dict(checkpoint=str(source), checkpoint_sha256=sha(source), epoch=ck['epoch'], step=ck['step'])
            model.eval()
            report = scoped_evaluate(model, dataset, device, config, output, fixed, capture=True)
            # Whole-character reconstruction still uses GT stroke masks/first points.
            prediction_index = read(output / 'prediction_index.json')
            by_sample = {}
            for item in prediction_index:
                with np.load(output / item['path'], allow_pickle=False) as z:
                    by_sample.setdefault(item['sample_id'], {})[item['stroke_index']] = z['points_xyw_px'].copy()
            character_rows = []
            import cv2
            for sid in dataset.ids:
                image, points, offsets, _ = catalog.character_assets(sid)
                gt = [points[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
                pred = [by_sample[sid][i] for i in range(len(gt))]
                gm = [evaluation.raster(p) for p in gt]
                pm = [evaluation.raster(p) for p in pred]
                gt_union, pred_union = np.logical_or.reduce(gm), np.logical_or.reduce(pm)
                foreground = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1].astype(bool)
                character_rows.append(dict(sample_id=sid, character=catalog.rows[sid]['character'],
                    gt_conditioned_image_char_iou=evaluation.iou(foreground, pred_union),
                    gt_conditioned_ordered_trajectory_iou=sum(evaluation.iou(a,b) for a,b in zip(gm,pm))/len(gt),
                    gt_xyw_image_iou=evaluation.iou(foreground, gt_union)))
            with (output / 'characters.csv').open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(character_rows[0]))
                writer.writeheader(); writer.writerows(character_rows)
            whole = {k: float(np.mean([r[k] for r in character_rows])) for k in character_rows[0] if k not in ('sample_id','character')}
            report['gt_conditioned_character_means'] = whole
            report.update(comparator=name, **reference)
            write(output / 'summary.json', report)
            rows.append(dict(model=name, characters=report['characters'], strokes=report['strokes'],
                trajectory_iou=report['free_trajectory_iou'], aiou=report['casia_metrics']['aiou'],
                ldtw_px=report['casia_metrics']['ldtw_px'], dtw_sum_px=report['casia_metrics']['dtw_sum_px'],
                xy_mae_px=report['free']['resampled_xy_mae_px'], width_mae_px=report['free']['resampled_width_mae_px'],
                endpoint_l2_px=report['free']['endpoint_l2_px'], point_count_mae=report['free']['point_count_mae'],
                truncated_rate=report['free']['truncated_rate'], **whole, **{k: reference[k] for k in ('checkpoint', 'checkpoint_sha256')}))
            del model
            torch.cuda.empty_cache()
        destination = ROOT / 'models/reports/HiWTR_1915点层质量诊断_20261201_附件'
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / 'test_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        write(destination / 'test_comparison.json', rows)
        for p in (run / 'data_manifest.json', run / 'protocol.json', run / 'config.json', run / 'train/training_status.json'):
            shutil.copyfile(p, destination / p.name)
        for row in rows:
            source = run / 'test' / row['model']
            shutil.copyfile(source / 'summary.json', destination / (row['model'] + '_summary.json'))
            shutil.copyfile(source / 'strokes.jsonl', destination / (row['model'] + '_strokes.jsonl'))
            shutil.copyfile(source / 'characters.csv', destination / (row['model'] + '_characters.csv'))
        write(run / 'completed.json', dict(passed=True, models=3, test_characters=198, test_strokes=953,
            predictions_per_model=953, test_used_for_selection=False, result_csv=str(destination / 'test_comparison.csv')))
        report_path = ROOT / 'models/reports/HiWTR_1915点层质量诊断_20261201.md'
        text = report_path.read_text()
        text = '\n'.join('状态：训练与三模型最终测试已完成。' if line.startswith('状态：') else line for line in text.splitlines())
        section = '\n## 最终测试结果\n\nGT mask与完整首点XYW条件，后续自由生成；不是完整两阶段纯图像成绩。三个模型使用同一400点上限，CASIA初始参照的新增位置未训练。\n\n'
        section += '| 模型 | 单笔轨迹IoU ↑ | AIoU ↑ | LDTW px ↓ | XY MAE px ↓ | W MAE px ↓ |\n| --- | --- | --- | --- | --- | --- |\n'
        for row in rows:
            section += '| ' + row['model'] + ' | ' + ' | '.join(f'{row[k]:.6f}' for k in ('trajectory_iou', 'aiou', 'ldtw_px', 'xy_mae_px', 'width_mae_px')) + ' |\n'
        section += '\n[逐模型指标与逐笔明细](' + destination.name + '/test_comparison.csv)。完整XYW缓存保留在实验run/test中。与全量模型的差异包含训练数据规模、复杂度和预算，不单独证明标签质量的因果影响。\n'
        if '\n## 最终测试结果\n' in text:
            text = text.split('\n## 最终测试结果\n')[0]
        report_path.write_text(text.rstrip() + '\n' + section)
        print(json.dumps(rows, ensure_ascii=False), flush=True)
    finally:
        catalog.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('audit', 'train', 'evaluate'), required=True)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = read(args.config)
    run = args.config.resolve().parent
    assert sha(args.config) == read(run / 'protocol.json')['config_sha256']
    snapshot = run / 'runtime_sources.json'
    if snapshot.exists():
        assert all(sha(ROOT / rel) == expected for rel, expected in read(snapshot).items())
    device = torch.device(args.device)
    if args.mode == 'train' or device.type == 'cuda':
        assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available(), 'GPU work must run in Slurm'
    torch.set_num_threads(4)
    if args.mode == 'audit':
        assert args.output
        audit(config, device, args.output)
    elif args.mode == 'train':
        train(args.config, config, args.resume)
    else:
        assert device.type == 'cuda'
        final_evaluation(config, device, run)


if __name__ == '__main__':
    main()
