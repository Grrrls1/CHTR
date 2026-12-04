import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path('/home/lkh/workspace/CHTR')
RUNS = ROOT / 'models/runs/stroke_bridge'
OUT = RUNS / 'eval_20261204_original_transfer_val1000_v1'
METRICS = [
    'image_char_iou', 'ordered_trajectory_iou', 'character_trajectory_iou',
    'aiou', 'ldtw_px', 'aligned_xy_mae_px', 'aligned_width_mae_px',
    'aligned_endpoint_l2_px', 'aligned_point_count_mae', 'stroke_count_mae',
    'stroke_count_exact', 'ordered_mask_iou',
]


def read(path):
    return json.loads(path.read_text())


def rows(path):
    values = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r['sample_id']: r for r in values}
    assert len(result) == len(values) == 1000
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert read(OUT / 'status.json')['state'] == 'complete'
metadata = read(OUT / 'evaluation_metadata.json')
manifest = read(OUT / 'screening_manifest.json')
entries = {}
entries['original_transfer'] = dict(
    epoch=0, extra_updates=0, summary_path=OUT / 'val1000/summary.json',
    characters_path=OUT / 'val1000/characters.jsonl')
for variant in ['none', 'token', 'token_spatial']:
    run = RUNS / f'run_20261201_{variant}_v1'
    assert read(run / 'training_status.json')['state'] == 'complete'
    assert read(run / 'screening_manifest.json') == manifest
    config = read(run / 'config.json')
    assert config['stroke_checkpoint_sha256'] == metadata['stroke_checkpoint_sha256']
    assert config['point_checkpoint_sha256'] == metadata['point_checkpoint_sha256']
    log = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    best = max(log, key=lambda row: row['validation']['image_char_iou'])
    folder = run / f"val_epoch_{best['epoch']:03d}"
    entries[variant] = dict(
        epoch=best['epoch'], extra_updates=best['step'],
        summary_path=folder / 'summary.json', characters_path=folder / 'characters.jsonl')

all_rows = {}
for name, entry in entries.items():
    all_rows[name] = rows(entry['characters_path'])
    assert set(all_rows[name]) == set(manifest['val_ids'])
    summary = read(entry['summary_path'])
    assert summary['split'] == 'val' and not summary['test_used']
    assert summary['characters'] == 1000
    for metric in METRICS:
        values = [r[metric] for r in all_rows[name].values() if r[metric] is not None]
        assert math.isclose(statistics.mean(values), summary[metric], abs_tol=1e-12)
    assert sum(r['truncated'] for r in all_rows[name].values()) == summary['point_truncated']
    entry.update(summary=summary, summary_sha256=digest(entry['summary_path']),
                 characters_sha256=digest(entry['characters_path']))
    entry['summary_path'] = str(entry['summary_path'].relative_to(ROOT))
    entry['characters_path'] = str(entry['characters_path'].relative_to(ROOT))

original = all_rows['original_transfer']
for name, values in all_rows.items():
    for sid, row in values.items():
        for metric in ['predicted_strokes', 'stroke_count_mae', 'ordered_mask_iou']:
            assert math.isclose(row[metric], original[sid][metric], abs_tol=1e-12)

differences = {}
for candidate, reference in [
    ('none', 'original_transfer'), ('token', 'original_transfer'),
    ('token_spatial', 'original_transfer'), ('token', 'none'),
    ('token_spatial', 'none'),
]:
    comparison = {}
    for metric in METRICS:
        comparison[metric] = entries[candidate]['summary'][metric] - entries[reference]['summary'][metric]
    for metric in ['image_char_iou', 'ldtw_px']:
        deltas = [all_rows[candidate][sid][metric] - all_rows[reference][sid][metric]
                  for sid in manifest['val_ids']]
        rng = random.Random(42)
        samples = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(3000))
        comparison[metric + '_paired_bootstrap95'] = [samples[74], samples[2924]]
    differences[candidate + '_minus_' + reference] = comparison

result = dict(
    schema='hiwtr-original-transfer-bridge-val1000-comparison-v1',
    date='2026-12-04', characters=1000, split='val', test_used=False,
    aggregation='equal characters; aligned errors omit characters with no aligned stroke',
    checkpoint_selection='each trained arm best ImageCharIoU on val1000; original untouched',
    validation=dict(unique_ids=True, same_manifest=True, summaries_recomputed=True,
                    same_frozen_stroke_predictions=True, original_optimization_steps=0),
    bootstrap=dict(resamples=3000, seed=42, unit='paired character',
                   scope='sample uncertainty conditional on selected checkpoints; not training-seed variation or independent test'),
    models=entries, differences=differences)
(OUT / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
with (OUT / 'comparison.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['model', 'epoch', 'extra_updates'] + METRICS + ['point_truncated', 'point_predicted_strokes'])
    writer.writeheader()
    for name, entry in entries.items():
        writer.writerow(dict(model=name, epoch=entry['epoch'], extra_updates=entry['extra_updates'],
                             **{k: entry['summary'][k] for k in METRICS + ['point_truncated', 'point_predicted_strokes']}))
labels = {
    'image_char_iou': 'ImageCharIoU ↑', 'ordered_trajectory_iou': 'OrdIoU ↑',
    'character_trajectory_iou': 'GT-CharIoU ↑', 'aiou': 'AIoU ↑',
    'ldtw_px': 'LDTW px ↓', 'aligned_xy_mae_px': 'XY MAE px ↓',
    'aligned_width_mae_px': 'W MAE px ↓', 'aligned_endpoint_l2_px': '终点误差 px ↓',
    'aligned_point_count_mae': '点数 MAE ↓', 'stroke_count_mae': '笔数 MAE ↓',
    'stroke_count_exact': '笔数正确率 ↑', 'ordered_mask_iou': 'Ordered-Mask IoU ↑',
}
lines = [
    '# HiWTR 原始迁移与桥梁同集对比', '',
    '日期：2026-12-04。四组均在同一份 val1000 上进行完整两阶段纯图像推理，按字等权汇总。原始迁移权重没有更新；其余三组使用相同 train10000、5轮训练预算，按各组 val ImageCharIoU 选择最佳轮次。', '',
    '| 指标 | 原始迁移 | none 补训 | token | token_spatial |',
    '| --- | ---: | ---: | ---: | ---: |',
    '| 新增训练轮次 | 0 | 5 | 5 | 5 |',
    '| 选定轮次 | 原始权重 | 4 | 2 | 4 |',
]
for key, label in labels.items():
    cells = [f"{entry['summary'][key]:.6f}" for entry in entries.values()]
    lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
lines += ['', '| 比较 | ΔImageCharIoU | ΔOrdIoU | ΔLDTW px | Δ终点误差 px |',
          '| --- | ---: | ---: | ---: | ---: |']
for name, label in [
    ('none_minus_original_transfer', 'none − 原始迁移'),
    ('token_minus_original_transfer', 'token − 原始迁移'),
    ('token_spatial_minus_original_transfer', 'token_spatial − 原始迁移'),
    ('token_spatial_minus_none', 'token_spatial − none'),
]:
    values = differences[name]
    cells = [f"{values[key]:+.6f}" for key in
             ['image_char_iou', 'ordered_trajectory_iou', 'ldtw_px', 'aligned_endpoint_l2_px']]
    lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
lines += ['',
    'none 相对原始迁移描述额外监督训练的效果；token_spatial 相对 none 用于判断同预算下桥梁的增量收益。单次补训的改善不能单独证明原模型尚未收敛，仍需连续验证曲线。', '',
    '同序几何误差包含预测首点，按字等权；这些数值不与历史按笔加权完整 val 表或抽样 test 表直接相减。逐字重采样只反映当前选定权重下的样本不确定性，不代表训练种子方差或独立测试证据。', '',
    f"原始权重补评作业：{metadata['slurm_job_id']}；原始 S/P 哈希、数据清单及源码哈希见 evaluation_metadata.json。所有汇总已从1000个唯一ID的逐字记录重算，并核验四组冻结S的预测mask指标及笔数一致。", '',
    '[结构化对比](../runs/stroke_bridge/eval_20261204_original_transfer_val1000_v1/comparison.json) · [CSV](../runs/stroke_bridge/eval_20261204_original_transfer_val1000_v1/comparison.csv)', '',
]
report = ROOT / 'models/reports/HiWTR_原始迁移与桥梁同集对比_20261204.md'
report.write_text('\n'.join(lines))
print('Saved', report)
print(json.dumps({name: entry['summary'] for name, entry in entries.items()}, ensure_ascii=False, indent=2))
