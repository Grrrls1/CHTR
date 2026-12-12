"""Full-split free decoding and fixed-character galleries for stage two."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from models.datasets.single_stroke import collate_single_strokes
from models.losses.single_stroke import single_stroke_loss
from models.training.single_stroke import to_device
from models.training.transfer256_runtime import validation_loader, batch_to_device
from models.visualization.trajectory_gallery import write_compact_gallery, write_evaluation_index


def visualization_ids(dataset, count=30):
    # Freeze actual image IDs, spread over stroke counts, preferring distinct labels.
    counts = getattr(dataset.catalog, 'stroke_counts', None)
    labels = getattr(dataset.catalog, 'characters', None)
    ordered = sorted(dataset.ids, key=lambda sid: (counts[sid] if counts is not None else dataset.catalog.rows[sid]['stroke_count'], sid))
    seen = set(); unique = []
    for sid in ordered:
        label = labels[sid] if labels is not None else dataset.catalog.rows[sid]['character']
        if label not in seen:
            seen.add(label); unique.append(sid)
    return [unique[int(i)] for i in np.linspace(0, len(unique)-1, min(count, len(unique)), dtype=int)] if count else []


def pixels(points):
    return np.asarray(points, dtype=np.float32) * np.array([255., 255., 256.], np.float32)


def raster(points):
    canvas = np.zeros((256, 256), np.uint8)
    xy = np.rint(points[:, :2]).astype(int)
    for i, (x, y) in enumerate(xy):
        radius = max(1, min(128, round(float(points[i, 2])/2)))
        cv2.circle(canvas, (int(x), int(y)), radius, 1, -1)
        if i:
            width = max(1, min(256, round(float(points[i-1:i+1, 2].mean()))))
            cv2.line(canvas, tuple(xy[i-1]), (int(x), int(y)), 1, width)
    return canvas.astype(bool)


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def resampled_errors(gt, pred):
    # Compare equal normalized sequence progress; this is not DTW or time alignment.
    n = max(len(gt), len(pred), 2)
    t = np.linspace(0, 1, n)
    def resample(p):
        return np.stack([np.interp(t, np.linspace(0, 1, len(p)), p[:, j]) for j in range(3)], -1)
    error = resample(pred)[1:] - resample(gt)[1:]
    return dict(xy_mae_px=float(np.abs(error[:, :2]).mean()),
                width_mae_px=float(np.abs(error[:, 2]).mean()),
                width_bias_px=float(error[:, 2].mean()))


def overlay(image, mask):
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result[mask] = (60, 60, 220)
    return result


@torch.no_grad()
def evaluate_split(model, dataset, device, config, output, fixed_ids=None, indices=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    indices = range(len(dataset)) if indices is None else indices
    if not len(indices):
        raise ValueError('empty evaluation split')
    fixed_ids = list(fixed_ids if fixed_ids is not None else visualization_ids(dataset, config.get('visualize_characters', 30)))
    if not set(fixed_ids) <= set(dataset.ids):
        raise ValueError('visualization IDs must belong to evaluation split')
    selected = set(fixed_ids); cards = {}; groups = {}
    totals = {}; free_totals = {}; count = terminated = truncated = exact_length = 0
    terminal_hits = terminal_count = valid_hits = valid_count = 0
    batch_size = config.get('eval_batch_size', 32)
    cap = config.get('decode_max_points', config['model']['max_points'])
    threshold = config.get('validity_threshold', .5)
    benchmark = (config.get('dataset_backend') == 'casia_pot'
                 or config.get('selection_metric') == 'casia_metrics.aiou')
    benchmark_sums = {}; benchmark_counts = {}
    was_training = model.training
    model.eval()
    try:
        started=time.monotonic()
        progress_every=config.get('eval_progress_every_batches',0)
        with (output/'strokes.jsonl').open('w') as log:
            loader = validation_loader(dataset, indices, config)
            for batch_index, (samples, cpu_batch) in enumerate(loader):
                start = batch_index * batch_size
                batch = batch_to_device(cpu_batch, device, config.get('pin_memory', False))
                teacher = model(batch['images'], batch['history'], batch['active'])
                _, terms = single_stroke_loss(teacher, batch, config['width_weight'], config['valid_weight'])
                for k, value in terms.items():
                    if k not in ('terminal_recall', 'valid_recall'):
                        totals[k] = totals.get(k, 0.) + float(value)*len(samples)
                positive = teacher['valid_logits'].sigmoid() >= threshold
                terminal = batch['active'] & ~batch['valid']
                terminal_hits += int((~positive & terminal).sum()); terminal_count += int(terminal.sum())
                valid_hits += int((positive & batch['valid']).sum()); valid_count += int(batch['valid'].sum())
                # Only image and first XY/width enter free decoding. No GT length or later points.
                generated = model.generate(batch['images'], batch['history'][:, 0], cap, threshold)
                for s, result in zip(samples, generated):
                    gt = pixels(s['points'].numpy())
                    pred = pixels(result['points'].cpu().numpy())
                    gt_mask = raster(gt); pred_mask = raster(pred)
                    errors = resampled_errors(gt, pred)
                    metrics = dict(trajectory_iou=iou(gt_mask, pred_mask),
                                   resampled_xy_mae_px=errors['xy_mae_px'],
                                   resampled_width_mae_px=errors['width_mae_px'],
                                   resampled_width_bias_px=errors['width_bias_px'],
                                   endpoint_l2_px=float(np.linalg.norm(pred[-1, :2]-gt[-1, :2])),
                                   point_count_mae=abs(len(pred)-len(gt)))
                    if benchmark:
                        from models.training.casia_benchmark_metrics import trajectory_metrics
                        image = np.rint(s['image'][0].numpy()*255).astype(np.uint8)
                        bm = trajectory_metrics(image, [gt], [pred])
                        for key in ('aiou', 'dtw_sum_px', 'ldtw_px'):
                            value = bm[key]
                            if value is not None:
                                benchmark_sums[key] = benchmark_sums.get(key, 0.)+value
                                benchmark_counts[key] = benchmark_counts.get(key, 0)+1
                        metrics.update({key:bm[key] for key in ('aiou','dtw_sum_px','ldtw_px')})
                    for k, value in metrics.items():free_totals[k] = free_totals.get(k, 0.) + value
                    terminated += int(result['terminated']); truncated += int(result['truncated'])
                    exact_length += int(len(pred) == len(gt)); count += 1
                    row = dict(sample_id=s['sample_id'], character=s['character'], stroke_index=s['stroke_index'],
                               gt_points=len(gt), predicted_points=len(pred), point_count_error=len(pred)-len(gt),
                               stop_reason=result['stop_reason'], first_xyz_exact=bool(np.array_equal(gt[0], pred[0])), **metrics)
                    log.write(json.dumps(row, ensure_ascii=False)+'\n')
                    if s['sample_id'] in selected:
                        sid = s['sample_id']; folder = output/sid; folder.mkdir(parents=True, exist_ok=True)
                        if sid not in groups:
                            original = dataset.catalog.character_assets(sid)[0]
                            groups[sid] = [original, []]
                        groups[sid][1].append((s['stroke_index'],gt,pred))
                        cards.setdefault(sid, []).append(row)
                if (progress_every and ((start//batch_size+1)%progress_every==0 or count==len(indices))) or count % max(batch_size, 1024//batch_size*batch_size) == 0:
                    elapsed=time.monotonic()-started
                    rate=count/max(elapsed,1e-9)
                    print(json.dumps(dict(kind='evaluation_progress',split=dataset.split,strokes=count,total=len(indices),
                                          percent=round(100*count/len(indices),2),elapsed_seconds=round(elapsed,1),
                                          strokes_per_second=round(rate,3),eta_seconds=round((len(indices)-count)/rate,1))),flush=True)
                    log.flush()
        teacher_metrics = {k: v/count for k,v in totals.items()}
        teacher_metrics.update(terminal_recall=terminal_hits/max(terminal_count,1), valid_recall=valid_hits/max(valid_count,1))
        free_metrics = {k: v/count for k,v in free_totals.items()}
        free_metrics.update(terminated=terminated, truncated=truncated, terminated_rate=terminated/count,
                            truncated_rate=truncated/count, exact_point_count_rate=exact_length/count)
        summary = dict(split=dataset.split, full_split=len(indices)==len(dataset), strokes=count,
                       condition='ground-truth stroke mask and first XY/width; later points freely predicted',
                       teacher_forced=teacher_metrics, free=free_metrics,
                       free_trajectory_iou=free_metrics['trajectory_iou'],
                       decode_max_points=cap, threshold=threshold, visualization_ids=fixed_ids,
                       visualized_characters=len(cards),
                       metric_notes='IoU uses identical XY/diameter rasterization of GT and prediction. Resampled errors compare equal normalized sequence progress, exclude the given first point, and are not DTW. Stroke metrics are averaged equally; validity recalls use global point counts.')
        if benchmark:
            from models.training.casia_benchmark_metrics import PROTOCOL
            summary['casia_metrics'] = {k:benchmark_sums[k]/benchmark_counts[k] for k in benchmark_sums}
            summary['casia_metric_protocol'] = PROTOCOL
            summary['casia_metric_aggregation'] = 'equal stroke mean; GT mask and first XYW provided'
            if hasattr(dataset.catalog, 'protocol'):
                summary['render_protocol'] = dataset.catalog.protocol
            else:
                summary['render_protocol'] = dict(size=256, source='stored calligraphy image and XYW labels',
                                                  synthetic_width=False)
        (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        titles = {}
        for sid in fixed_ids:
            if sid not in cards:continue
            original, paths = groups[sid]
            folder = output/sid
            paths.sort(key=lambda row: row[0])
            title = dataset.catalog.rows[sid]['character']+' '+sid
            titles[sid] = title
            indices_saved=[r[0] for r in paths]
            write_compact_gallery(folder,title,original,[r[1] for r in paths],[r[2] for r in paths],
                                  indices=indices_saved,complete=indices_saved==list(range(dataset.catalog.rows[sid]['stroke_count'])),
                                  metadata=cards[sid])
        write_evaluation_index(output, summary, titles)
        return summary
    finally:
        model.train(was_training)
