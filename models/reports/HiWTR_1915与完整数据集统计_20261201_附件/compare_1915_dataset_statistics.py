"""Compare frozen dataset metadata, without inference or rewriting any labels."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import unicodedata

import lmdb

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'reproduction/pipeline_runs/calligraphy_full_gpu0_20261013_134511_2134141'
OUT = ROOT / 'models/reports/HiWTR_1915与完整数据集统计_20261201_附件'
IOU_KEYS = ('mask_extraction_whole', 'mask_cleanup_whole', 'trajectory_whole',
            'trajectory_stroke_min', 'trajectory_stroke_mean', 'trajectory_stroke_median', 'trajectory_stroke_max')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    a = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not a:
        return dict(n=0, mean=None, sd=None, min=None, p05=None, median=None, p95=None, max=None)
    def q(t):
        z = (len(a) - 1) * t
        i, j = int(z), min(int(z) + 1, len(a) - 1)
        return a[i] + (a[j] - a[i]) * (z - i)
    return dict(n=len(a), mean=statistics.fmean(a), sd=statistics.stdev(a) if len(a) > 1 else None,
                min=a[0], p05=q(.05), median=statistics.median(a), p95=q(.95), max=a[-1])


def load(path):
    rows, digest = {}, hashlib.sha256()
    with path.open('rb') as stream:
        for index, line in enumerate(stream):
            digest.update(line)
            r = json.loads(line)
            sid = r['sample_id']
            assert sid not in rows
            ready = r['build_status'] == 'trajectory_ready'
            sm = r['stroke_map']
            assert len(sm) == r['stroke_count']
            lengths, position = [], 0
            for i, s in enumerate(sm):
                assert s['stroke_index'] == i
                if ready:
                    a, b = s['point_range']
                    assert a == position and b > a
                    lengths.append(b - a)
                    position = b
            scores = r.get('stage_iou', {})
            rows[sid] = dict(sample_id=sid, character=r['character'], ready=ready,
                stroke_count=r['stroke_count'], point_count=sum(lengths) if ready else None,
                lengths=lengths, stroke_ious=[s.get('stroke_iou') for s in sm],
                stroke_types=[s['stroke_label'] for s in sm],
                human_review_performed=bool(r.get('human_review_performed', False)),
                manual_review=bool(r.get('manual_review', False)),
                quality_passed=bool(r.get('quality', {}).get('passed', False)),
                all_strokes_passed=bool(r.get('quality', {}).get('all_strokes_passed', False)),
                trajectory_sha256=r.get('trajectory_sha256'), image_sha256=r.get('image_sha256'),
                **{k: scores.get(k) for k in IOU_KEYS})
            if (index + 1) % 20000 == 0:
                print(path.parent.name, index + 1, flush=True)
    return rows, digest.hexdigest()


def summarize(rows):
    chars = Counter(r['character'] for r in rows)
    ready = [r for r in rows if r['ready']]
    point_lengths = [n for r in ready for n in r['lengths']]
    stroke_ious = [x for r in ready for x in r['stroke_ious'] if x is not None]
    return dict(records=len(rows), ready_records=len(ready), pending_records=len(rows) - len(ready),
        unique_labels=len(chars), unique_single_hanzi=sum(is_hanzi(c) for c in chars),
        non_single_hanzi_labels=[c for c in chars if not is_hanzi(c)],
        strokes=sum(r['stroke_count'] for r in rows), ready_strokes=len(point_lengths),
        total_points=sum(point_lengths), human_review_performed=sum(r['human_review_performed'] for r in rows),
        manual_review_flag=sum(r['manual_review'] for r in rows),
        quality_passed=sum(r['quality_passed'] for r in rows),
        all_strokes_passed=sum(r['all_strokes_passed'] for r in ready),
        whole_and_all_strokes_passed=sum(r['quality_passed'] and r['all_strokes_passed'] for r in ready),
        trajectory_whole_ge={str(t): sum(r['trajectory_whole'] is not None and r['trajectory_whole'] >= t for r in ready)
                             for t in (.8, .85, .87, .9, .95)},
        stroke_count=stats(r['stroke_count'] for r in rows),
        points_per_character=stats(r['point_count'] for r in ready), points_per_stroke=stats(point_lengths),
        samples_per_character_label=stats(chars.values()),
        single_sample_labels=sum(v == 1 for v in chars.values()),
        per_stroke_iou=stats(stroke_ious),
        strokes_over_256_points=sum(x > 256 for x in point_lengths),
        strokes_over_400_points=sum(x > 400 for x in point_lengths),
        chars_over_32_strokes=sum(r['stroke_count'] > 32 for r in ready),
        **{k: stats(r[k] for r in rows) for k in IOU_KEYS})


def is_hanzi(c):
    return len(c) == 1 and unicodedata.name(c, '').startswith(('CJK UNIFIED IDEOGRAPH-', 'CJK COMPATIBILITY IDEOGRAPH-'))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = RUN / 'skeleton_continuation_v1/dataset/training_manifest.jsonl'
    fp = RUN / 'skeleton_all_clean_v1/manifest.jsonl'
    strict, sh = load(sp)
    full, fh = load(fp)
    split_path = ROOT / 'models/data_splits/full_character_v1.json'
    split = read(split_path)
    membership = {sid: name for name in ('train', 'val', 'test') for sid in split[name + '_ids']}
    ready_ids = {sid for sid, r in full.items() if r['ready']}
    assert set(membership) == ready_ids and len(membership) == sum(len(split[n + '_ids']) for n in ('train', 'val', 'test'))
    assert len(strict) == 1915 and len(full) == 73606 and len(ready_ids) == 71457
    assert sh == read(ROOT / 'data/chtr_mmah_lmdb_1915/summary.json')['source_manifest_sha256']
    assert set(strict) <= ready_ids
    paired = []
    for sid, a in strict.items():
        b = full[sid]
        paired.append(dict(sample_id=sid, character=a['character'], original_split=membership[sid],
            same_image_hash=a['image_sha256'] == b['image_sha256'],
            same_trajectory_hash=a['trajectory_sha256'] == b['trajectory_sha256'],
            same_lengths=a['lengths'] == b['lengths'],
            same_stroke_types=a['stroke_types'] == b['stroke_types'],
            strict_trajectory_iou=a['trajectory_whole'], full_trajectory_iou=b['trajectory_whole'],
            strict_cleanup_iou=a['mask_cleanup_whole'], full_cleanup_iou=b['mask_cleanup_whole']))
    for name, expected_all, expected_ready in [('chtr_mmah_lmdb_1915', set(strict), set(strict)),
                                              ('chtr_mmah_lmdb', set(full), ready_ids)]:
        with lmdb.open(str(ROOT / 'data' / name), readonly=True, lock=False, readahead=False) as env:
            with env.begin() as txn:
                assert set(json.loads(txn.get(b'__ids__'))) == expected_all
                assert set(json.loads(txn.get(b'__ids_ready__'))) == expected_ready
                meta = json.loads(txn.get(b'__meta__'))
                assert meta['count'] == len(expected_all)
    strict_chars = {r['character'] for r in strict.values()}
    grouped = dict(strict_1915=list(strict.values()), full_all_records=list(full.values()),
        full_ready=[full[s] for s in sorted(ready_ids)],
        full_ready_excluding_1915=[r for sid, r in full.items() if r['ready'] and sid not in strict],
        full_ready_same_character_labels=[r for r in full.values() if r['ready'] and r['character'] in strict_chars])
    for n in ('train', 'val', 'test'):
        grouped['full_' + n] = [full[s] for s in split[n + '_ids']]
        grouped['strict_1915_in_' + n] = [r for sid, r in strict.items() if membership[sid] == n]
    summaries = {name: summarize(rows) for name, rows in grouped.items()}
    by_char = defaultdict(lambda: dict(full_all=0, full_ready=0, pending=0, train=0, val=0, test=0, strict_1915=0, scores=[]))
    for sid, r in full.items():
        v = by_char[r['character']]
        v['full_all'] += 1
        if r['ready']:
            v['full_ready'] += 1
            v[membership[sid]] += 1
            v['scores'].append(r['trajectory_whole'])
        else:
            v['pending'] += 1
        v['strict_1915'] += sid in strict
    inventory = []
    for char, counts in sorted(by_char.items()):
        scores = counts.pop('scores')
        inventory.append(dict(character=char, unicode=' '.join(f'U+{ord(c):04X}' for c in char),
            is_single_hanzi=is_hanzi(char), **counts,
            ready_trajectory_iou_mean=statistics.fmean(scores) if scores else None,
            ready_trajectory_iou_max=max(scores) if scores else None))
    coverage = dict(strict_unique_labels=len(strict_chars),
        full_all_unique_labels=len(by_char), full_ready_unique_labels=summaries['full_ready']['unique_labels'],
        strict_character_coverage_of_ready=len(strict_chars) / summaries['full_ready']['unique_labels'],
        ready_labels_missing_from_1915=sum(r['full_ready'] > 0 and r['strict_1915'] == 0 for r in inventory),
        labels_only_pending=sum(r['full_ready'] == 0 for r in inventory),
        labels_with_train_sample=sum(r['train'] > 0 for r in inventory),
        ready_labels_without_train_sample=sum(r['full_ready'] > 0 and r['train'] == 0 for r in inventory),
        minimum_one_per_label_all=len(by_char), minimum_one_per_label_ready=summaries['full_ready']['unique_labels'])
    out = dict(date='2026-12-01', method='Full scan of frozen metadata manifests; no inference, no raster recomputation, no sample edits.',
        sources=dict(strict_manifest=str(sp), strict_manifest_sha256=sh, full_manifest=str(fp), full_manifest_sha256=fh,
                     split=str(split_path), split_sha256=sha(split_path)), summaries=summaries, coverage=coverage)
    dump('summary.json', out)
    flat = []
    for name, values in summaries.items():
        for metric, value in values.items():
            if isinstance(value, dict) and 'n' in value:
                flat.append(dict(group=name, metric=metric, **value))
    write_csv('metric_distributions.csv', flat)
    write_csv('character_inventory.csv', inventory)
    write_csv('characters_missing_1915.csv', [r for r in inventory if r['full_ready'] and not r['strict_1915']])
    write_csv('paired_same_sample.csv', paired)
    per_sample = []
    for name, values in [('strict_1915', strict), ('full', full)]:
        for sid, r in values.items():
            per_sample.append(dict(dataset=name, sample_id=sid, character=r['character'], ready=r['ready'],
                original_split=membership.get(sid, 'pending'), stroke_count=r['stroke_count'], point_count=r['point_count'],
                min_stroke_points=min(r['lengths']) if r['lengths'] else None,
                max_stroke_points=max(r['lengths']) if r['lengths'] else None,
                quality_passed=r['quality_passed'], all_strokes_passed=r['all_strokes_passed'],
                human_review_performed=r['human_review_performed'],
                image_sha256=r['image_sha256'], trajectory_sha256=r['trajectory_sha256'], **{k: r[k] for k in IOU_KEYS}))
    write_csv('per_sample.csv', per_sample)
    for filename, field in [('stroke_count_distribution.csv', 'stroke_count'), ('stroke_point_count_distribution.csv', 'lengths')]:
        hist = []
        for name in ('strict_1915', 'full_ready'):
            values = [r[field] for r in grouped[name]] if field != 'lengths' else [x for r in grouped[name] for x in r[field]]
            hist.extend(dict(group=name, value=x, count=n, fraction=n / len(values)) for x, n in sorted(Counter(values).items()))
        write_csv(filename, hist)
    # Independent exported CSV recount, not just trusting the in-memory result.
    raw = list(csv.DictReader((OUT / 'per_sample.csv').open(encoding='utf-8-sig')))
    for name, label in [('strict_1915', 'strict_1915'), ('full_ready', 'full')]:
        selected = [r for r in raw if r['dataset'] == label and r['ready'] == 'True']
        assert len(selected) == summaries[name]['ready_records']
        assert len({r['character'] for r in selected}) == summaries[name]['unique_labels']
        assert sum(int(r['stroke_count']) for r in selected) == summaries[name]['ready_strokes']
        assert sum(int(r['point_count']) for r in selected) == summaries[name]['total_points']
        for k in ('mask_cleanup_whole', 'trajectory_whole'):
            assert abs(statistics.mean(float(r[k]) for r in selected) - summaries[name][k]['mean']) < 1e-12
    dump('acceptance.json', dict(passed=True, strict_manifest_frozen_hash_matched=True,
        source_manifest_ids_match_lmdb_indexes=True, strict_is_ready_subset=True,
        overlap_pairs=len(paired), identical_trajectory_hashes=sum(r['same_trajectory_hash'] for r in paired),
        identical_image_hashes=sum(r['same_image_hash'] for r in paired),
        independent_csv_recount='counts, characters, strokes, points and IoU means passed',
        script_sha256=sha(Path(__file__)), inference=False, label_edits=False,
        caveat='Metadata audit. Per-point coordinates/widths, actual asset integrity, current-render IoU, semantic stroke order and human approval are not newly verified.'))
    (OUT / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps(dict(coverage=coverage, groups={name: {k: value for k, value in s.items() if k in
        ('records', 'unique_labels', 'unique_single_hanzi', 'ready_strokes', 'total_points', 'stroke_count', 'points_per_stroke',
         'mask_cleanup_whole', 'trajectory_whole', 'trajectory_stroke_mean', 'human_review_performed', 'quality_passed')}
        for name, s in summaries.items() if name in ('strict_1915', 'full_ready', 'full_all_records', 'full_ready_same_character_labels')}),
        ensure_ascii=False, indent=2), flush=True)
    print('OUTPUT', OUT, flush=True)


if __name__ == '__main__':
    main()
