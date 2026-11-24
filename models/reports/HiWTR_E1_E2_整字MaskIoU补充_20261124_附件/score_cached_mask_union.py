"""CPU-only whole-character mask unions from immutable E1/E2 instance caches."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.training.single_stroke import make_catalog
from models.training.single_stroke_evaluation import raster
from models.datasets.single_stroke import StrokeCatalog

RUN = ROOT / 'models/runs/start_noise_stage_cross/run_20261120_v1'
OUT = ROOT / 'models/reports/HiWTR_E1_E2_整字MaskIoU补充_20261124_附件'
FIELDS = ('mask_union_gt_iou', 'mask_union_image_iou', 'mask_union_image_precision',
          'mask_union_image_recall', 'gt_mask_union_image_iou', 'gt_xyw_image_iou',
          'ordered_mask_iou')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def iou(a, b):
    return int(np.count_nonzero(a & b)) / max(1, int(np.count_nonzero(a | b)))


def union(masks):
    return np.any(masks, axis=0) if len(masks) else np.zeros((256, 256), bool)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    return {k: statistics.fmean(r[k] for r in rows) for k in FIELDS}


class SelectedStrokeCatalog(StrokeCatalog):
    """Read selected LMDB rows, validating their image/trajectory asset hashes."""
    def __init__(self, config, selected_ids):
        self.path = str((ROOT / config['dataset']).resolve())
        self.split_file = str(ROOT / config['split_file'])
        self.split = read(Path(self.split_file))
        self.fingerprint = self.split['dataset_fingerprint']
        self.env = self.env_pid = self.cached_id = self.cached_assets = None
        self.rows, self.asset_checks = {}, {}
        with self._env().begin() as txn:
            ready = set(json.loads(txn.get(b'__ids_ready__')))
            assert set(selected_ids) <= ready
            for sid in selected_ids:
                raw = txn.get(sid.encode())
                row = json.loads(raw)
                assert row['sample_id'] == sid and row['build_status'] == 'trajectory_ready'
                checks = dict(metadata_sha256=hashlib.sha256(raw).hexdigest())
                for name in ('image', 'trajectory'):
                    value = txn.get(row[name + '_key'].encode())
                    actual = hashlib.sha256(value).hexdigest()
                    assert actual == row[name + '_sha256'], (sid, name)
                    checks[name + '_sha256'] = actual
                self.rows[sid], self.asset_checks[sid] = row, checks


def main():
    cv2.setNumThreads(4)
    cfg, rev = read(RUN / 'protocol.json'), read(RUN / 'code_revision.json')
    identity = digest(dict(protocol=cfg, source=rev['source_sha256']))
    assert cfg['threshold'] == .5
    source_checks = {}
    for rel, expected in rev['source_sha256'].items():
        actual = sha(ROOT / rel)
        assert actual == expected, ('frozen source changed', rel)
        source_checks[rel] = actual
    OUT.mkdir(parents=True, exist_ok=True)
    rows, repeat_rows, manifests, selected_asset_checks = [], [], {}, {}
    for domain, dc in cfg['domains'].items():
        assert sha(ROOT / dc['config']['split_file']) == dc['split_sha256']
        catalog = (SelectedStrokeCatalog(dc['config'], sorted(set(dc['val_ids'] + dc['test_ids'])))
                   if domain == 'BOOK' else make_catalog(dc['config']))
        if domain == 'BOOK':
            selected_asset_checks[domain] = catalog.asset_checks
        try:
            assert catalog.fingerprint == dc['fingerprint']
            for split in ('val', 'test'):
                groups = []
                if split == 'val':
                    p = RUN / 'manifests' / domain / 'val100.json'
                    assert sha(p) == dc['val_manifest_sha256']
                    groups.append((20261120, read(p)['ids'], p))
                else:
                    for seed in cfg['repeats']:
                        p = RUN / 'manifests' / domain / f'seed_{seed}.json'
                        assert sha(p) == dc['test_manifest_sha256'][str(seed)]
                        groups.append((seed, read(p)['ids'], p))
                ids = sorted({sid for _, selected, _ in groups for sid in selected})
                assert ids == sorted(dc[split + '_ids']) and all(len(g[1]) == 100 for g in groups)
                for seed, selected, p in groups:
                    manifests[f'{split}/{domain}/{seed}'] = dict(ids=selected, sha256=sha(p))
                by_stage = {stage: {} for stage in ('BOOK', 'TRANSFER')}
                for index, sid in enumerate(ids):
                    image, points, offsets, gt_masks = catalog.character_assets(sid)
                    gt_masks = gt_masks.astype(bool)
                    gm = union(gt_masks)
                    threshold, foreground = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    foreground = foreground.astype(bool)
                    if split == 'test':
                        baseline = ROOT / 'models/runs/sampled_cross_domain_test/run_20261120_n100/image_reference_metrics_v1/per_character_cache/M_TRANSFER' / domain / (digest(sid) + '.json')
                        assert read(baseline)['input_image_sha256'] == hashlib.sha256(image.tobytes()).hexdigest()
                    gt_render = union(np.asarray([raster(points[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]))
                    for stage in by_stage:
                        p = RUN / 'instances' / split / domain / stage / (digest(sid) + '.json')
                        meta = read(p)
                        assert meta['committed'] and meta['identity'] == identity
                        assert (meta['sample_id'], meta['domain'], meta['stage']) == (sid, domain, stage)
                        mask_sha = sha(p.with_suffix('.npz'))
                        assert mask_sha == meta['npz_sha256']
                        assert meta['mask_encoding'] == 'threshold .5, uint8 packbits last axis'
                        with np.load(p.with_suffix('.npz'), allow_pickle=False) as z:
                            masks = np.unpackbits(z['mask_bits'], axis=-1, count=256).astype(bool)
                            assert masks.shape == (len(z['starts']), 256, 256)
                        pred = union(masks)
                        ordered = sum(iou(a, b) for a, b in zip(gt_masks, masks)) / max(len(gt_masks), len(masks), 1)
                        e2 = read(RUN / 'E2' / split / domain / (stage + '_BOOK') / p.name)
                        assert e2['committed'] and e2['identity'] == identity
                        assert e2['stage_npz_sha256'] == mask_sha
                        assert abs(ordered - e2['metrics']['ordered_mask_iou']) < 1e-12
                        hits = int(np.count_nonzero(pred & foreground))
                        row = dict(split=split, domain=domain, stage=stage, sample_id=sid,
                            gt_strokes=len(gt_masks), predicted_strokes=len(masks),
                            mask_union_gt_iou=iou(pred, gm), mask_union_image_iou=iou(pred, foreground),
                            mask_union_image_precision=hits / max(1, int(pred.sum())),
                            mask_union_image_recall=hits / max(1, int(foreground.sum())),
                            gt_mask_union_image_iou=iou(gm, foreground), gt_xyw_image_iou=iou(gt_render, foreground),
                            ordered_mask_iou=ordered, otsu_threshold=float(threshold), empty_union=int(not pred.any()),
                            image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                            gt_masks_sha256=hashlib.sha256(gt_masks.tobytes()).hexdigest(),
                            mask_npz_sha256=mask_sha, metadata_sha256=sha(p))
                        rows.append(row)
                        by_stage[stage][sid] = row
                    if (index + 1) % 100 == 0:
                        print(domain, split, index + 1, '/', len(ids), flush=True)
                for stage, data in by_stage.items():
                    for seed, selected, _ in groups:
                        repeat_rows.append(dict(split=split, domain=domain, stage=stage, seed=seed,
                            characters=len(selected), **summarize([data[s] for s in selected])))
        finally:
            catalog.close()
    summary, pairs, paired_summary = [], [], []
    for split in ('val', 'test'):
        for domain in cfg['domains']:
            for stage in ('BOOK', 'TRANSFER'):
                rs = [r for r in repeat_rows if (r['split'], r['domain'], r['stage']) == (split, domain, stage)]
                s = dict(split=split, domain=domain, stage=stage, repeats=len(rs), characters_per_repeat=100)
                for k in FIELDS:
                    s[k + '_mean'] = statistics.fmean(r[k] for r in rs)
                    s[k + '_sd'] = statistics.stdev(r[k] for r in rs) if len(rs) > 1 else None
                summary.append(s)
            b = {r['seed']: r for r in repeat_rows if (r['split'], r['domain'], r['stage']) == (split, domain, 'BOOK')}
            t = {r['seed']: r for r in repeat_rows if (r['split'], r['domain'], r['stage']) == (split, domain, 'TRANSFER')}
            for seed in b:
                pairs.append(dict(split=split, domain=domain, seed=seed, difference='TRANSFER-BOOK',
                                  **{k: t[seed][k] - b[seed][k] for k in FIELDS}))
            rs = [r for r in pairs if (r['split'], r['domain']) == (split, domain)]
            s = dict(split=split, domain=domain, difference='TRANSFER-BOOK', repeats=len(rs))
            for k in FIELDS:
                s[k + '_mean'] = statistics.fmean(r[k] for r in rs)
                s[k + '_sd'] = statistics.stdev(r[k] for r in rs) if len(rs) > 1 else None
            paired_summary.append(s)
    assert len(rows) == 2366 and len(repeat_rows) == 24 and len(summary) == 8
    assert len({(r['split'], r['domain'], r['stage'], r['sample_id']) for r in rows}) == len(rows)
    # Existing independent image-reference computation must agree on the same test manifests.
    ref = ROOT / 'models/reports/HiWTR_双域完整两阶段重复抽样评估汇总_20261120_附件/gt_image_consistency.csv'
    for r in csv.DictReader(ref.open(encoding='utf-8-sig')):
        for s in summary:
            if s['split'] == 'test' and s['domain'] == r['test_domain']:
                assert abs(s['gt_xyw_image_iou_mean'] - float(r['gt_xyw_image_iou_mean'])) < 1e-12
    for name, values in [('characters.csv', rows), ('per_repeat.csv', repeat_rows), ('mean_std.csv', summary),
                         ('paired_repeats.csv', pairs), ('paired_mean_std.csv', paired_summary)]:
        write_csv(OUT / name, values)
    # Independently reload exported CSVs and recompute means/SDs using NumPy.
    exported = list(csv.DictReader((OUT / 'per_repeat.csv').open(encoding='utf-8-sig')))
    for s in summary:
        rs = [r for r in exported if all(r[k] == str(s[k]) for k in ('split', 'domain', 'stage'))]
        for k in FIELDS:
            vals = [float(r[k]) for r in rs]
            assert abs(float(np.mean(vals)) - s[k + '_mean']) < 1e-12
            if len(vals) > 1:
                assert abs(float(np.std(vals, ddof=1)) - s[k + '_sd']) < 1e-12
    protocol = dict(name='cached_stroke_mask_union_otsu256_v1', date='2026-11-24',
        inference_rerun=False, training=False, model_loaded=False, device='CPU',
        source_run=str(RUN), source_identity=identity, source_protocol_sha256=sha(RUN / 'protocol.json'),
        source_code_revision_sha256=sha(RUN / 'code_revision.json'), verified_frozen_sources=source_checks,
        book_data_validation='Frozen split SHA256 and declared dataset fingerprint; selected ready-row identity and image/trajectory asset hashes checked, all ordered-mask scores reproduced. Full LMDB metadata fingerprint not rescanned.',
        selected_asset_checks=selected_asset_checks,
        script_sha256=sha(Path(__file__)), manifests=manifests,
        masks='Committed .5-threshold binary masks; logical OR over ALL predicted instances. No image clipping, GT matching, component filtering or score-based selection.',
        gt_reference='Logical OR over all stored/rendered GT stroke masks, not GT XYW raster.',
        image_reference='Actual uint8 model input, OpenCV THRESH_BINARY_INV + THRESH_OTSU.',
        aggregation='Equal character mean within each frozen draw; test mean and sample SD(ddof=1) over five draws. val100 is one draw with no SD. Overlapping draws are not independent training runs.',
        scope='Raw S_BOOK/S_TRANSFER caches; E2 BB=BT and TB=TT. Not the substituted effective masks in E1 oracle/noise conditions.',
        runtime=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__))
    (OUT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'score_cached_mask_union.py').write_bytes(Path(__file__).read_bytes())
    acceptance = dict(passed=True, unique_mask_cases=len(rows), test_cases=1966, val_cases=400,
        test_repeat_rows=20, val_rows=4, source_sha256_checks='all passed', ordered_mask_reproduction='2366/2366',
        selected_book_image_trajectory_asset_hashes='583/583 passed', historical_test_image_hashes='983/983 matched',
        gt_xyw_image_reference_reproduction='all domains and stages matched <1e-12',
        independent_csv_mean_sd='passed', inference_rerun=False, frozen_sources_modified=False)
    (OUT / 'acceptance.json').write_text(json.dumps(acceptance, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('OUTPUT', OUT, flush=True)


if __name__ == '__main__':
    main()
