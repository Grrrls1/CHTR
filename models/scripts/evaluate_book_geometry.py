"""BOOK geometry ablation. Run from repository root with book_geometry.slurm."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import sys
import time
import traceback
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.scripts.evaluate_mask_start_stage import Experiment, c, old
from models.scripts.score_cached_mask_union import RUN

cv2.setNumThreads(1)
KEYS = ['image_char_iou', 'aiou', 'ordered_trajectory_iou', 'ldtw_px',
        'aligned_xy_mae_px', 'aligned_width_mae_px', 'aligned_endpoint_l2_px']
GROUPS = {'A': (0, 0), 'B': (0, .25), 'C': (2, 0), 'D': (2, .25)}
REASONS = ['accepted', 'endpoint', 'short', 'degenerate', 'outside_canvas',
           'outside_mask', 'no_edge', 'width_gate']


def section(p, mask):
    """Return signed midline shift as a vector and diameter residual per point."""
    n = len(p)
    delta = np.zeros((n, 3))
    if n < 3:
        return delta, Counter(short=n)
    idx = np.arange(n)
    tangent = p[np.minimum(idx+2, n-1), :2].astype(float) - p[np.maximum(idx-2, 0), :2]
    length = np.linalg.norm(tangent, axis=1)
    normal = tangent[:, ::-1] * [-1, 1] / np.maximum(length[:, None], 1e-12)
    steps = np.arange(-64, 65) * .5
    xy = p[:, None, :2] + normal[:, None, :] * steps[None, :, None]
    values = map_coordinates(mask.astype(float), xy.transpose(2, 0, 1)[::-1],
                             order=1, mode='constant', cval=-1)
    distances = []
    invalid = np.zeros(n, bool)
    missing = np.zeros(n, bool)
    for ray in (values[:, 64:], values[:, 64::-1]):
        hits = ray[:, 1:] <= .5
        j = hits.argmax(axis=1)
        lo, hi = ray[idx, j], ray[idx, j+1]
        missing |= ~hits.any(axis=1)
        invalid |= hi < 0
        distances.append(.5 * (j + (lo-.5)/np.maximum(lo-hi, 1e-12)))
    plus, minus = distances
    width = plus + minus
    reason = np.select([(idx == 0) | (idx == n-1), length <= 1e-12,
                        values[:, 64] < 0, values[:, 64] <= .5, invalid, missing,
                        (width < .5*p[:, 2]) | (width > 1.5*p[:, 2])],
                       [1, 3, 4, 5, 4, 6, 7], default=0)
    ok = reason == 0
    delta[ok, :2] = normal[ok] * ((plus-minus)[ok, None]/2)
    delta[ok, 2] = width[ok] - p[ok, 2]
    return delta, Counter(REASONS[i] for i in reason)


def apply(paths, deltas, limit, blend):
    result = []
    for p, d in zip(paths, deltas):
        q = p.copy()
        if limit:
            norm = np.linalg.norm(d[:, :2], axis=1)
            q[:, :2] += d[:, :2] * (limit/np.maximum(limit, norm))[:, None]
        if blend:
            q[:, 2] += blend*d[:, 2]
        result.append(q)
    return result


def load(split, sid):
    inst = exp.load_stage(split, 'BOOK', 'TRANSFER', sid)
    rec = exp.cached(exp.e2_path(split, 'BOOK', 'TRANSFER', 'TRANSFER', sid))
    assert rec and rec['sample_id'] == inst['meta']['sample_id'] == sid
    assert rec['split'] == split and rec['domain'] == inst['meta']['domain'] == 'BOOK'
    assert rec['point'] == rec['stage'] == inst['meta']['stage'] == 'TRANSFER'
    assert rec['stage_npz_sha256'] == inst['meta']['npz_sha256']
    paths = c.paths_from(rec)
    states = rec['prediction']['point_states']
    assert inst['masks'].shape == (len(paths), 256, 256)
    assert len(paths) == len(states) == len(inst['starts'])
    for p, start in zip(paths, inst['starts']):
        assert np.isfinite(p).all() and np.array_equal(p[0], start*c.SCALE)
    return paths, states, inst, rec


def score(split, sid, groups):
    t = time.monotonic()
    paths, states, inst, rec = load(split, sid)
    counts = Counter(dict.fromkeys(REASONS, 0))
    deltas = []
    for p, mask in zip(paths, inst['masks']):
        d, hist = section(p, mask)
        counts.update(hist)
        deltas.append(d)
    variants = {k: apply(paths, deltas, *GROUPS[k]) for k in groups}
    prep = time.monotonic()-t
    image, gt, gm = exp.assets('BOOK', sid)
    assert image.shape == (256, 256)
    fg = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
    diag = dict(mask_image=c.iou(fg, c.masks_union(inst['masks'])),
                ref_image=c.iou(fg, c.masks_union([c.raster(p) for p in gt])),
                ink_px=int(fg.sum()), points=sum(counts.values()), prep_s=prep, **counts)
    rows = {}
    for k, pred in variants.items():
        t = time.monotonic()
        m = c.score_character(image, gt, gm, pred, states, inst)
        duration = time.monotonic()-t
        if k == 'A':
            assert all(np.array_equal(a,b) for a,b in zip(paths, pred))
            diffs = []
            for key, value in m.items():
                ref = rec['metrics'][key]
                if value != ref:
                    diffs.append(abs(value-ref))
            diag['baseline_max_error'] = max(diffs, default=0.)
            assert diag['baseline_max_error'] <= 1e-5
        if k == 'B':
            for key in ('aiou', 'ldtw_px', 'aligned_xy_mae_px'):
                assert m[key] == rows['A'][key]
        changed = np.concatenate([p != q for p,q in zip(paths,pred)]) if paths else np.zeros((0,3),bool)
        rows[k] = dict(sample_id=sid, split=split, group=k, score_s=duration,
                       changed=int(changed.any(1).sum()), **diag, **m)
    return rows


def worker(sid):
    path = out/split/(c.digest(sid)+'.json')
    for attempt in range(2):
        try:
            if path.exists():
                cached = c.read_json(path)
                assert cached['identity'] == identity and list(cached['rows']) == list(groups)
                return cached['rows']
            rows = score(split, sid, groups)
            c.write_json(path, dict(identity=identity, rows=rows))
            return rows
        except Exception:
            print(sid, attempt, traceback.format_exc(), flush=True)
            if attempt:
                raise


def select(means):
    a = means['A']
    ok = [k for k, m in means.items() if m[0]>a[0] and m[1]>a[1]
          and m[2]>=a[2]-.002 and m[3]<=a[3]*1.01]
    return max(ok, key=lambda k: (means[k][1], means[k][0]), default=None)


def run():
    global exp, split, out, identity, groups
    if not __debug__:
        raise RuntimeError('Validation requires assertions')
    out = Path(sys.argv[1])
    split = sys.argv[2]
    assert split in ('val','test')
    exp = Experiment(RUN, gpu=False)
    domain = exp.cfg['domains']['BOOK']
    manifests = RUN/'manifests/BOOK'
    val = c.read_json(manifests/'val100.json')['ids']
    lists = [c.read_json(manifests/f'seed_{s}.json')['ids'] for s in domain['test_manifest_sha256']]
    test = set().union(*lists)
    assert len(val)==len(set(val))==100 and set(val)==set(domain['val_ids'])
    assert len(lists)==5 and all(len(x)==len(set(x))==100 for x in lists)
    assert len(test)==483 and test==set(domain['test_ids']) and not test.intersection(val)
    for part, ids in [('val',val), ('test',test)]:
        for sid in ids:
            assert exp.stage_path(part,'BOOK','TRANSFER',sid).with_suffix('.npz').is_file()
            assert exp.e2_path(part,'BOOK','TRANSFER','TRANSFER',sid).is_file()
    protocol = dict(source=exp.identity, script=old.sha256_file(Path(__file__)), groups=GROUPS,
                    runtime=exp.cfg['runtime_versions'], val_sha256=domain['val_manifest_sha256'],
                    test_sha256=domain['test_manifest_sha256'], split_sha256=domain['split_sha256'],
                    weights={k:exp.cfg['weights']['TRANSFER'][k]['sha256'] for k in ('stroke','point')},
                    gate='Image>0 AIoU>0 Ord>=-0.002 LDTW<=+1%; maximize AIoU then Image',
                    step_px=.5, radius_px=32, width_gate=[.5,1.5], bootstrap=2000, seed=20261214)
    identity = c.digest(protocol)
    if (out/'protocol.json').exists():
        assert c.digest(c.read_json(out/'protocol.json')) == identity
    else:
        c.write_json(out/'protocol.json', protocol)
    groups = 'ABCD'
    ids = val
    if split=='test':
        frozen = c.read_json(out/'frozen_config.json')
        assert frozen['identity']==identity and frozen['selected'] in ('B','C','D')
        groups = 'A'+frozen['selected']
        ids = sorted(test)
    n = min(8, int(os.environ.get('SLURM_CPUS_PER_TASK',1)),len(os.sched_getaffinity(0)))
    (out/split).mkdir(exist_ok=True)
    t = time.monotonic()
    with get_context('fork').Pool(n) as pool:
        rows = []
        if split=='val':
            rows = pool.map(worker, ids[:10], chunksize=1)
            elapsed = time.monotonic()-t
            print('smoke seconds',elapsed,'remaining estimate val/test',elapsed*1.5*9,elapsed*1.5*48.3)
            ids = ids[10:]
        for row in pool.imap(worker, ids, chunksize=1):
            rows.append(row)
            if len(rows)%20==0:
                print(split, len(rows), time.monotonic()-t)
    means = {k:[c.mean_defined([r[k][key] for r in rows]) for key in KEYS] for k in groups}
    print(split, means, 'seconds',time.monotonic()-t)
    c.write_csv(out/f'{split}.csv',[x for r in rows for x in r.values()])
    if split=='val':
        chosen = select(means)
        c.write_json(out/'frozen_config.json',dict(identity=identity, selected=chosen, means=means,
                     keys=KEYS, params=GROUPS.get(chosen), rule=protocol['gate'],
                     val_sha256=protocol['val_sha256'],test_sha256=protocol['test_sha256']))
        print('selected',chosen)


if __name__ == '__main__':
    run()
