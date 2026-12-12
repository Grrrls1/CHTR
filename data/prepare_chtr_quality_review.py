"""Freeze split-preserving random review candidates and optionally export CVAT packages."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lmdb
from data.cvat_annotations import require, sha
from data.cvat_selection import SCHEMA, rank_candidates, write_plan, export_all_batches
from models.datasets.dataset_split import validate_split


def prepare(lmdb_dir, split_file, subset, count, seed=20261212, batch_images=50):
    require(subset in ('train', 'val', 'test'), 'Explicit original subset required')
    require(type(count) is int and count > 0 and type(batch_images) is int and batch_images > 0,
            'count and batch-images must be positive')
    split_data = Path(split_file).read_bytes()
    split = json.loads(split_data)
    rows = []
    with lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False) as env:
        with env.begin() as txn:
            ids = json.loads(txn.get(b'__ids__'))
            ready = txn.get(b'__ids_ready__')
            ready = set(json.loads(ready)) if ready else None
            for sid in ids:
                row = json.loads(txn.get(sid.encode()))
                if (sid in ready if ready is not None else bool(row.get('trajectory_key'))):
                    rows.append(row)
    # Validates the entire source fingerprint, ID partition and duplicate groups.
    validate_split(split, rows)
    allowed = set(split[subset + '_ids'])
    pool = sorted((r for r in rows if r['sample_id'] in allowed), key=lambda r: r['sample_id'])
    require(count <= len(pool), 'Requested count exceeds original subset ready pool')
    drawn = random.Random(seed).sample(pool, count)
    # Ranking affects display order within the fixed random draw only, never inclusion.
    candidates, characters = rank_candidates(drawn, per_character=count)
    batches = []
    for start in range(0, len(candidates), batch_images):
        group = candidates[start:start + batch_images]
        batches.append(dict(index=len(batches) + 1, sample_ids=[r['sample_id'] for r in group],
                            characters=sorted({r['character'] for r in group})))
    return dict(schema=SCHEMA, source_lmdb=str(Path(lmdb_dir).resolve()),
                split=dict(file=str(Path(split_file).resolve()), sha256=sha(split_data), subset=subset),
                policy=dict(selection='uniform_image_sample_without_replacement', seed=seed,
                            algorithm='python.random.Random.sample; sorted ready IDs',
                            pool_ids_sha256=sha(json.dumps([r['sample_id'] for r in pool]).encode()),
                            per_character=None, mask_preference=.95, batch_images=batch_images,
                            pending='excluded', ranking=['random_inclusion', 'quality_display_order_within_draw'],
                            human_review_performed=False, threshold_drops_characters=False),
                summary=dict(source_records=len(ids), source_ready=len(rows), eligible_samples=len(pool),
                             selected_samples=count, selected_characters=len(characters),
                             target_characters=len({r['character'] for r in pool}),
                             coverage_complete=len(characters) == len({r['character'] for r in pool}),
                             batches=len(batches), original_split=subset,
                             scope='random ready-image candidate pool; not human-verified; no resplitting'),
                characters=characters, candidates=candidates, batches=batches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lmdb', required=True)
    p.add_argument('--split-file', required=True)
    p.add_argument('--subset', required=True, choices=['train', 'val', 'test'])
    p.add_argument('--count', required=True, type=int)
    p.add_argument('--seed', type=int, default=20261212)
    p.add_argument('--batch-images', type=int, default=50)
    p.add_argument('--output', required=True, help='New selection directory')
    p.add_argument('--export-root', help='Optional new package root for existing uploader or quality UI')
    a = p.parse_args()
    plan = prepare(a.lmdb, a.split_file, a.subset, a.count, a.seed, a.batch_images)
    write_plan(a.output, plan)
    if a.export_root:
        export_all_batches(a.lmdb, Path(a.output) / 'selection.json', a.export_root)
    print(json.dumps(plan['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
