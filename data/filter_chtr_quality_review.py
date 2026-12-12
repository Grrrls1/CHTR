"""Build split-preserving accepted stroke/character manifests from an immutable review export."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_annotations import new_directory, require, sha, write_json


def build(export, split_file, output, required_scope=('mask', 'path', 'direction', 'endpoints')):
    root = Path(export)
    manifest = json.loads((root / 'manifest.json').read_text())
    for name in ('summary.json', 'stroke_reviews.jsonl', 'character_reviews.jsonl', 'events.jsonl'):
        require(name in manifest['files'] and sha((root / name).read_bytes()) == manifest['files'][name],
                'Review export changed: ' + name)
    summary = json.loads((root / 'summary.json').read_text())
    data = Path(split_file).read_bytes()
    require(summary['split_sha256'] == sha(data), 'Original split changed')
    split = json.loads(data)
    membership = {}
    for name in ('train', 'val', 'test'):
        ids = split[name + '_ids']
        require(len(ids) == len(set(ids)) and not set(ids) & set(membership), 'Overlapping original splits')
        membership.update({sid: name for sid in ids})
    for group in split.get('groups', []):
        require(len({membership.get(sid, 'unknown') for sid in group}) == 1, 'Duplicate group crosses splits')
    strokes = [json.loads(line) for line in (root / 'stroke_reviews.jsonl').read_text().splitlines()]
    characters = [json.loads(line) for line in (root / 'character_reviews.jsonl').read_text().splitlines()]
    for row in strokes + characters:
        require(row['fingerprint'] == summary['fingerprint'], 'Export dataset identity mismatch')
        require(row['original_split'] == membership.get(row['sample_id'], 'unknown'), 'Sample moved between splits')
    require(len({(r['sample_id'], r['stroke_uid']) for r in strokes}) == len(strokes), 'Duplicate stroke records')
    require(len({r['sample_id'] for r in characters}) == len(characters), 'Duplicate character records')
    accepted = [r for r in strokes if r['status'] == 'accepted' and set(required_scope) <= set(r['review_scope'])]
    # Recompute all-pass conditions; never trust a character accepted flag alone.
    grouped = {}
    for r in strokes:
        grouped.setdefault(r['sample_id'], []).append(r)
    complete = [r for r in characters if r['status'] == 'accepted' and r['review_complete']
                and r['structure_status'] == 'accepted' and grouped.get(r['sample_id'])
                and all(s['status'] == 'accepted' and set(required_scope) <= set(s['review_scope'])
                        for s in grouped[r['sample_id']])]
    with new_directory(output) as out:
        report = dict(protocol='chtr-quality-filter-v1', review_fingerprint=summary['fingerprint'],
                      split_sha256=sha(data), required_scope=list(required_scope), widths_verified=False,
                      review_export_sha256=sha((root / 'summary.json').read_bytes()), subsets={})
        for name in ('train', 'val', 'test', 'unknown'):
            rows = [r for r in accepted if r['original_split'] == name]
            chars = [r for r in complete if r['original_split'] == name]
            (out / (name + '_accepted_strokes.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
            write_json(out / (name + '_accepted_characters.json'), dict(sample_ids=[r['sample_id'] for r in chars]))
            report['subsets'][name] = dict(accepted_strokes=len(rows), accepted_characters=len(chars))
        write_json(out / 'summary.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', required=True)
    p.add_argument('--split-file', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--scope', choices=['mask', 'mask_path'], default='mask_path')
    a = p.parse_args()
    scope = ['mask'] if a.scope == 'mask' else ['mask', 'path', 'direction', 'endpoints']
    print(json.dumps(build(a.export, a.split_file, a.output, scope), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
