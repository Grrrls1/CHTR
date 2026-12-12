"""Deterministic, coverage-preserving candidate selection for CVAT correction."""
import csv
import html
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import lmdb

from data.cvat_annotations import export_package, metadata_sha256, new_directory, require, sha, write_json

SCHEMA = 'chtr-cvat-selection-v1'
METRICS = ('mask_cleanup_whole', 'trajectory_stroke_min', 'trajectory_whole')


def score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and 0 <= value <= 1 else None


def rank_candidates(rows, per_character=3, mask_preference=.95):
    require(isinstance(per_character, int) and not isinstance(per_character, bool) and per_character > 0,
            'per_character must be a positive integer')
    require(score(mask_preference) is not None, 'mask_preference must be finite and in [0,1]')
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        sid, char = row['sample_id'], row['character']
        require(sid not in seen, 'Duplicate candidate ID: ' + sid)
        seen.add(sid)
        require(isinstance(char, str) and char.strip(), sid + ': missing character')
        require(row.get('trajectory_key') and row.get('masks_key') and row.get('image_key'), sid + ': requires image/masks/trajectory')
        metrics = {key: score((row.get('stage_iou') or {}).get(key)) for key in METRICS}
        missing = [key for key in METRICS if metrics[key] is None]
        mask_ok = metrics['mask_cleanup_whole'] is not None and metrics['mask_cleanup_whole'] >= mask_preference
        reasons = ['missing_metric:' + key for key in missing]
        if not mask_ok:
            reasons.append('mask_below_preference')
        candidate = dict(sample_id=sid, character=char, metrics=metrics, mask_preferred=mask_ok,
                         review_priority='high' if reasons else 'normal', review_reasons=reasons,
                         source_row_sha256=metadata_sha256(row), stroke_count=row['stroke_count'])
        groups[char].append(candidate)

    def ordering(candidate):
        metrics = candidate['metrics']
        # Prefer complete scores, then the soft mask threshold. No row is discarded.
        return (any(metrics[key] is None for key in METRICS), not candidate['mask_preferred'],
                -(metrics['trajectory_stroke_min'] if metrics['trajectory_stroke_min'] is not None else -1),
                -(metrics['trajectory_whole'] if metrics['trajectory_whole'] is not None else -1),
                -(metrics['mask_cleanup_whole'] if metrics['mask_cleanup_whole'] is not None else -1), candidate['sample_id'])

    selected, characters = [], []
    for char in sorted(groups):
        ordered = sorted(groups[char], key=ordering)
        chosen = ordered[:per_character]
        for rank, candidate in enumerate(chosen, 1):
            candidate['rank'] = rank
        selected.extend(chosen)
        characters.append(dict(character=char, available=len(ordered), selected=len(chosen),
                               sample_ids=[r['sample_id'] for r in chosen],
                               best_sample_id=chosen[0]['sample_id'],
                               needs_extra_review=all(c['review_priority'] == 'high' for c in ordered)))
    require(groups and {r['character'] for r in selected} == set(groups), 'Selection lost character coverage')
    return selected, characters


def build_plan(lmdb_dir, per_character=3, mask_preference=.95, batch_characters=25, split_file=None):
    require(isinstance(batch_characters, int) and batch_characters > 0, 'batch_characters must be positive')
    with lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False) as env:
        with env.begin() as txn:
            all_ids = json.loads(txn.get(b'__ids__'))
            ready_data = txn.get(b'__ids_ready__')
            ready_ids = set(json.loads(ready_data)) if ready_data else None
            rows, all_characters, pending_characters = [], set(), set()
            for sid in all_ids:
                row = json.loads(txn.get(sid.encode()))
                all_characters.add(row['character'])
                is_ready = sid in ready_ids if ready_ids is not None else bool(row.get('trajectory_key'))
                if is_ready:
                    require(row.get('trajectory_key'), sid + ': ready record missing trajectory key')
                    rows.append(row)
                else:
                    pending_characters.add(row['character'])
    ready_characters = {r['character'] for r in rows}
    split_info = None
    source_ready = len(rows)
    if split_file:
        from models.datasets.dataset_split import validate_split
        data = Path(split_file).read_bytes()
        split = json.loads(data)
        validate_split(split, rows)
        training_ids = set(split['train_ids'])
        rows = [row for row in rows if row['sample_id'] in training_ids]
        split_info = dict(file=str(Path(split_file).resolve()), sha256=sha(data), subset='train')
    eligible_characters = {r['character'] for r in rows}
    missing = sorted(ready_characters - eligible_characters)
    require(not missing, 'Training split cannot cover every ready character: ' + ','.join(missing))
    selected, characters = rank_candidates(rows, per_character, mask_preference)
    batches = []
    for start in range(0, len(characters), batch_characters):
        group = characters[start:start + batch_characters]
        batches.append(dict(index=len(batches) + 1, characters=[r['character'] for r in group],
                            sample_ids=[sid for r in group for sid in r['sample_ids']]))
    summary = dict(source_records=len(all_ids), source_ready=source_ready, excluded_pending=len(all_ids) - source_ready,
                   all_characters=len(all_characters), target_characters=len(ready_characters),
                   excluded_pending_only_characters=sorted(all_characters - ready_characters),
                   eligible_samples=len(rows), selected_samples=len(selected), selected_characters=len(characters),
                   coverage_complete={r['character'] for r in selected} == ready_characters,
                   characters_with_fewer_candidates=sum(c['selected'] < per_character for c in characters),
                   high_priority_characters=sum(c['needs_extra_review'] for c in characters),
                   candidates_per_character=dict(sorted(Counter(c['selected'] for c in characters).items())),
                   batches=len(batches))
    return dict(schema=SCHEMA, source_lmdb=str(Path(lmdb_dir).resolve()), split=split_info,
                policy=dict(per_character=per_character, mask_preference=mask_preference,
                            batch_characters=batch_characters, pending='excluded',
                            ranking=['complete_metrics_first', 'mask_at_or_above_preference_first',
                                     'trajectory_stroke_min_desc', 'trajectory_whole_desc',
                                     'mask_cleanup_whole_desc', 'sample_id_asc'],
                            threshold_drops_characters=False, human_review_performed=False),
                summary=summary, characters=characters, candidates=selected, batches=batches)


def write_plan(output, plan):
    with new_directory(output) as out:
        write_json(out / 'selection.json', plan)
        write_json(out / 'summary.json', plan['summary'])
        fields = ['character', 'rank', 'sample_id', *METRICS, 'review_priority', 'review_reasons', 'batch']
        membership = {sid: b['index'] for b in plan['batches'] for sid in b['sample_ids']}
        with (out / 'candidates.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for candidate in plan['candidates']:
                writer.writerow(dict(character=candidate['character'], rank=candidate['rank'],
                    sample_id=candidate['sample_id'], **candidate['metrics'],
                    review_priority=candidate['review_priority'], review_reasons=';'.join(candidate['review_reasons']),
                    batch=membership[candidate['sample_id']]))
        (out / 'best_candidate_ids.txt').write_text(''.join(c['best_sample_id'] + '\n' for c in plan['characters']), encoding='utf-8')


def load_batch(selection_file, batch_index):
    data = Path(selection_file).read_bytes()
    plan = json.loads(data)
    return batch_selection(plan, batch_index, sha(data))


def batch_selection(plan, batch_index, plan_sha256):
    require(plan.get('schema') == SCHEMA, 'Unsupported selection schema')
    require(isinstance(batch_index, int) and 1 <= batch_index <= len(plan['batches']), 'Batch index outside plan')
    batch = plan['batches'][batch_index - 1]
    ids = batch['sample_ids']
    require(ids and len(ids) == len(set(ids)), 'Invalid batch IDs')
    lookup = {r['sample_id']: r for r in plan['candidates']}
    candidates = [lookup[sid] for sid in ids]
    require({r['character'] for r in candidates} == set(batch['characters']), 'Batch character mismatch')
    return dict(schema=SCHEMA, source_lmdb=plan['source_lmdb'], plan_sha256=plan_sha256,
                policy=plan['policy'], split=plan['split'], batch_index=batch_index,
                sample_ids=ids, characters=batch['characters'], candidates=candidates)


def export_all_batches(lmdb_dir, selection_file, output):
    data = Path(selection_file).read_bytes()
    plan = json.loads(data)
    require(plan.get('schema') == SCHEMA, 'Unsupported selection schema')
    expected = [r['sample_id'] for r in plan['candidates']]
    assigned = [sid for b in plan['batches'] for sid in b['sample_ids']]
    require(len(assigned) == len(set(assigned)) and set(assigned) == set(expected), 'Batches must partition selected candidates')
    exported, links = [], []
    with new_directory(output) as out:
        for index in range(1, len(plan['batches']) + 1):
            batch = batch_selection(plan, index, sha(data))
            folder = 'batch%03d' % index
            export_package(lmdb_dir, out / folder, batch['sample_ids'], selection=batch)
            write_candidate_preview(out / folder, batch)
            exported.append(dict(index=index, directory=folder, characters=len(batch['characters']), samples=len(batch['sample_ids'])))
            links.append('<li><a href="%s/candidates.html">%s</a>：%d 字，%d 张候选</li>' %
                         (folder, folder, len(batch['characters']), len(batch['sample_ids'])))
            if index == 1 or index % 10 == 0 or index == len(plan['batches']):
                print('Exported batch %d/%d' % (index, len(plan['batches'])), file=sys.stderr, flush=True)
        summary = dict(schema=SCHEMA, plan_sha256=sha(data), batches=len(exported),
                       selected_characters=plan['summary']['selected_characters'],
                       exported_samples=sum(b['samples'] for b in exported),
                       coverage_complete=plan['summary']['coverage_complete'], batch_details=exported)
        write_json(out / 'export_summary.json', summary)
        (out / 'labels.json').write_bytes((out / 'batch001' / 'labels.json').read_bytes())
        description = ('按原划分随机抽取的核验候选，尚未人工验收；没有按分数过滤。'
                       if plan['policy'].get('selection') == 'uniform_image_sample_without_replacement'
                       else '每字最多三张，自动排名不等于人工验收。')
        (out / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CHTR 分批候选集</title>'
            '<h1>CHTR 分批候选集</h1><p>' + description + ' 缺完整轨迹的样本已排除。</p><ul>'
            + ''.join(links) + '</ul>', encoding='utf-8')
    return {k: v for k, v in summary.items() if k != 'batch_details'}


def write_candidate_preview(package, selection, width_review=None):
    package = Path(package)
    if width_review is None and (package / 'width_review' / 'index.html').is_file():
        width_review = 'width_review/index.html'
    groups = defaultdict(list)
    for row in selection['candidates']:
        groups[row['character']].append(row)
    sections = []
    for char, rows in groups.items():
        figures = []
        for row in rows:
            metrics = row['metrics']
            values = ' / '.join('缺失' if metrics[k] is None else '%.4f' % metrics[k] for k in METRICS)
            review_link = ('<br><a href="%s#sid=%s">查看逐点宽度与渲染</a>' %
                           (html.escape(width_review, quote=True), html.escape(row['sample_id'], quote=True))) if width_review else ''
            figures.append('<figure><img src="images/%s.png"><figcaption>候选 %d · %s<br>mask / 最差笔 / 整字：%s<br>%s%s</figcaption></figure>' %
                           (html.escape(row['sample_id'], quote=True), row['rank'], html.escape(row['sample_id']), values,
                            '重点复核' if row['review_priority'] == 'high' else '常规复核', review_link))
        sections.append('<section><h2>%s</h2><div class="row">%s</div></section>' % (html.escape(char), ''.join(figures)))
    (package / 'candidates.html').write_text('<!doctype html><meta charset="utf-8"><title>CHTR 候选比较</title>'
        '<style>body{font-family:sans-serif;margin:24px}.row{display:flex;flex-wrap:wrap}figure{margin:8px;width:280px}'
        'img{width:256px;height:256px;border:1px solid #ddd}figcaption{font-size:13px;line-height:1.7}section{border-bottom:1px solid #ddd}</style>'
        '<h1>逐字候选比较</h1><p>候选尚未人工确认。排名只用于显示，不代表核验结果；逐笔通过可独立保留。</p>'
        + ''.join(sections), encoding='utf-8')
