"""Local, read-only package viewer with transactional per-stroke quality decisions."""
import argparse
import csv
import json
import secrets
import sqlite3
import sys
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_annotations import (SCHEMA, checked_asset, decode_masks, new_directory,
                                   read_arrays, require, sha, write_json)
from data.cvat_width_review import describe_sample

PROTOCOL = 'chtr-quality-review-v1'
SCOPES = {'mask': ['mask'], 'mask_path': ['mask', 'path', 'direction', 'endpoints']}
STATUSES = ('pending', 'accepted', 'rejected', 'uncertain')
TAGS = ('local_missing', 'whole_missing', 'extra_stroke', 'wrong_assignment',
        'wrong_order', 'path_error', 'direction_uncertain', 'other')


def now():
    return datetime.now(timezone.utc).isoformat()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def index_packages(root, split_file):
    root = Path(root).resolve()
    files = [root / 'chtr_sidecar.json'] if (root / 'chtr_sidecar.json').exists() else sorted(root.glob('batch*/chtr_sidecar.json'))
    require(files, 'No CVAT packages found; use a single package or batch root')
    split_data = Path(split_file).read_bytes()
    split = json.loads(split_data)
    require(split.get('schema') == 'chtr-character-split-v1', 'Unsupported original split')
    membership = {}
    for name in ('train', 'val', 'test'):
        ids = split[name + '_ids']
        require(len(ids) == len(set(ids)) and not set(ids) & set(membership), 'Duplicate/overlapping split IDs')
        membership.update({sid: name for sid in ids})
    for group in split.get('groups', []):
        require(len({membership.get(sid, 'unknown') for sid in group}) == 1, 'Duplicate group crosses splits')
    samples, identity, seen = [], [], set()
    for p in files:
        raw = p.read_bytes()
        sidecar = json.loads(raw)
        require(sidecar.get('schema') == SCHEMA, 'Unsupported sidecar')
        rel = p.parent.relative_to(root).as_posix()
        identity.append([rel, sha(raw)])
        selection = sidecar.get('selection', {})
        selected_split = selection.get('split') or {}
        if selected_split:
            require(selected_split['sha256'] == sha(split_data), 'Package selection uses a different original split')
        for item in sidecar['samples']:
            sid = item['sample_id']
            require(sid not in seen, 'Duplicate sample ID across packages: ' + sid)
            seen.add(sid)
            require(item['stroke_uids'] and len(set(item['stroke_uids'])) == len(item['stroke_uids']), 'Invalid stroke UIDs')
            original_split = membership.get(sid, 'unknown')
            require(not selected_split or original_split == selected_split['subset'], 'Selection/subset mismatch')
            samples.append(dict(package=p.parent, package_rel=rel, item=item,
                                sidecar_sha256=sha(raw), original_split=original_split))
    fingerprint = sha(dumps(dict(packages=identity, split_sha256=sha(split_data))).encode())
    return samples, fingerprint, sha(split_data)


class ReviewStore:
    def __init__(self, root, output, split_file, reviewer, scope='mask_path'):
        require(scope in SCOPES and reviewer.strip(), 'Explicit reviewer and valid scope required')
        self.root, self.output = Path(root).resolve(), Path(output).resolve()
        require(self.output != self.root and self.root not in self.output.parents,
                'Results must be outside the source package root')
        self.samples, fingerprint, split_sha = index_packages(root, split_file)
        self.split_file = Path(split_file)
        # Reject a results directory inside any package, including indirect placement.
        require(all(s['package'] not in self.output.parents for s in self.samples), 'Output inside package')
        self.meta = dict(protocol=PROTOCOL, fingerprint=fingerprint, split_sha256=split_sha,
                         reviewer=reviewer, review_scope=SCOPES[scope], widths_verified=False)
        self.output.mkdir(parents=True, exist_ok=True)
        self.db = self.output / 'reviews.sqlite3'
        self.by_id = {s['item']['sample_id']: s for s in self.samples}
        with self.connect() as c:
            c.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS subjects (
                    id INTEGER PRIMARY KEY, sample_id TEXT, character TEXT, original_split TEXT,
                    package_rel TEXT, kind TEXT, stroke_uid TEXT, stroke_index INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending', revision INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT, note TEXT NOT NULL DEFAULT '', error_tags TEXT NOT NULL DEFAULT '[]');
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, payload TEXT NOT NULL, timestamp TEXT NOT NULL,
                    response TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS subject_status ON subjects(status, id);
                CREATE INDEX IF NOT EXISTS subject_sample ON subjects(sample_id);
            ''')
            old = c.execute('SELECT value FROM metadata WHERE key=?', ('identity',)).fetchone()
            if old:
                require(json.loads(old[0]) == self.meta, 'Dataset/split/reviewer/scope changed; use a new output directory')
            else:
                c.execute('INSERT INTO metadata VALUES (?,?)', ('identity', dumps(self.meta)))
                for s in self.samples:
                    item = s['item']
                    for k, uid in enumerate(item['stroke_uids']):
                        c.execute('INSERT INTO subjects(sample_id,character,original_split,package_rel,kind,stroke_uid,stroke_index) VALUES (?,?,?,?,?,?,?)',
                                  (item['sample_id'], item['metadata']['character'], s['original_split'], s['package_rel'], 'stroke', uid, k))
                    c.execute('INSERT INTO subjects(sample_id,character,original_split,package_rel,kind,stroke_uid,stroke_index) VALUES (?,?,?,?,?,?,?)',
                              (item['sample_id'], item['metadata']['character'], s['original_split'], s['package_rel'], 'structure', '', -1))

    @contextmanager
    def connect(self):
        c = sqlite3.connect(str(self.db), timeout=20)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA journal_mode=WAL')
        c.execute('PRAGMA synchronous=FULL')
        try:
            with c:
                yield c
        finally:
            c.close()

    def verify(self, sample_id):
        require(sha(self.split_file.read_bytes()) == self.meta['split_sha256'], 'Original split changed; review blocked')
        s = self.by_id[sample_id]
        require(sha((s['package'] / 'chtr_sidecar.json').read_bytes()) == s['sidecar_sha256'], 'Sidecar changed; review blocked')
        return [checked_asset(s['package'], s['item'], key) for key in ('image_key', 'trajectory_key', 'masks_key')]

    @lru_cache(maxsize=3)
    def visual(self, sample_id):
        s = self.by_id[sample_id]
        image, trajectory, mask_bytes = self.verify(sample_id)
        arrays = read_arrays(trajectory)
        uids = s['item']['stroke_uids']
        masks = decode_masks(mask_bytes, len(uids))
        require(len(arrays['stroke_types']) == len(uids), 'UID/trajectory/mask count mismatch')
        names = {int(t['id']): t['name_zh'] for t in json.loads((s['package'] / 'chtr_sidecar.json').read_text())['stroke_type_map']['types']}
        return describe_sample(s['item'], image, arrays, masks, names,
                               [dict(stroke_uid=uid, width_origin='source_preserved') for uid in uids])

    def first(self, mode='pending', after=0):
        require(mode in ('pending', 'uncertain', 'all'), 'Invalid filter')
        clause = '' if mode == 'all' else ' AND status=?'
        args = [] if mode == 'all' else [mode]
        with self.connect() as c:
            row = c.execute('SELECT id FROM subjects WHERE id>?' + clause + ' ORDER BY id LIMIT 1', [after] + args).fetchone()
            if row is None and after:
                row = c.execute('SELECT id FROM subjects WHERE id>0' + clause + ' ORDER BY id LIMIT 1', args).fetchone()
            return row[0] if row else None

    def subject(self, subject_id):
        with self.connect() as c:
            row = c.execute('SELECT * FROM subjects WHERE id=?', (subject_id,)).fetchone()
            require(row is not None, 'Unknown subject')
            row = dict(row)
            previous = c.execute('SELECT max(id) FROM subjects WHERE id<?', (subject_id,)).fetchone()[0]
            following = c.execute('SELECT min(id) FROM subjects WHERE id>?', (subject_id,)).fetchone()[0]
        self.verify(row['sample_id'])
        return dict(subject=row, visual=self.visual(row['sample_id']), meta=self.meta,
                    previous_id=previous, following_id=following)

    def progress(self):
        with self.connect() as c:
            counts = {status: 0 for status in STATUSES}
            counts.update(dict(c.execute('SELECT status,count(*) FROM subjects GROUP BY status')))
        return dict(counts=counts, total=sum(counts.values()), meta=self.meta)

    def decide(self, payload):
        require(set(payload) <= {'id', 'revision', 'status', 'event_id', 'note', 'error_tags'}, 'Unknown decision fields')
        require(type(payload.get('id')) is int and type(payload.get('revision')) is int, 'Integer identity/revision required')
        require(payload.get('status') in STATUSES[1:], 'Only explicit accepted/rejected/uncertain decisions')
        require(isinstance(payload.get('event_id'), str) and 8 <= len(payload['event_id']) <= 100, 'Unique request ID required')
        require(isinstance(payload.get('note', ''), str) and len(payload.get('note', '')) <= 2000, 'Note too long')
        tags = payload.get('error_tags', [])
        require(isinstance(tags, list) and all(t in TAGS for t in tags), 'Invalid error tags')
        data = dumps(payload)
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            prior = c.execute('SELECT * FROM events WHERE event_id=?', (payload['event_id'],)).fetchone()
            if prior:
                require(prior['payload'] == data, 'Request ID reused with different content')
                return json.loads(prior['response'])
            row = c.execute('SELECT * FROM subjects WHERE id=?', (payload['id'],)).fetchone()
            require(row is not None and row['revision'] == payload['revision'], 'Revision conflict; reload before deciding')
            self.verify(row['sample_id'])
            stamp = now()
            revision = row['revision'] + 1
            c.execute('UPDATE subjects SET status=?,revision=?,timestamp=?,note=?,error_tags=? WHERE id=?',
                      (payload['status'], revision, stamp, payload.get('note', ''), dumps(tags), payload['id']))
            result = dict(saved=True, id=row['id'], revision=revision, timestamp=stamp)
            c.execute('INSERT INTO events VALUES (?,?,?,?)', (payload['event_id'], data, stamp, dumps(result)))
            return result

    def export(self):
        # Pin one database snapshot; later writers cannot make the CSV/backup disagree.
        target = self.output / 'exports' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
        target.parent.mkdir(exist_ok=True)
        with new_directory(target) as out:
            with self.connect() as source, closing(sqlite3.connect(str(out / 'reviews.sqlite3'))) as backup:
                source.backup(backup)
                backup.row_factory = sqlite3.Row
                subjects = [dict(r) for r in backup.execute('SELECT * FROM subjects ORDER BY id')]
                events = [dict(r) for r in backup.execute('SELECT * FROM events ORDER BY rowid')]
            for sid in {r['sample_id'] for r in subjects if r['status'] != 'pending'}:
                self.verify(sid)
            self.write_export(out, subjects, events)
            write_json(out / 'manifest.json', dict(files={p.name: sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}))
        return str(target)

    def write_export(self, out, subjects, events):
        characters = self.character_rows(subjects)
        strokes = []
        for r in subjects:
            if r['kind'] != 'stroke':
                continue
            s = self.by_id[r['sample_id']]
            strokes.append(dict(r, **self.meta, sidecar_sha256=s['sidecar_sha256'],
                                source_asset_hashes=s['item']['sha256']))
        for name, records in [('stroke_reviews', strokes), ('character_reviews', characters)]:
            (out / (name + '.jsonl')).write_text(''.join(dumps(r) + '\n' for r in records), encoding='utf-8')
            if records:
                with (out / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(records[0]))
                    w.writeheader()
                    w.writerows({k: dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in records)
        (out / 'events.jsonl').write_text(''.join(dumps(r) + '\n' for r in events), encoding='utf-8')
        groups = {}
        for r in strokes:
            key = r['original_split']
            groups.setdefault(key, Counter())[r['status']] += 1
        write_json(out / 'summary.json', dict(**self.meta, exported_at=now(),
                   subjects=len(subjects), strokes=len(strokes), characters=len(characters),
                   stroke_counts={k: sum(r['status'] == k for r in strokes) for k in STATUSES},
                   character_counts={k: sum(r['status'] == k for r in characters) for k in STATUSES},
                   by_original_split={k: {status: v[status] for status in STATUSES} for k, v in groups.items()},
                   human_review_complete=all(r['review_complete'] for r in characters)))

    def character_rows(self, rows):
        grouped = {}
        for r in rows:
            grouped.setdefault(r['sample_id'], []).append(r)
        out = []
        for sid, local in grouped.items():
            s = self.by_id[sid]
            statuses = [r['status'] for r in local]
            counts = Counter(r['status'] for r in local if r['kind'] == 'stroke')
            out.append(dict(sample_id=sid, character=s['item']['metadata']['character'],
                            original_split=s['original_split'],
                            structure_status=next(r['status'] for r in local if r['kind'] == 'structure'),
                            status=next((k for k in ('rejected', 'pending', 'uncertain') if k in statuses), 'accepted'),
                            review_complete='pending' not in statuses,
                            stroke_counts={k: counts[k] for k in STATUSES},
                            sidecar_sha256=s['sidecar_sha256'], source_asset_hashes=s['item']['sha256'], **self.meta))
        return out


def serve(store, host, port):
    token = secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, status=200, content_type='application/json; charset=utf-8'):
            body = data.encode('utf-8') if isinstance(data, str) else dumps(data).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                args = parse_qs(url.query)
                if url.path == '/':
                    self.send(Path(__file__).with_suffix('.html').read_text().replace('__TOKEN__', token),
                              content_type='text/html; charset=utf-8')
                elif url.path == '/api/state':
                    self.send(dict(store.progress(), current=store.first(args.get('filter', ['pending'])[0], int(args.get('after', ['0'])[0]))))
                elif url.path == '/api/subject':
                    self.send(store.subject(int(args['id'][0])))
                else:
                    self.send(dict(error='Not found'), 404)
            except Exception as e:
                self.send(dict(error=str(e)), 400)

        def do_POST(self):
            try:
                require(self.headers.get('X-Review-Token') == token, 'Invalid request token')
                origin = self.headers.get('Origin')
                require(not origin or origin == 'http://' + self.headers.get('Host', ''), 'Cross-origin request blocked')
                length = int(self.headers.get('Content-Length', '0'))
                require(0 < length <= 8192, 'Invalid request length')
                payload = json.loads(self.rfile.read(length))
                if self.path == '/api/decision':
                    self.send(store.decide(payload))
                elif self.path == '/api/export':
                    self.send(dict(output=store.export()))
                else:
                    self.send(dict(error='Not found'), 404)
            except Exception as e:
                self.send(dict(error=str(e)), 409 if 'conflict' in str(e).lower() else 400)

    server = ThreadingHTTPServer((host, port), Handler)
    print('Review URL: http://%s:%d\nResults: %s\nCtrl+C stops; repeat command to resume.' % (host, server.server_port, store.output), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--split-file', required=True)
    p.add_argument('--reviewer', required=True)
    p.add_argument('--scope', choices=sorted(SCOPES), default='mask_path')
    p.add_argument('--host', choices=['127.0.0.1'], default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--export-only', action='store_true')
    a = p.parse_args()
    s = ReviewStore(a.root, a.output, a.split_file, a.reviewer, a.scope)
    if a.export_only:
        print(s.export())
    else:
        serve(s, a.host, a.port)


if __name__ == '__main__':
    main()
