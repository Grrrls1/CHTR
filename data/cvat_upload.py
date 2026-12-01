"""Batch upload via CVAT REST API, with a persistent journal and no overwrite of existing work.

Only requests + the standard library are needed. Annotation XML is translated to
the documented LabeledData JSON after matching server frames by filename.
"""
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

SCHEMA = 'chtr-cvat-upload-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_state(path, state):
    path = Path(path)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=str(path.parent), delete=False) as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        tmp = stream.name
    os.replace(tmp, str(path))


@contextmanager
def state_lock(path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(path) + '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another upload is using this state file: ' + str(path))
        yield path


def discover_batches(root, pattern=r'batch[0-9]{3}'):
    root = Path(root).resolve()
    matcher = re.compile(pattern)
    config = json.loads((root / 'labels.json').read_text(encoding='utf-8'))
    # Local placeholder IDs validate every shape before creating anything remotely.
    local_labels = {}
    for index, label in enumerate(config, 1):
        local_labels[label['name']] = dict(label, id=index, attributes=[dict(a, id=i) for i, a in enumerate(label['attributes'], 1)])
    batches = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not matcher.fullmatch(folder.name):
            continue
        image_zip, annotation = folder / 'images.zip', folder / 'annotations.xml'
        require(image_zip.is_file() and annotation.is_file(), folder.name + ': missing images.zip or annotations.xml')
        require(annotation.stat().st_size <= 64 * 1024 * 1024, 'Annotation XML too large')
        xml = annotation.read_bytes()
        require(b'<!DOCTYPE' not in xml.upper() and b'<!ENTITY' not in xml.upper(), 'XML entities not supported')
        tree = ET.fromstring(xml)
        require(tree.tag == 'annotations' and tree.findtext('version') == '1.1' and not tree.findall('track'), 'Expected image XML 1.1')
        nodes = tree.findall('image')
        names = [Path(n.attrib['name']).name for n in nodes]
        require(names and len(names) == len(set(names)), folder.name + ': duplicate/empty image names')
        require(all(n.get('width') == '256' and n.get('height') == '256' for n in nodes), 'Expected 256x256 images')
        for node in nodes:
            masks = node.findall('mask')
            paths = node.findall('polyline') + node.findall('points')
            require(masks and len(masks) == len(paths) and len(node) == len(masks) + len(paths),
                    folder.name + ': every stroke requires a mask and a path; pending samples are excluded')
            mask_ids = [n.findtext("attribute[@name='stroke_uid']") for n in masks]
            path_ids = [n.findtext("attribute[@name='stroke_uid']") for n in paths]
            require(None not in mask_ids and '' not in mask_ids and len(set(mask_ids)) == len(mask_ids)
                    and sorted(mask_ids) == sorted(path_ids), folder.name + ': invalid stroke UID pairing')
        with zipfile.ZipFile(str(image_zip)) as archive:
            files = [i.filename for i in archive.infolist() if not i.is_dir()]
            require(len(files) == len(names) and set(files) == set(names), folder.name + ': XML/image archive mismatch')
        batch = dict(name=folder.name, folder=str(folder), images=len(names),
                     shapes=sum(len(n) for n in nodes), nodes=nodes,
                     signature=dict(images_sha256=file_sha(image_zip), annotations_sha256=file_sha(annotation)))
        annotation_payload(batch, dict(frames=[dict(name=name, width=256, height=256) for name in names]), local_labels)
        batches.append(batch)
    require(batches, 'No batches matched regex: ' + pattern)
    return batches


def validate_labels(expected, actual):
    lookup = {label['name']: label for label in actual}
    for label in expected:
        require(label['name'] in lookup, 'Project missing label: ' + label['name'])
        remote = lookup[label['name']]
        require(remote['type'] == label['type'], 'Project label type mismatch: ' + label['name'])
        attributes = {a['name']: a for a in remote['attributes']}
        for attr in label['attributes']:
            name = attr['name']
            require(name in attributes, 'Project missing attribute: ' + name)
            other = attributes[name]
            require(other['input_type'] == attr['input_type'] and other['mutable'] == attr['mutable'], 'Project attribute type mismatch: ' + name)
            if attr['input_type'] in ('select', 'radio'):
                require(other['values'] == attr['values'], 'Project attribute options mismatch: ' + name)
            if attr['input_type'] == 'number':
                require(list(map(float, other['values'])) == list(map(float, attr['values'])), 'Project attribute range mismatch: ' + name)
    return lookup


def annotation_payload(batch, frame_meta, labels):
    require(frame_meta.get('start_frame', 0) == 0 and frame_meta.get('frame_filter', '') in ('', 'step=1'), 'Task uses unexpected frame sampling')
    frames = frame_meta['frames']
    names = [Path(f['name']).name for f in frames]
    expected = {Path(n.attrib['name']).name for n in batch['nodes']}
    require(len(names) == len(set(names)) and set(names) == expected, 'Server frame filenames do not match ' + batch['name'])
    require(all(f['width'] == 256 and f['height'] == 256 for f in frames), 'Server frame canvas mismatch')
    frame_ids = {name: index for index, name in enumerate(names)}
    shapes = []
    for node in batch['nodes']:
        frame = frame_ids[Path(node.attrib['name']).name]
        for shape in node:
            require(shape.get('label') in labels, 'Unknown annotation label: ' + str(shape.get('label')))
            label = labels[shape.attrib['label']]
            attribute_ids = {a['name']: a['id'] for a in label['attributes']}
            attributes = []
            for attribute in shape:
                require(attribute.tag == 'attribute' and attribute.get('name') in attribute_ids, 'Unknown annotation attribute')
                attributes.append(dict(spec_id=attribute_ids[attribute.get('name')], value=attribute.text or ''))
            if shape.tag == 'mask':
                x, y, w, h = [int(shape.attrib[k]) for k in ('left', 'top', 'width', 'height')]
                runs = [int(r.strip()) for r in shape.attrib['rle'].split(',')]
                require(0 <= x < x + w <= 256 and 0 <= y < y + h <= 256 and all(r >= 0 for r in runs)
                        and sum(runs) == w * h, 'Invalid mask RLE/crop')
                points = runs + [x, y, x + w - 1, y + h - 1]
            else:
                require(shape.tag in ('polyline', 'points'), 'Unsupported annotation shape')
                pairs = [p.split(',') for p in shape.attrib['points'].split(';')]
                require(all(len(pair) == 2 for pair in pairs), 'Invalid path coordinates')
                require((shape.tag == 'polyline' and len(pairs) >= 2) or (shape.tag == 'points' and len(pairs) == 1),
                        'Expected a polyline with >=2 vertices or a single-point trajectory')
                points = [float(v) for pair in pairs for v in pair]
                require(all(math.isfinite(v) and 0 <= v <= 255 for v in points), 'Invalid/out-of-bounds path')
            shapes.append(dict(type=shape.tag, frame=frame, label_id=label['id'], group=int(shape.get('group_id', '0')),
                               source='auto', occluded=shape.get('occluded', '0') == '1',
                               z_order=int(shape.get('z_order', '0')), rotation=0, points=points, attributes=attributes))
    return dict(version=0, tags=[], shapes=shapes, tracks=[])


class CvatAPI:
    def __init__(self, host, organization=None, timeout=1800):
        parsed = urlsplit(host)
        require(parsed.scheme in ('http', 'https') and parsed.netloc and not parsed.username and not parsed.password,
                '--host must be an HTTP(S) URL without credentials')
        self.host, self.organization, self.timeout = host.rstrip('/'), organization, timeout
        self.session = requests.Session()

    def request(self, method, path, **kwargs):
        require(path.startswith('/api/'), 'Unexpected API path')
        params = dict(kwargs.pop('params', {}) or {})
        if self.organization:
            params.setdefault('org', self.organization)
        try:
            response = self.session.request(method, self.host + path, params=params, timeout=(10, 120), allow_redirects=False, **kwargs)
        except requests.RequestException:
            raise RuntimeError('CVAT connection failed for %s %s; rerun with the same state file to resume.' % (method, path)) from None
        if not 200 <= response.status_code < 300:
            detail = '' if 'auth/' in path else response.text[:400]
            raise RuntimeError('CVAT %s %s returned HTTP %d. %s' % (method, path, response.status_code, detail))
        return response.json() if response.content else {}

    def login(self, username=None, password=None, token=None):
        if token:
            self.session.headers['Authorization'] = 'Bearer ' + token
        else:
            result = self.request('POST', '/api/auth/login', json=dict(username=username, password=password))
            require(result.get('key'), 'Login response did not contain an API key')
            self.session.headers['Authorization'] = 'Token ' + result['key']
        self.request('GET', '/api/users/self')

    def pages(self, path, params=None):
        params = dict(params or {}, page_size=100)
        page = 1
        while True:
            result = self.request('GET', path, params=dict(params, page=page))
            if isinstance(result, list):
                return result
            if page == 1:
                items = []
            items.extend(result['results'])
            if not result.get('next'):
                return items
            page += 1

    def upload_images(self, task_id, path):
        with Path(path).open('rb') as stream:
            return self.request('POST', '/api/tasks/%d/data' % task_id,
                                files={'client_files[0]': (Path(path).name, stream, 'application/zip')},
                                data=dict(image_quality=100, sorting_method='lexicographical'))

    def wait(self, rq_id):
        started, last_message = time.monotonic(), 0
        while True:
            result = self.request('GET', '/api/requests/' + quote(rq_id, safe=''))
            if result['status'] == 'finished':
                return
            if result['status'] in ('failed', 'canceled'):
                raise RuntimeError('CVAT background job %s: %s' % (result['status'], result.get('message', '')))
            require(time.monotonic() - started < self.timeout, 'CVAT job wait timed out; rerun the same command to resume')
            if time.monotonic() - last_message >= 15:
                print('  CVAT processing images: ' + result['status'], flush=True)
                last_message = time.monotonic()
            time.sleep(2)


def annotations_present(data):
    return any(data.get(k) for k in ('shapes', 'tracks', 'tags', 'intervals'))


def same_annotations(expected, actual):
    if any(actual.get(k) for k in ('tracks', 'tags', 'intervals')):
        return False

    def signature(shape):
        return (shape['type'], shape['frame'], shape['label_id'], shape.get('group') or 0,
                shape.get('z_order', 0), bool(shape.get('occluded', False)),
                bool(shape.get('outside', False)), round(shape.get('rotation', 0), 4),
                tuple(round(float(v), 4) for v in shape['points']),
                tuple(sorted((a['spec_id'], str(a['value'])) for a in shape.get('attributes', []))))

    return sorted(map(signature, expected['shapes'])) == sorted(map(signature, actual.get('shapes', [])))


def upload_batches(api, root, batches, state_path, project_id=None, project_name='CHTR-manual-v1',
                   prefix='CHTR-', adopt_empty=False, log=print):
    root = Path(root).resolve()
    expected_labels = json.loads((root / 'labels.json').read_text(encoding='utf-8'))
    context = dict(host=api.host, organization=api.organization, root=str(root), prefix=prefix)
    with state_lock(state_path) as path:
        state = json.loads(path.read_text()) if path.exists() else dict(schema=SCHEMA, context=context, batches={})
        require(state.get('schema') == SCHEMA and state['context'] == context, 'State file belongs to a different server/root/prefix')
        if project_id is None and state.get('project_id'):
            project_id = state['project_id']
        if project_id is None:
            projects = [p for p in api.pages('/api/projects', dict(search=project_name)) if p['name'] == project_name]
            require(len(projects) <= 1, 'Multiple projects have this name; use --project-id')
            project = projects[0] if projects else api.request('POST', '/api/projects', json=dict(name=project_name, labels=expected_labels))
            project_id = project['id']
        else:
            api.request('GET', '/api/projects/%d' % project_id)
        require(not state.get('project_id') or state['project_id'] == project_id, 'State project ID mismatch')
        state['project_id'] = project_id
        save_state(path, state)
        labels = validate_labels(expected_labels, api.pages('/api/labels', dict(project_id=project_id)))
        tasks = defaultdict_tasks(api.pages('/api/tasks', dict(project_id=project_id)))
        for index, batch in enumerate(batches, 1):
            name = batch['name']
            entry = state['batches'].get(name)
            if entry:
                require(entry['signature'] == batch['signature'], name + ': package changed since upload; use a new task/state')
            else:
                entry = dict(signature=batch['signature'], phase='planned', task_name=prefix + name)
                state['batches'][name] = entry
                save_state(path, state)
            log('[%d/%d] %s' % (index, len(batches), name))
            task = None
            if entry.get('task_id'):
                task = api.request('GET', '/api/tasks/%d' % entry['task_id'])
                require(task.get('project_id') == project_id and task['name'] == entry['task_name'], 'Recorded task moved/renamed; inspect state before resuming')
                if entry['phase'] == 'done':
                    log('  already complete; preserving server annotations')
                    continue
            else:
                matches = tasks.get(entry['task_name'], [])
                require(len(matches) <= 1, 'Duplicate task names: ' + entry['task_name'])
                if matches:
                    task = api.request('GET', '/api/tasks/%d' % matches[0]['id'])
                    if not adopt_empty and entry['phase'] != 'creating':
                        entry.update(phase='existing_preserved', task_id=task['id'])
                        save_state(path, state)
                        log('  existing task preserved; no upload')
                        continue
                    if entry['phase'] != 'creating':
                        require(task.get('size'), 'Existing task has no initialized images; finish its image upload or use a new task prefix')
                else:
                    entry['phase'] = 'creating'
                    save_state(path, state)
                    task = api.request('POST', '/api/tasks', json=dict(name=entry['task_name'], project_id=project_id, segment_size=100))
                entry.update(task_id=task['id'], phase='task_created')
                save_state(path, state)
            task_id = task['id']
            if entry['phase'] == 'existing_preserved' and not adopt_empty:
                log('  existing task preserved; no upload')
                continue
            if not task.get('size'):
                rq_id = entry.get('rq_id')
                if entry['phase'] == 'upload_started' and not rq_id:
                    jobs = api.pages('/api/requests', dict(task_id=task_id, action='create'))
                    require(len(jobs) == 1, 'Image upload outcome uncertain; inspect this task in CVAT before resuming')
                    rq_id = jobs[0]['id']
                if not rq_id:
                    require(entry['phase'] in ('task_created', 'existing_preserved'), 'Cannot safely repeat image upload')
                    entry['phase'] = 'upload_started'
                    save_state(path, state)
                    result = api.upload_images(task_id, Path(batch['folder']) / 'images.zip')
                    rq_id = result.get('rq_id')
                    require(rq_id, 'CVAT image upload did not return rq_id')
                    entry['rq_id'] = rq_id
                    save_state(path, state)
                api.wait(rq_id)
                task = api.request('GET', '/api/tasks/%d' % task_id)
            require(task.get('size') == batch['images'], name + ': server image count mismatch')
            meta = api.request('GET', '/api/tasks/%d/data/meta' % task_id)
            payload = annotation_payload(batch, meta, labels)
            existing = api.request('GET', '/api/tasks/%d/annotations' % task_id)
            if annotations_present(existing):
                # A PUT can have succeeded before the previous process lost its response.
                # Never repeat it over nonempty annotations, including manual edits.
                entry['phase'] = ('done' if entry['phase'] == 'annotations_started' and same_annotations(payload, existing)
                                  else 'existing_preserved')
                save_state(path, state)
                log('  server annotations already present; preserved')
                continue
            entry['phase'] = 'annotations_started'
            save_state(path, state)
            api.request('PUT', '/api/tasks/%d/annotations' % task_id, json=payload)
            result = api.request('GET', '/api/tasks/%d/annotations' % task_id)
            require(len(result.get('shapes', [])) == len(payload['shapes']), 'Server annotation count mismatch; inspect task, do not overwrite')
            entry.update(phase='done', images=batch['images'], shapes=len(payload['shapes']))
            save_state(path, state)
            log('  complete: task %d, %d images, %d shapes' % (task_id, batch['images'], len(payload['shapes'])))
        phases = {b['name']: state['batches'][b['name']]['phase'] for b in batches}
        return dict(project_id=project_id, matched_batches=len(batches),
                    completed=sum(p == 'done' for p in phases.values()),
                    existing_preserved=sum(p == 'existing_preserved' for p in phases.values()), state_file=str(path))


def defaultdict_tasks(tasks):
    result = {}
    for task in tasks:
        result.setdefault(task['name'], []).append(task)
    return result
