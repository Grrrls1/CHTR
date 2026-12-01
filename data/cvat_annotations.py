"""Lossless CHTR sidecars and editable CVAT 1.1 masks / directed paths.

No CVAT server or torch dependency. Images always use the normalized canvas.
"""
import copy
import hashlib
import io
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import lmdb
import numpy as np

from reproduction.pipeline.common import iou, render, states, validate_points

SCHEMA = 'chtr-cvat-v1'
REVIEW_FIELDS = ('masks', 'order', 'types', 'trajectories', 'widths')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def metadata_sha256(row):
    return sha(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


@contextmanager
def new_directory(output):
    output = Path(output).resolve()
    require(not output.exists(), 'Refusing to overwrite: ' + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=str(output.parent)) as tmp:
        yield Path(tmp)
        require(not output.exists(), 'Output appeared during processing: ' + str(output))
        os.rename(tmp, output)


def png_bytes(image):
    ok, encoded = cv2.imencode('.png', image)
    require(ok, 'PNG encoding failed')
    return encoded.tobytes()


def decode_image(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    require(image is not None and image.shape == (256, 256), 'Expected normalized 256x256 image')
    return image


def npz_bytes(**arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def read_arrays(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return {k: arrays[k].copy() for k in arrays.files}


def decode_masks(data, count):
    arrays = read_arrays(data)
    require(set(arrays) == {'stroke%03d.png' % i for i in range(count)}, 'Mask count/name mismatch')
    return np.stack([decode_image(arrays['stroke%03d.png' % i].tobytes()) < 128 for i in range(count)])


def encode_masks(masks):
    return npz_bytes(**{'stroke%03d.png' % i: np.frombuffer(png_bytes(np.where(m, 0, 255).astype(np.uint8)), np.uint8)
                        for i, m in enumerate(masks)})


def encode_rle(mask):
    """CVAT uses row-major, background-first runs over an inclusive crop."""
    mask = np.asarray(mask, dtype=bool)
    require(mask.shape == (256, 256) and mask.any(), 'Empty or invalid stroke mask')
    ys, xs = np.where(mask)
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    flat = mask[top:bottom + 1, left:right + 1].ravel().astype(np.uint8)
    boundaries = np.r_[0, np.flatnonzero(np.diff(flat)) + 1, len(flat)]
    runs = np.diff(boundaries).tolist()
    if flat[0]:
        runs.insert(0, 0)
    return dict(rle=', '.join(map(str, runs)), left=str(left), top=str(top),
                width=str(right - left + 1), height=str(bottom - top + 1))


def decode_rle(shape):
    x, y, w, h = (int(shape.get(k, '-1')) for k in ('left', 'top', 'width', 'height'))
    require(w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= 256 and y + h <= 256, 'Mask crop outside canvas')
    runs = [int(s.strip()) for s in shape.get('rle', '').split(',')]
    require(all(n >= 0 for n in runs) and sum(runs) == w * h, 'Invalid CVAT mask RLE')
    flat = np.repeat(np.arange(len(runs)) % 2, runs).astype(bool)
    result = np.zeros((256, 256), dtype=bool)
    result[y:y + h, x:x + w] = flat.reshape(h, w)
    require(result.any(), 'Empty stroke mask')
    return result


def type_names(mapping):
    names = {int(t['id']): t['name_zh'] for t in mapping['types']}
    require(set(names) == set(range(24)), 'Expected stroke type IDs 0..23')
    return names


def labels_config(mapping):
    type_values = ['%02d_%s' % (i, n) for i, n in sorted(type_names(mapping).items())]

    def attr(name, kind, default, values=()):
        # CVAT's Raw editor requires a nonempty array even for free-text and
        # checkbox attributes: blank text uses [''], an unchecked box ['false'].
        return dict(name=name, mutable=False, input_type=kind, default_value=default,
                    values=list(values) if values else [default])

    uid = attr('stroke_uid', 'text', '')
    return [dict(name='stroke', type='mask', attributes=[uid, attr('stroke_order', 'number', '1', ['1', '64', '1']),
                 attr('stroke_type', 'select', type_values[0], type_values)]),
            dict(name='trajectory', type='any', attributes=[uid, attr('reverse_direction', 'checkbox', 'false'),
                 attr('start_width_px', 'text', '')])]


def add_attributes(element, attributes):
    for name, value in attributes.items():
        ET.SubElement(element, 'attribute', name=name).text = str(value)


def format_path_xy(xy):
    return ';'.join('%.2f,%.2f' % tuple(p) for p in xy)


def xml_root(labels):
    root = ET.Element('annotations')
    ET.SubElement(root, 'version').text = '1.1'
    task = ET.SubElement(ET.SubElement(root, 'meta'), 'task')
    ET.SubElement(task, 'id').text = '0'
    ET.SubElement(task, 'name').text = 'CHTR correction'
    ET.SubElement(task, 'size').text = '0'
    ET.SubElement(task, 'mode').text = 'annotation'
    original_size = ET.SubElement(task, 'original_size')
    ET.SubElement(original_size, 'width').text = '256'
    ET.SubElement(original_size, 'height').text = '256'
    labels_node = ET.SubElement(task, 'labels')
    for label in labels:
        node = ET.SubElement(labels_node, 'label')
        ET.SubElement(node, 'name').text = label['name']
        ET.SubElement(node, 'type').text = label['type']
        attrs = ET.SubElement(node, 'attributes')
        for attribute in label['attributes']:
            a = ET.SubElement(attrs, 'attribute')
            for key in ('name', 'mutable', 'input_type', 'default_value', 'values'):
                value = attribute[key]
                ET.SubElement(a, key).text = ('\n'.join(value) if isinstance(value, list)
                                             else str(value).lower() if isinstance(value, bool) else str(value))
    return root


def export_package(lmdb_dir, output, sample_ids=None, limit=1, selection=None):
    """Export complete ready samples; selection can record a ranked batch."""
    mapping = json.loads((Path(lmdb_dir) / 'stroke_type_map.json').read_text(encoding='utf-8'))
    names, labels = type_names(mapping), labels_config(mapping)
    root = xml_root(labels)
    with new_directory(output) as out, lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False) as env:
        sidecar = dict(schema=SCHEMA, source_lmdb=str(Path(lmdb_dir).resolve()), stroke_type_map=mapping, samples=[])
        with env.begin() as txn:
            ready_data = txn.get(b'__ids_ready__')
            all_ids = json.loads(txn.get(b'__ids__'))
            ready = (json.loads(ready_data) if ready_data else
                     [sid for sid in all_ids if json.loads(txn.get(sid.encode())).get('trajectory_key')])
            ids = list(sample_ids) if sample_ids else ready[:limit]
            require(ids and len(ids) == len(set(ids)) and set(ids) <= set(ready), 'Select unique, existing ready sample IDs')
            ranked = {r['sample_id']: r for r in selection['candidates']} if selection else {}
            for index, sid in enumerate(ids):
                require(re.fullmatch(r'[A-Za-z0-9_-]+', sid), 'Unsafe sample ID')
                row = json.loads(txn.get(sid.encode()))
                if selection:
                    require(metadata_sha256(row) == ranked[sid]['source_row_sha256'], sid + ': metadata changed since selection')
                directory = out / 'source' / sid
                directory.mkdir(parents=True)
                assets, hashes = {}, {}
                for key, filename in [('image_key', 'image.png'), ('trajectory_key', 'trajectory.npz'),
                                      ('masks_key', 'masks.npz'), ('original_image_key', 'original.bin')]:
                    data = txn.get(row[key].encode()) if row.get(key) else None
                    require(data is not None or key == 'original_image_key', sid + ': missing ' + key)
                    if data is None:
                        continue
                    path = (Path('images') / (sid + '.png') if key == 'image_key'
                            else Path('source') / sid / filename)
                    if key == 'image_key':
                        data = png_bytes(decode_image(data))
                    (out / path).parent.mkdir(parents=True, exist_ok=True)
                    (out / path).write_bytes(data)
                    assets[key] = path.as_posix()
                    hashes[key] = sha(data)
                arrays = read_arrays((out / assets['trajectory_key']).read_bytes())
                points, offsets, types = arrays['points'], arrays['stroke_offsets'], arrays['stroke_types']
                validate_points(points, offsets)
                require(len(types) == len(offsets) - 1 == row['stroke_count'], 'Source stroke count mismatch')
                require(np.array_equal(arrays['subpath_offsets'], offsets), 'One stroke must equal one continuous path')
                masks = decode_masks((out / assets['masks_key']).read_bytes(), len(types))
                image_node = ET.SubElement(root, 'image', id=str(index), name=sid + '.png', width='256', height='256')
                uids = []
                for k, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
                    uid = sid + '_stroke%03d' % k
                    uids.append(uid)
                    mask = ET.SubElement(image_node, 'mask', label='stroke', source='auto', occluded='0',
                                         z_order=str(k), group_id=str(k + 1), **encode_rle(masks[k]))
                    add_attributes(mask, dict(stroke_uid=uid, stroke_order=k + 1,
                                              stroke_type='%02d_%s' % (types[k], names[int(types[k])])))
                    path = points[a:b, :2]
                    trajectory = ET.SubElement(image_node, 'polyline' if len(path) > 1 else 'points',
                                               label='trajectory', source='auto', occluded='0', z_order=str(k),
                                               group_id=str(k + 1), points=format_path_xy(path))
                    add_attributes(trajectory, dict(stroke_uid=uid, reverse_direction='false', start_width_px=''))
                sidecar['samples'].append(dict(sample_id=sid, image_name=sid + '.png', metadata=row,
                                                assets=assets, sha256=hashes, stroke_uids=uids))
        root.find('meta/task/size').text = str(len(ids))
        write_json(out / 'chtr_sidecar.json', sidecar)
        write_json(out / 'labels.json', labels)
        if selection is not None:
            require(set(selection['sample_ids']) == set(ids), 'Selection report must match package IDs')
            sidecar['selection'] = selection
            write_json(out / 'chtr_sidecar.json', sidecar)
            write_json(out / 'selection.json', selection)
        ET.ElementTree(root).write(str(out / 'annotations.xml'), encoding='utf-8', xml_declaration=True)
        with zipfile.ZipFile(str(out / 'images.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
            for item in sidecar['samples']:
                path = item['assets']['image_key']
                archive.write(str(out / path), item['image_name'])
        with zipfile.ZipFile(str(out / 'dataset.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.write(str(out / 'annotations.xml'), 'annotations.xml')
            for item in sidecar['samples']:
                path = item['assets']['image_key']
                archive.write(str(out / path), path)
    return dict(samples=len(ids), sample_ids=ids, output=str(Path(output).resolve()))


def read_xml(path):
    path = Path(path)
    if zipfile.is_zipfile(str(path)):
        with zipfile.ZipFile(str(path)) as archive:
            entries = [i for i in archive.infolist() if Path(i.filename).name == 'annotations.xml']
            require(len(entries) == 1, 'ZIP must contain exactly one annotations.xml')
            require(entries[0].file_size <= 64 * 1024 * 1024, 'Annotation XML too large')
            data = archive.read(entries[0])
    else:
        require(path.stat().st_size <= 64 * 1024 * 1024, 'Annotation XML too large')
        data = path.read_bytes()
    require(b'<!DOCTYPE' not in data.upper() and b'<!ENTITY' not in data.upper(), 'XML declarations/entities are not supported')
    root = ET.fromstring(data)
    require(root.tag == 'annotations' and root.findtext('version') == '1.1', 'Expected CVAT for images 1.1')
    require(not root.findall('track'), 'Video tracks are not supported')
    return root, data


def checked_asset(package, item, key):
    relative = Path(item['assets'][key])
    package = Path(package).resolve()
    path = (package / relative).resolve()
    require(package in path.parents and not relative.is_absolute(), 'Unsafe sidecar asset path')
    data = path.read_bytes()
    require(sha(data) == item['sha256'][key], 'Source asset hash mismatch: ' + str(relative))
    return data


def shape_attributes(shape, allowed):
    attrs = {}
    require(float(shape.get('rotation', '0')) == 0, 'Rotated shapes must be converted to canvas coordinates')
    for attr in shape:
        require(attr.tag == 'attribute' and attr.get('name') in allowed, 'Unexpected shape attribute')
        require(attr.get('name') not in attrs, 'Duplicate shape attribute')
        attrs[attr.get('name')] = attr.text or ''
    require(attrs.get('stroke_uid', '').strip(), 'Each mask/path requires a nonempty stroke_uid')
    return attrs


def path_xy(shape):
    points = np.asarray([[float(x) for x in p.split(',')] for p in shape.get('points', '').split(';')], dtype=np.float32)
    require(points.ndim == 2 and points.shape[1] == 2 and len(points) > 0, 'Invalid trajectory XY')
    require(np.isfinite(points).all() and ((points >= 0) & (points <= 255)).all(), 'Trajectory outside canvas')
    require((shape.tag == 'points' and len(points) == 1) or (shape.tag == 'polyline' and len(points) >= 2), 'Invalid trajectory shape type/count')
    return points


def estimate_widths(mask, xy):
    # Distance transform is a geometric estimate, not recovered pen pressure.
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    widths = 2 * cv2.remap(distance, xy[:, 0].reshape(-1, 1), xy[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
    return np.maximum(widths, 1).astype(np.float32)


def convert_image(node, item, package, names, widths_mode):
    sid = item['sample_id']
    require(node.get('width') == '256' and node.get('height') == '256', sid + ': wrong canvas')
    image_data = checked_asset(package, item, 'image_key')
    image = decode_image(image_data)
    arrays = read_arrays(checked_asset(package, item, 'trajectory_key'))
    old_points, old_offsets = arrays['points'], arrays['stroke_offsets']
    validate_points(old_points, old_offsets)
    old_masks = decode_masks(checked_asset(package, item, 'masks_key'), len(old_offsets) - 1)
    originals = {uid: (old_points[a:b, :3], old_masks[k], k) for k, (uid, a, b) in
                 enumerate(zip(item['stroke_uids'], old_offsets[:-1], old_offsets[1:]))}
    masks, paths = {}, {}
    allowed_types = {'%02d_%s' % (i, name): i for i, name in names.items()}
    for shape in node:
        if shape.tag == 'mask' and shape.get('label') == 'stroke':
            attrs = shape_attributes(shape, {'stroke_uid', 'stroke_order', 'stroke_type'})
            uid = attrs['stroke_uid']
            require(uid not in masks, sid + ': duplicate mask stroke_uid')
            require(attrs.get('stroke_type') in allowed_types, sid + ': invalid stroke_type')
            masks[uid] = (decode_rle(shape), int(attrs['stroke_order']), allowed_types[attrs['stroke_type']])
        elif shape.tag in ('polyline', 'points') and shape.get('label') == 'trajectory':
            attrs = shape_attributes(shape, {'stroke_uid', 'reverse_direction', 'start_width_px'})
            uid = attrs['stroke_uid']
            require(uid not in paths, sid + ': duplicate trajectory stroke_uid')
            require(attrs.get('reverse_direction', 'false') in ('true', 'false'), 'reverse_direction must be true/false')
            paths[uid] = (path_xy(shape), attrs)
        else:
            raise ValueError(sid + ': unsupported shape/label: ' + shape.tag + '/' + str(shape.get('label')))
    require(0 < len(masks) <= 64 and set(masks) == set(paths), sid + ': every stroke needs exactly one mask and one trajectory')
    require(sorted(m[1] for m in masks.values()) == list(range(1, len(masks) + 1)), sid + ': stroke_order must be unique, contiguous 1..K')
    new_paths, new_masks, new_types, changes = [], [], [], []
    for uid in sorted(masks, key=lambda u: masks[u][1]):
        mask, order, label = masks[uid]
        xy, attrs = paths[uid]
        original = originals.get(uid)
        same_mask = original is not None and np.array_equal(mask, original[1])
        # Match the actual XML serializer. np.round(float32, 2) can differ by
        # 0.01 at decimal half boundaries (e.g. 78.015), so it is not equivalent.
        source_xml_xy = (np.asarray([[float(v) for v in p.split(',')]
                                    for p in format_path_xy(original[0][:, :2]).split(';')], dtype=np.float32)
                         if original is not None else None)
        same_xy = original is not None and np.array_equal(xy, source_xml_xy)
        if same_xy:
            xy = original[0][:, :2].copy()  # restore precision lost in CVAT XML's 2-decimal coordinates
        reverse = attrs.get('reverse_direction', 'false') == 'true'
        if widths_mode == 'preserve':
            require(same_mask and same_xy, sid + ': edited mask/path requires --widths auto (or estimate)')
        preserve = widths_mode != 'estimate' and same_mask and same_xy
        widths = original[0][:, 2].copy() if preserve else estimate_widths(mask, xy)
        if reverse:
            xy, widths = xy[::-1].copy(), widths[::-1].copy()
        if attrs.get('start_width_px', '').strip():
            width = float(attrs['start_width_px'])
            require(np.isfinite(width) and width > 0, 'start_width_px must be finite and positive')
            widths[0] = width
        path = np.zeros((len(xy), 6), dtype=np.float32)
        path[:, :2], path[:, 2] = xy, widths
        new_paths.append(path)
        new_masks.append(mask)
        new_types.append(label)
        changes.append(dict(stroke_uid=uid, stroke_order=order, mask_changed=not same_mask,
                            trajectory_changed=not same_xy or reverse, reversed=reverse,
                            order_changed=original is None or order != original[2] + 1,
                            type_changed=original is None or label != int(arrays['stroke_types'][original[2]]),
                            width_origin='source_preserved' if preserve else 'mask_distance_estimate',
                            start_width_overridden=bool(attrs.get('start_width_px', '').strip())))
    offsets = np.r_[0, np.cumsum([len(p) for p in new_paths])].astype(np.int64)
    points = states(np.concatenate(new_paths), offsets)
    validate_points(points, offsets)
    arrays.update(points=points, stroke_offsets=offsets, subpath_offsets=offsets.copy(),
                  stroke_types=np.asarray(new_types, dtype=np.int64), image_size=np.asarray(256))
    masks = np.stack(new_masks)
    # Recompute geometry metrics; source scores must not masquerade as corrected-data scores.
    stroke_ious = [iou(render(states(points[a:b], np.array([0, b - a])), np.array([0, b - a]), supersample=2) >= 128, m)
                   for a, b, m in zip(offsets[:-1], offsets[1:], masks)]
    stage_iou = dict(mask_cleanup_whole=iou(masks.any(0), image < 128),
                     trajectory_whole=iou(render(points, offsets, supersample=2) >= 128, image < 128),
                     trajectory_stroke_min=min(stroke_ious), trajectory_stroke_mean=float(np.mean(stroke_ious)),
                     trajectory_stroke_median=float(np.median(stroke_ious)), trajectory_stroke_max=max(stroke_ious))
    return image_data, npz_bytes(**arrays), encode_masks(masks), stage_iou, changes, stroke_ious


def import_package(package, annotations, output, widths='auto', reviewer=None, reviewed_fields=()):
    require(widths in ('auto', 'preserve', 'estimate'), 'Unknown width policy')
    fields = sorted(set(reviewed_fields))
    require(set(fields) <= set(REVIEW_FIELDS), 'Unknown review fields')
    require(not fields or (reviewer and reviewer.strip()), '--reviewed-fields requires --reviewer')
    package = Path(package).resolve()
    sidecar_data = (package / 'chtr_sidecar.json').read_bytes()
    sidecar = json.loads(sidecar_data)
    require(sidecar.get('schema') == SCHEMA, 'Unsupported sidecar schema')
    names = type_names(sidecar['stroke_type_map'])
    root, xml_data = read_xml(annotations)
    items = {s['image_name']: s for s in sidecar['samples']}
    require(len(items) == len(sidecar['samples']), 'Duplicate sidecar image names')
    nodes = {}
    for node in root:
        require(node.tag in ('version', 'meta', 'image'), 'Unexpected CVAT XML element: ' + node.tag)
        if node.tag != 'image':
            continue
        # CVAT exports sometimes prefix uploaded archive paths with images/.
        name = node.get('name', '')
        if name.startswith('images/'):
            name = name[len('images/'):]
        require(name in items and name not in nodes, 'Unknown/duplicate image name: ' + name)
        nodes[name] = node
    require(set(nodes) == set(items), 'Annotations must cover exactly the exported images; missing images are not silently dropped')
    report = dict(schema=SCHEMA, annotation_sha256=sha(xml_data), sidecar_sha256=sha(sidecar_data),
                  imported_at=datetime.now(timezone.utc).isoformat(), reviewer=reviewer,
                  reviewed_fields=fields, width_policy=widths, samples=[])
    candidate_lookup = {}
    if sidecar.get('selection'):
        report['selection'] = sidecar['selection']
        candidate_lookup = {r['sample_id']: r for r in sidecar['selection']['candidates']}
    with new_directory(output) as out:
        write_json(out / 'stroke_type_map.json', sidecar['stroke_type_map'])
        env = lmdb.open(str(out), map_size=2 ** 30)
        try:
            with env.begin(write=True) as txn:
                ids, rows = [], []
                for name, item in items.items():
                    sid = item['sample_id']
                    require(re.fullmatch(r'[A-Za-z0-9_-]+', sid) and sid not in ids, 'Invalid/duplicate sidecar sample ID')
                    image, trajectory, masks, scores, changes, stroke_ious = convert_image(nodes[name], item, package, names, widths)
                    arrays = read_arrays(trajectory)
                    offsets, types = arrays['stroke_offsets'], arrays['stroke_types'].tolist()
                    row = copy.deepcopy(item['metadata'])
                    for key in list(row):
                        if key.endswith('_path') or key.endswith('_sha256'):
                            row.pop(key)
                    fully_reviewed = set(fields) == set(REVIEW_FIELDS)
                    row.update(lmdb_key=sid, image_key=sid + '/image', trajectory_key=sid + '/trajectory', masks_key=sid + '/masks',
                               original_image_key=None, stroke_count=len(types), stroke_types=types,
                               stroke_type_names=[names[t] for t in types], stage_iou=scores,
                               image_sha256=sha(image), trajectory_sha256=sha(trajectory), masks_sha256=sha(masks),
                               manual_review=fully_reviewed, human_review_performed=bool(fields),
                               review_status='human_reviewed' if fully_reviewed else 'partially_reviewed' if fields else 'imported_unreviewed',
                               build_status='trajectory_ready', dataset_inclusion='cvat_import', training_eligible=True,
                               quality=dict(score_name='stage_iou.trajectory_whole', score=scores['trajectory_whole'], threshold=0.87,
                                            passed=scores['trajectory_whole'] >= 0.87,
                                            all_strokes_passed=min(stroke_ious) >= 0.87, filter_in_dataloader=False),
                               quality_notes='Geometric IoUs recomputed at 2x supersampling; review status is explicit, never inferred from edits.')
                    row['stroke_map'] = [dict(stroke_index=k, stroke_id=c['stroke_uid'], stroke_label=t,
                        stroke_type_name=names[t], point_range=[int(offsets[k]), int(offsets[k + 1])],
                        stroke_iou=stroke_ious[k], stroke_quality_passed=stroke_ious[k] >= 0.87,
                        width_origin=c['width_origin']) for k, (t, c) in enumerate(zip(types, changes))]
                    row['annotation_provenance'] = dict(source_metadata=item['metadata'], source_lmdb=sidecar['source_lmdb'],
                        annotation_sha256=report['annotation_sha256'], sidecar_sha256=report['sidecar_sha256'],
                        imported_at=report['imported_at'], reviewer=reviewer, reviewed_fields=fields, stroke_changes=changes,
                        removed_stroke_uids=sorted(set(item['stroke_uids']) - {c['stroke_uid'] for c in changes}))
                    if sid in candidate_lookup:
                        row['annotation_provenance']['candidate_selection'] = candidate_lookup[sid]
                    for key, data in [('image_key', image), ('trajectory_key', trajectory), ('masks_key', masks)]:
                        txn.put(row[key].encode(), data)
                    if 'original_image_key' in item['assets']:
                        original = checked_asset(package, item, 'original_image_key')
                        row['original_image_key'] = sid + '/original'
                        row['original_image_sha256'] = sha(original)
                        txn.put(row['original_image_key'].encode(), original)
                    txn.put(sid.encode(), json.dumps(row, ensure_ascii=False, allow_nan=False).encode())
                    ids.append(sid)
                    rows.append(row)
                    report['samples'].append(dict(sample_id=sid, character=row['character'], stroke_count=len(types),
                        points=len(arrays['points']), changes=changes, stage_iou=scores, review_status=row['review_status']))
                meta = dict(schema='chtr-lmdb-v1', count=len(ids), ready=len(ids), pending=0,
                            include_masks=True, include_original=any(r['original_image_key'] for r in rows),
                            source='cvat_import')
                for key, value in [('__ids__', ids), ('__ids_ready__', ids), ('__meta__', meta)]:
                    txn.put(key.encode(), json.dumps(value, ensure_ascii=False).encode())
            env.sync()
        finally:
            env.close()
        write_json(out / 'summary.json', dict(meta, samples=len(ids), training_count=len(ids)))
        write_json(out / 'complete.json', dict(schema='chtr-lmdb-v1', complete=True, samples=len(ids)))
        write_json(out / 'import_report.json', report)
        (out / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows), encoding='utf-8')
    return report
