"""Read-only, self-contained inspection of CHTR per-point diameters.

The PNGs use the same rasterizer and 2x supersampling as the CVAT importer.
No JavaScript renderer substitutes for the dataset renderer.
"""
import base64
import json
from pathlib import Path

import numpy as np

from data.cvat_annotations import (
    SCHEMA, checked_asset, convert_image, decode_image, decode_masks, new_directory,
    png_bytes, read_arrays, read_xml, require, sha, type_names, write_json,
)
from reproduction.pipeline.common import iou, render, states, validate_points


def image_uri(image):
    return 'data:image/png;base64,' + base64.b64encode(png_bytes(image)).decode('ascii')


def comparison(mask, rendered):
    """Gray = agreement; red = excess render; blue = uncovered mask."""
    ink = rendered >= 128
    result = np.full((*mask.shape, 3), 255, np.uint8)
    result[mask & ink] = (120, 120, 120)
    result[ink & ~mask] = (238, 79, 67)  # RGB, PNG encoder expects BGR below
    result[mask & ~ink] = (47, 112, 219)
    return result[:, :, ::-1]


def panels(mask, rendered):
    return dict(mask=image_uri(np.where(mask, 0, 255).astype(np.uint8)),
                rendered=image_uri(255 - rendered), difference=image_uri(comparison(mask, rendered)))


def describe_sample(item, image_data, arrays, masks, names, changes):
    points, offsets = arrays['points'], arrays['stroke_offsets']
    validate_points(points, offsets)
    require(len(masks) == len(offsets) - 1 == len(changes), 'Stroke/mask/change count mismatch')
    strokes = []
    for k, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        path = points[a:b]
        local_offsets = np.array([0, len(path)], np.int64)
        rendered = render(states(path, local_offsets), local_offsets, supersample=2)
        xy = np.rint(path[:, :2]).astype(int)
        outside = ~masks[k, xy[:, 1], xy[:, 0]]
        change = changes[k]
        strokes.append(dict(order=k + 1, uid=change['stroke_uid'],
            type=names[int(arrays['stroke_types'][k])],
            points=path[:, :3].tolist(), point_offset=int(a),
            width_origin=change['width_origin'],
            start_width_overridden=change.get('start_width_overridden', False),
            mask_changed=change.get('mask_changed', False),
            trajectory_changed=change.get('trajectory_changed', False),
            stats=dict(min=float(path[:, 2].min()), median=float(np.median(path[:, 2])),
                       max=float(path[:, 2].max()), outside_points=int(outside.sum()),
                       iou=iou(rendered >= 128, masks[k])),
            **panels(masks[k], rendered)))
    # A max of per-stroke supersampled/downsampled PNGs can differ at boundaries
    # from a union before downsampling. Render the whole sample independently.
    rendered = render(points, offsets, supersample=2)
    mask = masks.any(0)
    return dict(sample_id=item['sample_id'], character=item['metadata']['character'],
                original=image_uri(decode_image(image_data)), strokes=strokes,
                whole=dict(iou=iou(rendered >= 128, mask), **panels(mask, rendered)))


def annotation_nodes(root, items):
    nodes = {}
    for node in root:
        require(node.tag in ('version', 'meta', 'image'), 'Unexpected CVAT XML element: ' + node.tag)
        if node.tag != 'image':
            continue
        name = node.get('name', '')
        if name.startswith('images/'):
            name = name[len('images/'):]
        require(name in items and name not in nodes, 'Unknown/duplicate image name: ' + name)
        nodes[name] = node
    require(set(nodes) == set(items), 'Annotations must cover exactly the exported images')
    return nodes


def build_width_review(package, output=None, annotations=None, widths='auto', sample_ids=None):
    package = Path(package).resolve()
    output = Path(output).resolve() if output else package / 'width_review'
    require(widths in ('auto', 'preserve', 'estimate'), 'Unknown width policy')
    require(annotations is not None or widths == 'auto', '--widths requires --annotations; source view always uses exact LMDB widths')
    sidecar_data = (package / 'chtr_sidecar.json').read_bytes()
    sidecar = json.loads(sidecar_data)
    require(sidecar.get('schema') == SCHEMA, 'Unsupported sidecar schema')
    items = {s['image_name']: s for s in sidecar['samples']}
    require(items and len(items) == len(sidecar['samples']), 'Empty/duplicate sidecar images')
    names = type_names(sidecar['stroke_type_map'])
    available = {s['sample_id'] for s in items.values()}
    selected = list(sample_ids) if sample_ids else [s['sample_id'] for s in items.values()]
    require(selected and len(selected) == len(set(selected)) and set(selected) <= available,
            'Select unique sample IDs present in this package')
    nodes, annotation_hash = None, None
    if annotations is not None:
        root, xml_data = read_xml(annotations)
        nodes, annotation_hash = annotation_nodes(root, items), sha(xml_data)
    payload = dict(schema='chtr-width-review-v1',
                   mode='import_preview' if nodes is not None else 'source',
                   width_policy=widths if nodes is not None else 'source_preserved',
                   annotation_sha256=annotation_hash, sidecar_sha256=sha(sidecar_data),
                   human_review_performed=False, samples=[])
    candidates = {c['sample_id']: c for c in sidecar.get('selection', {}).get('candidates', [])}
    with new_directory(output) as out:
        for item in items.values():
            if item['sample_id'] not in selected:
                continue
            if nodes is None:
                image = checked_asset(package, item, 'image_key')
                arrays = read_arrays(checked_asset(package, item, 'trajectory_key'))
                masks = decode_masks(checked_asset(package, item, 'masks_key'), len(arrays['stroke_types']))
                require(len(item['stroke_uids']) == len(masks), 'Source UID count mismatch')
                changes = [dict(stroke_uid=uid, width_origin='source_preserved') for uid in item['stroke_uids']]
            else:
                image, trajectory, mask_data, _, changes, _ = convert_image(
                    nodes[item['image_name']], item, package, names, widths)
                arrays = read_arrays(trajectory)
                masks = decode_masks(mask_data, len(arrays['stroke_types']))
            sample = describe_sample(item, image, arrays, masks, names, changes)
            sample['candidate'] = candidates.get(item['sample_id'])
            payload['samples'].append(sample)
        template = Path(__file__).with_name('cvat_width_review.html').read_text(encoding='utf-8')
        # Script data must not terminate the enclosing script element, even when
        # metadata contains HTML. All visible metadata is inserted as text.
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
        require(template.count('__REVIEW_DATA__') == 1, 'Invalid review template')
        (out / 'index.html').write_text(template.replace('__REVIEW_DATA__', data), encoding='utf-8')
        report = dict(schema=payload['schema'], mode=payload['mode'], width_policy=payload['width_policy'],
                      annotation_sha256=annotation_hash, sidecar_sha256=payload['sidecar_sha256'],
                      samples=len(payload['samples']), strokes=sum(len(s['strokes']) for s in payload['samples']),
                      points=sum(len(t['points']) for s in payload['samples'] for t in s['strokes']),
                      human_review_performed=False, output=str(output),
                      sample_ids=[s['sample_id'] for s in payload['samples']])
        write_json(out / 'report.json', report)
    # Refresh only our generated candidate page, adding links to the new viewer.
    if output.parent == package and (package / 'candidates.html').exists() and sidecar.get('selection'):
        from data.cvat_selection import write_candidate_preview
        write_candidate_preview(package, sidecar['selection'], width_review=output.name + '/index.html')
    return report
