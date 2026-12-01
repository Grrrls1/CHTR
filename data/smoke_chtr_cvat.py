"""One real image: lossless roundtrip, simulated edits, model-reader validation.

This is an offline integration check, NOT a CVAT-server test or human review.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import lmdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_annotations import (decode_image, decode_masks, decode_rle, encode_rle,
                                   export_package, import_package, new_directory, path_xy, read_arrays, write_json)


def load_sample(path, sid):
    with lmdb.open(str(path), readonly=True, lock=False) as env:
        with env.begin() as txn:
            row = json.loads(txn.get(sid.encode()))
            image = decode_image(txn.get(row['image_key'].encode()))
            arrays = read_arrays(txn.get(row['trajectory_key'].encode()))
            masks = decode_masks(txn.get(row['masks_key'].encode()), row['stroke_count'])
    return row, image, arrays, masks


def set_attribute(shape, name, value):
    shape.find("attribute[@name='%s']" % name).text = str(value)


def simulated_edits(package, destination):
    tree = ET.parse(str(Path(package) / 'annotations.xml'))
    image = tree.getroot().find('image')
    masks, paths = image.findall('mask'), image.findall('polyline') + image.findall('points')
    if len(masks) < 4:
        raise ValueError('Smoke sample needs at least four strokes')
    # Move stroke one and its path one pixel horizontally; this is deliberately
    # synthetic, not a claim that moving this real glyph improves its labels.
    mask = decode_rle(masks[0])
    first_uid = masks[0].find("attribute[@name='stroke_uid']").text
    path = next(p for p in paths if p.find("attribute[@name='stroke_uid']").text == first_uid)
    xy = path_xy(path)
    dx = 1 if not mask[:, -1].any() and xy[:, 0].max() < 254 else -1
    if dx == -1 and (mask[:, 0].any() or xy[:, 0].min() < 1):
        raise ValueError('Smoke stroke must have space for a one-pixel shift')
    shifted = np.zeros_like(mask)
    if dx == 1:
        shifted[:, 1:] = mask[:, :-1]
    else:
        shifted[:, :-1] = mask[:, 1:]
    masks[0].attrib.update(encode_rle(shifted))
    xy[:, 0] += dx
    path.set('points', ';'.join('%.2f,%.2f' % tuple(p) for p in xy))
    set_attribute(masks[1], 'stroke_order', 3)
    set_attribute(masks[2], 'stroke_order', 2)
    fourth_uid = masks[3].find("attribute[@name='stroke_uid']").text
    fourth = next(p for p in paths if p.find("attribute[@name='stroke_uid']").text == fourth_uid)
    set_attribute(fourth, 'reverse_direction', 'true')
    # Reverse XML object order too: import must follow attributes, never XML order.
    children = list(image)
    for shape in children:
        image.remove(shape)
    image.extend(reversed(children))
    tree.write(str(destination), encoding='utf-8', xml_declaration=True)
    return dict(first_stroke_shift_x=dx, swapped_orders=[2, 3], reversed_order=4,
                xml_object_order_reversed=True, simulated=True)


def overlay(image, arrays, masks, trajectories=False):
    colors = [(50, 70, 230), (40, 170, 40), (230, 130, 20), (170, 40, 180), (10, 170, 210)]
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for k, (a, b) in enumerate(zip(arrays['stroke_offsets'][:-1], arrays['stroke_offsets'][1:])):
        color = colors[k % len(colors)]
        if not trajectories:
            m = masks[k]
            canvas[m] = np.rint(canvas[m] * .45 + np.asarray(color) * .55).astype(np.uint8)
        xy = arrays['points'][a:b, :2]
        if trajectories and len(xy) > 1:
            cv2.polylines(canvas, [np.rint(xy).astype(np.int32)], False, color, 1, cv2.LINE_AA)
        start = tuple(np.rint(xy[0]).astype(int))
        cv2.circle(canvas, start, 3, color, -1)
        cv2.putText(canvas, str(k + 1), (start[0] + 4, start[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    return canvas


def smoke(lmdb_dir, output, sid):
    from models.datasets.lmdb_dataset import CHTRModelDataset, collate_strokes

    with new_directory(output) as out:
        export_package(lmdb_dir, out / 'package', [sid])
        import_package(out / 'package', out / 'package' / 'dataset.zip', out / 'roundtrip', widths='preserve')
        base_row, image, base, base_masks = load_sample(lmdb_dir, sid)
        row, same_image, same, same_masks = load_sample(out / 'roundtrip', sid)
        np.testing.assert_array_equal(image, same_image)
        np.testing.assert_array_equal(base_masks, same_masks)
        assert set(base) == set(same)
        for key in base:
            np.testing.assert_array_equal(base[key], same[key])
        edits = simulated_edits(out / 'package', out / 'simulated_edits.xml')
        imported = import_package(out / 'package', out / 'simulated_edits.xml', out / 'edited')
        edited_row, edited_image, edited, edited_masks = load_sample(out / 'edited', sid)
        np.testing.assert_array_equal(image, edited_image)
        assert not edited_row['human_review_performed'] and not edited_row['manual_review']
        assert edited_row['review_status'] == 'imported_unreviewed'
        np.testing.assert_array_equal(edited['stroke_types'][1:3], base['stroke_types'][[2, 1]])
        np.testing.assert_array_equal(edited_masks[1], base_masks[2])
        np.testing.assert_array_equal(edited_masks[2], base_masks[1])
        a, b = base['stroke_offsets'][3:5]
        c, d = edited['stroke_offsets'][3:5]
        np.testing.assert_array_equal(edited['points'][c:d, :3], base['points'][a:b, :3][::-1])
        end = edited['stroke_offsets'][1]
        np.testing.assert_allclose(edited['points'][:end, 0],
                                   np.round(base['points'][:end, 0], 2) + edits['first_stroke_shift_x'], rtol=0, atol=.0001)
        expected = np.zeros_like(base_masks[0])
        if edits['first_stroke_shift_x'] == 1:
            expected[:, 1:] = base_masks[0, :, :-1]
        else:
            expected[:, :-1] = base_masks[0, :, 1:]
        np.testing.assert_array_equal(edited_masks[0], expected)
        assert imported['samples'][0]['changes'][0]['width_origin'] == 'mask_distance_estimate'
        validations = {}
        for folder in ('roundtrip', 'edited'):
            ds = CHTRModelDataset(out / folder)
            try:
                sample = ds[0]  # includes strict states, offsets, masks, metadata validation
                batch = collate_strokes([sample])
                validations[folder] = dict(images=list(batch['images'].shape), points=list(batch['points'].shape),
                                            strokes=int(batch['valid_stroke'].sum()), valid_points=int(batch['valid_point'].sum()))
            finally:
                ds.close()
        # A second cycle must not apply reversal again or lose newly estimated widths.
        export_package(out / 'edited', out / 'reexport', [sid])
        import_package(out / 'reexport', out / 'reexport' / 'annotations.xml', out / 'second_roundtrip', widths='preserve')
        _, _, second, second_masks = load_sample(out / 'second_roundtrip', sid)
        for key in edited:
            np.testing.assert_array_equal(edited[key], second[key])
        np.testing.assert_array_equal(edited_masks, second_masks)
        panels = [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), overlay(image, base, base_masks),
                  overlay(image, edited, edited_masks), overlay(image, edited, edited_masks, True)]
        titles = ['Input', 'Original labels', 'SIMULATED edits', 'Edited paths / starts']
        bordered = []
        for title, panel in zip(titles, panels):
            panel = cv2.copyMakeBorder(panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(panel, title, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
            bordered.append(panel)
        cv2.imwrite(str(out / 'preview.png'), np.concatenate(bordered, axis=1))
        (out / 'preview.html').write_text('<!doctype html><meta charset="utf-8"><title>CHTR CVAT offline smoke</title>'
            '<h1>永：CVAT 本地往返测试</h1><p>程序模拟修改，不代表人工校正或质量提升；尚未连接 CVAT 服务。</p>'
            '<img src="preview.png" style="max-width:100%"><p>第二、三笔交换笔顺；第一笔平移一像素；第四笔反向。</p>', encoding='utf-8')
        report = dict(passed=True, test_kind='offline_roundtrip_with_simulated_edits', cvat_server_tested=False,
                      human_review_performed=False, sample_id=sid, character=base_row['character'],
                      strokes=base_row['stroke_count'], points=len(base['points']),
                      unchanged_roundtrip_exact=True, second_roundtrip_exact=True,
                      edits=edits, model_reader=validations,
                      source_asset_sha256=json.loads((out / 'package' / 'chtr_sidecar.json').read_text())['samples'][0]['sha256'])
        write_json(out / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmdb', required=True)
    parser.add_argument('--sample-id', default='ccd_u06C38_15577')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(smoke(args.lmdb, args.output, args.sample_id), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
