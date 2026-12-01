"""Conversion contracts, edit handling, and rejection of incomplete annotations."""
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import lmdb
import numpy as np

from data.cvat_annotations import (REVIEW_FIELDS, decode_rle, encode_masks, encode_rle, export_package,
                                   import_package, npz_bytes, png_bytes, read_arrays, states)
from data.cvat_selection import build_plan, export_all_batches, load_batch, rank_candidates, write_plan


class CvatConversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.package = self.root / 'source', self.root / 'package'
        self.source.mkdir()
        mapping = dict(types=[dict(id=i, name_zh='类型%d' % i) for i in range(24)])
        (self.source / 'stroke_type_map.json').write_text(json.dumps(mapping))
        self.masks = np.zeros((2, 256, 256), bool)
        self.masks[0, 10:20, 10:25] = True
        self.masks[1, 15:25, 20:30] = True  # intentional overlap
        self.offsets = np.array([0, 2, 3], np.int64)
        self.points = states(np.array([[12.123456, 15, 5.25, 0, 0, 0], [23, 15, 4.75, 0, 0, 0],
                                       [25, 20, 6, 0, 0, 0]], np.float32), self.offsets)
        self.image = np.where(self.masks.any(0), 0, 255).astype(np.uint8)
        self.row = dict(sample_id='sample', character='十', stroke_count=2, image_key='sample/image',
                        masks_key='sample/masks', trajectory_key='sample/trajectory', original_image_key='sample/original',
                        stroke_types=[1, 2], stroke_type_names=['类型1', '类型2'],
                        stage_iou={'trajectory_whole': .99}, quality={'score': .99, 'passed': True},
                        image_path='/obsolete/image.png', manual_review=False,
                        stroke_map=[dict(stroke_index=i, stroke_label=i + 1, stroke_type_name='类型%d' % (i + 1),
                                         point_range=self.offsets[i:i + 2].tolist(), stroke_iou=.99) for i in range(2)])
        self.arrays = dict(points=self.points, stroke_offsets=self.offsets, subpath_offsets=self.offsets,
                           stroke_types=np.array([1, 2], np.int64), image_size=np.array(256), schema=np.array('fixture'))
        with lmdb.open(str(self.source), map_size=2 ** 24) as env:
            with env.begin(write=True) as txn:
                values = {'sample': json.dumps(self.row).encode(), '__ids__': b'["sample"]',
                          '__ids_ready__': b'["sample"]', '__meta__': b'{"pending":0}',
                          'sample/image': png_bytes(self.image), 'sample/original': png_bytes(self.image),
                          'sample/masks': encode_masks(self.masks), 'sample/trajectory': npz_bytes(**self.arrays)}
                for key, value in values.items():
                    txn.put(key.encode(), value)
        export_package(self.source, self.package, ['sample'])

    def edit(self, mutate):
        tree = ET.parse(str(self.package / 'annotations.xml'))
        mutate(tree.getroot().find('image'))
        path = self.root / 'edited.xml'
        tree.write(str(path), encoding='utf-8')
        return path

    def imported(self, annotations=None, **kwargs):
        output = self.root / 'imported'
        report = import_package(self.package, annotations or self.package / 'annotations.xml', output, **kwargs)
        with lmdb.open(str(output), readonly=True, lock=False) as env:
            with env.begin() as txn:
                row = json.loads(txn.get(b'sample'))
                arrays = read_arrays(txn.get(row['trajectory_key'].encode()))
                masks = txn.get(row['masks_key'].encode())
        return row, arrays, masks, report

    def rejected(self, mutate, match):
        annotations = self.edit(mutate)
        with self.assertRaisesRegex(ValueError, match):
            self.imported(annotations)
        self.assertFalse((self.root / 'imported').exists(), 'failed imports must not publish partial datasets')

    def test_exact_roundtrip_overlap_single_point_and_original_bytes(self):
        from data.cvat_annotations import decode_masks
        row, arrays, masks, report = self.imported(self.package / 'dataset.zip', widths='preserve')
        for key in self.arrays:
            np.testing.assert_array_equal(arrays[key], self.arrays[key])
        np.testing.assert_array_equal(decode_masks(masks, 2), self.masks)
        self.assertEqual(row['review_status'], 'imported_unreviewed')
        self.assertFalse(row['manual_review'])
        self.assertNotIn('image_path', row)
        self.assertNotEqual(row['quality']['score'], .99)
        self.assertTrue(all(c['width_origin'] == 'source_preserved' for c in report['samples'][0]['changes']))
        with lmdb.open(str(self.root / 'imported'), readonly=True, lock=False) as env:
            with env.begin() as txn:
                self.assertEqual(txn.get(b'sample/original'), png_bytes(self.image))

    def test_exported_labels_satisfy_cvat_raw_attribute_contract(self):
        labels = json.loads((self.package / 'labels.json').read_text())
        for label in labels:
            for attr in label['attributes']:
                self.assertIsInstance(attr['values'], list)
                self.assertTrue(attr['values'], attr['name'])
                self.assertTrue(all(isinstance(value, str) for value in attr['values']))
                if attr['input_type'] == 'text':
                    self.assertEqual(attr['values'], [''])
                elif attr['input_type'] == 'checkbox':
                    self.assertEqual(attr['values'], ['false'])
                    self.assertEqual(attr['default_value'], 'false')
                elif attr['input_type'] == 'number':
                    self.assertEqual(attr['values'], ['1', '64', '1'])
                else:
                    self.assertIn(attr['default_value'], attr['values'])
        root = ET.parse(str(self.package / 'annotations.xml')).getroot()
        checkbox = root.find("meta/task/labels/label/attributes/attribute[name='reverse_direction']")
        self.assertEqual(checkbox.findtext('values'), 'false')

    def test_roundtrip_preserves_float32_decimal_half_boundaries(self):
        self.arrays['points'][0, 0] = np.float32(78.015)
        self.arrays['points'][1, 1] = np.float32(183.16501)
        with lmdb.open(str(self.source), map_size=2 ** 24) as env:
            with env.begin(write=True) as txn:
                txn.put(b'sample/trajectory', npz_bytes(**self.arrays))
        target = self.root / 'rounding_package'
        export_package(self.source, target, ['sample'])
        result = import_package(target, target / 'annotations.xml', self.root / 'rounding_import', widths='preserve')
        self.assertTrue(all(not c['trajectory_changed'] for c in result['samples'][0]['changes']))
        with lmdb.open(str(self.root / 'rounding_import'), readonly=True, lock=False) as env:
            with env.begin() as txn:
                restored = read_arrays(txn.get(b'sample/trajectory'))
        np.testing.assert_array_equal(restored['points'], self.arrays['points'])

    def test_reorder_uses_attributes_not_xml_order(self):
        def change(node):
            for i, mask in enumerate(node.findall('mask')):
                mask.find("attribute[@name='stroke_order']").text = str(2 - i)
            children = list(node)
            for child in children:
                node.remove(child)
            node.extend(reversed(children))
        row, arrays, _, _ = self.imported(self.edit(change))
        np.testing.assert_array_equal(arrays['stroke_types'], [2, 1])
        np.testing.assert_array_equal(arrays['points'][0, :3], self.points[2, :3])
        self.assertEqual(row['stroke_map'][0]['point_range'], [0, 1])

    def test_reversal_moves_start_and_reverses_widths(self):
        path = self.edit(lambda n: setattr(n.find("polyline/attribute[@name='reverse_direction']"), 'text', 'true'))
        _, arrays, _, report = self.imported(path)
        np.testing.assert_array_equal(arrays['points'][:2, :3], self.points[:2, :3][::-1])
        self.assertTrue(report['samples'][0]['changes'][0]['reversed'])

    def test_edited_path_reestimates_width_and_explicit_start_override(self):
        def change(node):
            node.find('polyline').set('points', '12,16;18,16;23,16')
            node.find("polyline/attribute[@name='start_width_px']").text = '7.5'
        _, arrays, _, report = self.imported(self.edit(change))
        self.assertEqual(arrays['points'].shape, (4, 6))
        self.assertEqual(arrays['points'][0, 2], 7.5)
        self.assertEqual(report['samples'][0]['changes'][0]['width_origin'], 'mask_distance_estimate')

    def test_mask_edit_reestimates_width_even_if_path_unchanged(self):
        def change(node):
            mask = decode_rle(node.find('mask'))
            mask[9, 12:20] = True
            node.find('mask').attrib.update(encode_rle(mask))
        path = self.edit(change)
        with self.assertRaisesRegex(ValueError, 'edited mask/path'):
            self.imported(path, widths='preserve')
        _, _, _, report = self.imported(path)
        self.assertTrue(report['samples'][0]['changes'][0]['mask_changed'])
        self.assertEqual(report['samples'][0]['changes'][0]['width_origin'], 'mask_distance_estimate')

    def test_type_change_and_scoped_review(self):
        path = self.edit(lambda n: setattr(n.find("mask/attribute[@name='stroke_type']"), 'text', '03_类型3'))
        row, arrays, _, report = self.imported(path, reviewer='tester', reviewed_fields=['types'])
        self.assertEqual(arrays['stroke_types'][0], 3)
        self.assertEqual(row['review_status'], 'partially_reviewed')
        self.assertFalse(row['manual_review'])
        self.assertTrue(report['samples'][0]['changes'][0]['type_changed'])

    def test_review_requires_identity_and_is_never_inferred(self):
        with self.assertRaisesRegex(ValueError, 'requires --reviewer'):
            self.imported(reviewed_fields=['masks'])
        row, _, _, _ = self.imported(reviewer='tester', reviewed_fields=REVIEW_FIELDS)
        self.assertTrue(row['manual_review'])

    def test_missing_path_rejected(self):
        self.rejected(lambda n: n.remove(n.find('polyline')), 'every stroke needs')

    def test_duplicate_order_rejected(self):
        self.rejected(lambda n: setattr(n.findall('mask')[1].find("attribute[@name='stroke_order']"), 'text', '1'), 'stroke_order')

    def test_duplicate_uid_rejected(self):
        self.rejected(lambda n: setattr(n.findall('mask')[1].find("attribute[@name='stroke_uid']"), 'text', 'sample_stroke000'), 'duplicate mask')

    def test_out_of_bounds_path_rejected(self):
        self.rejected(lambda n: n.find('polyline').set('points', '256,10;20,20'), 'outside canvas')

    def test_bad_rle_rejected(self):
        self.rejected(lambda n: n.find('mask').set('rle', '0,1'), 'RLE')

    def test_unsupported_shapes_rejected(self):
        self.rejected(lambda n: ET.SubElement(n, 'polygon', label='stroke'), 'unsupported shape')

    def test_deleted_stroke_requires_deleting_both_shapes_and_renumbering(self):
        def change(node):
            node.remove(node.findall('mask')[1])
            node.remove(node.find('points'))
        row, arrays, _, _ = self.imported(self.edit(change))
        self.assertEqual(row['stroke_count'], 1)
        self.assertEqual(arrays['stroke_offsets'].tolist(), [0, 2])
        self.assertEqual(row['annotation_provenance']['removed_stroke_uids'], ['sample_stroke001'])

    def test_missing_image_rejected(self):
        tree = ET.parse(str(self.package / 'annotations.xml'))
        tree.getroot().remove(tree.getroot().find('image'))
        path = self.root / 'missing.xml'
        tree.write(str(path))
        with self.assertRaisesRegex(ValueError, 'exactly the exported images'):
            self.imported(path)

    def test_tampered_assets_rejected(self):
        (self.package / 'images' / 'sample.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.imported()

    def test_existing_outputs_are_never_overwritten(self):
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            export_package(self.source, self.package, ['sample'])
        output = self.root / 'imported'
        output.mkdir()
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            self.imported()

    def test_image_prefix_from_cvat_export(self):
        path = self.edit(lambda n: n.set('name', 'images/sample.png'))
        row, _, _, _ = self.imported(path)
        self.assertEqual(row['sample_id'], 'sample')

    def test_rle_boundary_masks(self):
        for positions in [[(0, 0)], [(255, 255)], [(0, 255), (255, 0)], [(1, 2), (1, 4), (2, 3)]]:
            mask = np.zeros((256, 256), bool)
            for p in positions:
                mask[p] = True
            np.testing.assert_array_equal(decode_rle(ET.Element('mask', **encode_rle(mask))), mask)

    def test_ranked_batch_exports_and_imports_without_changing_arrays(self):
        plan = build_plan(self.source, per_character=3, batch_characters=1)
        selection_dir = self.root / 'selection'
        write_plan(selection_dir, plan)
        batch = load_batch(selection_dir / 'selection.json', 1)
        target = self.root / 'ranked'
        export_package(self.source, target, batch['sample_ids'], selection=batch)
        sidecar = json.loads((target / 'chtr_sidecar.json').read_text())
        self.assertEqual(sidecar['selection']['sample_ids'], ['sample'])
        report = import_package(target, target / 'annotations.xml', self.root / 'ranked_import')
        self.assertEqual(report['samples'][0]['points'], 3)
        self.assertEqual(report['selection']['candidates'][0]['rank'], 1)
        self.assertEqual(plan['summary']['selected_characters'], 1)
        self.assertTrue(plan['summary']['coverage_complete'])

    def test_export_all_batches_preserves_coverage_and_comparison_pages(self):
        plan = build_plan(self.source, batch_characters=1)
        write_plan(self.root / 'selection', plan)
        result = export_all_batches(self.source, self.root / 'selection' / 'selection.json', self.root / 'batches')
        self.assertEqual(result['exported_samples'], 1)
        self.assertTrue(result['coverage_complete'])
        self.assertTrue((self.root / 'batches' / 'batch001' / 'candidates.html').is_file())
        self.assertTrue((self.root / 'batches' / 'labels.json').is_file())

    def test_selection_excludes_pending_only_characters_explicitly(self):
        pending = dict(self.row, sample_id='pending', character='无', trajectory_key=None)
        with lmdb.open(str(self.source), map_size=2 ** 24) as env:
            with env.begin(write=True) as txn:
                txn.put(b'pending', json.dumps(pending).encode())
                txn.put(b'__ids__', b'["sample", "pending"]')
        plan = build_plan(self.source)
        self.assertEqual(plan['summary']['all_characters'], 2)
        self.assertEqual(plan['summary']['target_characters'], 1)
        self.assertEqual(plan['summary']['excluded_pending'], 1)
        self.assertEqual(plan['summary']['excluded_pending_only_characters'], ['无'])
        self.assertEqual([r['sample_id'] for r in plan['candidates']], ['sample'])
        with self.assertRaisesRegex(ValueError, 'ready sample IDs'):
            export_package(self.source, self.root / 'pending_export', ['pending'])

    def test_ranked_export_rejects_metadata_drift(self):
        plan = build_plan(self.source)
        write_plan(self.root / 'selection', plan)
        batch = load_batch(self.root / 'selection' / 'selection.json', 1)
        with lmdb.open(str(self.source), map_size=2 ** 24) as env:
            with env.begin(write=True) as txn:
                changed = dict(self.row, character='改')
                txn.put(b'sample', json.dumps(changed).encode())
        with self.assertRaisesRegex(ValueError, 'metadata changed since selection'):
            export_package(self.source, self.root / 'drifted', batch['sample_ids'], selection=batch)
        self.assertFalse((self.root / 'drifted').exists())


class CandidateRankingTests(unittest.TestCase):
    def row(self, sid, char, mask=.96, worst=.8, whole=.9):
        return dict(sample_id=sid, character=char, stroke_count=2, image_key=sid + '/image',
                    masks_key=sid + '/masks', trajectory_key=sid + '/trajectory',
                    stage_iou=dict(mask_cleanup_whole=mask, trajectory_stroke_min=worst, trajectory_whole=whole))

    def test_prefers_worst_stroke_before_whole_iou(self):
        selected, _ = rank_candidates([self.row('whole', '字', worst=.6, whole=.99),
                                       self.row('worst', '字', worst=.8, whole=.85)], 1)
        self.assertEqual(selected[0]['sample_id'], 'worst')

    def test_mask_preference_is_a_ranking_tier(self):
        selected, _ = rank_candidates([self.row('low_mask', '字', mask=.94, worst=.99),
                                       self.row('good_mask', '字', mask=.95, worst=.5)], 2)
        self.assertEqual([r['sample_id'] for r in selected], ['good_mask', 'low_mask'])
        self.assertEqual(selected[1]['review_priority'], 'high')

    def test_low_scores_and_singletons_never_drop_a_character(self):
        rows = [self.row('low1', '甲', .2, .1, .1), self.row('low2', '甲', .3, .2, .1),
                self.row('only', '乙', .1, .1, .1)]
        selected, characters = rank_candidates(rows, 3)
        self.assertEqual({r['character'] for r in selected}, {'甲', '乙'})
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(c['needs_extra_review'] for c in characters))
        self.assertEqual(next(c for c in characters if c['character'] == '乙')['selected'], 1)

    def test_missing_metrics_are_flagged_but_character_is_kept(self):
        missing = self.row('missing', '甲', mask=None, worst=None, whole=None)
        selected, _ = rank_candidates([missing, self.row('valid', '乙')], 3)
        item = next(r for r in selected if r['character'] == '甲')
        self.assertEqual(item['review_priority'], 'high')
        self.assertIn('missing_metric:trajectory_stroke_min', item['review_reasons'])

    def test_ties_are_deterministic_and_independent_of_input_order(self):
        rows = [self.row('b', '甲'), self.row('a', '甲'), self.row('z', '乙')]
        first, _ = rank_candidates(rows)
        second, _ = rank_candidates(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertEqual([r['sample_id'] for r in first if r['character'] == '甲'], ['a', 'b'])

    def test_invalid_parameters_and_duplicate_ids_rejected(self):
        for k, threshold in [(0, .95), (3, float('nan')), (3, 1.1)]:
            with self.assertRaises(ValueError):
                rank_candidates([self.row('a', '字')], k, threshold)
        with self.assertRaisesRegex(ValueError, 'Duplicate candidate'):
            rank_candidates([self.row('a', '字'), self.row('a', '字')])


if __name__ == '__main__':
    unittest.main()
