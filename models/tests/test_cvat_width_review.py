"""Verify that the review page shows actual source/import widths and raster pixels."""
import base64
import json
import unittest
from pathlib import Path

import lmdb
import numpy as np

from data.cvat_annotations import decode_image, import_package, read_arrays
from data.cvat_width_review import build_width_review
from models.tests import test_cvat_annotations as fixtures
from reproduction.pipeline.common import render, states


def payload(output):
    text = (Path(output) / 'index.html').read_text(encoding='utf-8')
    start = '<script id="review-data" type="application/json">'
    return json.loads(text.split(start)[1].split('</script>')[0])


class WidthReviewTests(unittest.TestCase):
    setUp = fixtures.CvatConversionTests.setUp
    edit = fixtures.CvatConversionTests.edit

    def test_source_exact_widths_single_point_and_renderer(self):
        out = self.root / 'review'
        report = build_width_review(self.package, out)
        data = payload(out)
        self.assertEqual(data['mode'], 'source')
        self.assertEqual((report['samples'], report['strokes'], report['points']), (1, 2, 3))
        self.assertFalse(report['human_review_performed'])
        strokes = data['samples'][0]['strokes']
        for k, (a, b) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            np.testing.assert_array_equal(strokes[k]['points'], self.points[a:b, :3])
            offsets = np.array([0, b - a], np.int64)
            expected = 255 - render(states(self.points[a:b], offsets), offsets, supersample=2)
            rendered = base64.b64decode(strokes[k]['rendered'].split(',', 1)[1])
            np.testing.assert_array_equal(decode_image(rendered), expected)
            self.assertEqual(strokes[k]['width_origin'], 'source_preserved')
        self.assertEqual(strokes[1]['stats']['min'], 6.)
        self.assertEqual(strokes[1]['stats']['max'], 6.)

    def test_edited_preview_matches_import_with_reversal_reordering_and_override(self):
        def mutate(image):
            path = image.find('polyline')
            path.set('points', '12.5,15;18,16;23,15')
            path.find("attribute[@name='reverse_direction']").text = 'true'
            path.find("attribute[@name='start_width_px']").text = '9.125'
            masks = image.findall('mask')
            masks[0].find("attribute[@name='stroke_order']").text = '2'
            masks[1].find("attribute[@name='stroke_order']").text = '1'
        xml = self.edit(mutate)
        out = self.root / 'review'
        build_width_review(self.package, out, xml)
        data = payload(out)
        imported = self.root / 'imported'
        import_package(self.package, xml, imported)
        with lmdb.open(str(imported), readonly=True, lock=False) as env:
            with env.begin() as txn:
                row = json.loads(txn.get(b'sample'))
                arrays = read_arrays(txn.get(row['trajectory_key'].encode()))
        self.assertEqual(data['mode'], 'import_preview')
        self.assertEqual(data['width_policy'], 'auto')
        strokes = data['samples'][0]['strokes']
        for k, (a, b) in enumerate(zip(arrays['stroke_offsets'][:-1], arrays['stroke_offsets'][1:])):
            np.testing.assert_array_equal(strokes[k]['points'], arrays['points'][a:b, :3])
        self.assertEqual(strokes[0]['width_origin'], 'source_preserved')
        self.assertEqual(strokes[1]['width_origin'], 'mask_distance_estimate')
        self.assertTrue(strokes[1]['start_width_overridden'])
        self.assertEqual(strokes[1]['points'][0][2], 9.125)

    def test_invalid_assets_or_annotations_do_not_publish_partial_review(self):
        xml = self.edit(lambda node: node.set('name', 'unknown.png'))
        out = self.root / 'review'
        with self.assertRaisesRegex(ValueError, 'Unknown/duplicate'):
            build_width_review(self.package, out, xml)
        self.assertFalse(out.exists())
        (self.package / 'source/sample/trajectory.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            build_width_review(self.package, out)
        self.assertFalse(out.exists())

    def test_script_metadata_is_escaped_and_existing_output_preserved(self):
        sidecar = self.package / 'chtr_sidecar.json'
        data = json.loads(sidecar.read_text())
        character = '</script><script>throw "unexpected"</script>'
        data['samples'][0]['metadata']['character'] = character
        sidecar.write_text(json.dumps(data))
        out = self.root / 'review'
        build_width_review(self.package, out)
        self.assertEqual(payload(out)['samples'][0]['character'], character)
        text = (out / 'index.html').read_text()
        self.assertNotIn(character, text)
        with self.assertRaisesRegex(ValueError, 'Refusing to overwrite'):
            build_width_review(self.package, out)
        self.assertEqual(text, (out / 'index.html').read_text())


if __name__ == '__main__':
    unittest.main()
