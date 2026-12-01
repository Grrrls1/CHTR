"""CVAT upload API mapping and interruption/overwrite contracts, without credentials."""
import copy
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from data.cvat_upload import annotation_payload, discover_batches, upload_batches, validate_labels


class FakeAPI:
    host = 'http://localhost:8080'
    organization = None

    def __init__(self, labels):
        self.labels = copy.deepcopy(labels)
        for i, label in enumerate(self.labels, 1):
            label['id'] = i
            for j, attr in enumerate(label['attributes'], 1):
                attr['id'] = 10 * i + j
        self.tasks = {}
        self.puts = self.uploads = self.creates = 0
        self.fail_put_response = False

    def pages(self, path, params=None):
        if path == '/api/projects':
            return [dict(id=1, name='CHTR-manual-v1')]
        if path == '/api/labels':
            return self.labels
        if path == '/api/tasks':
            return [copy.deepcopy(t) for t in self.tasks.values()]
        if path == '/api/requests':
            return [dict(id='request-%d' % params['task_id'])]
        raise AssertionError(path)

    def request(self, method, path, **kwargs):
        if path == '/api/projects/1':
            return dict(id=1, name='CHTR-manual-v1')
        if path == '/api/tasks' and method == 'POST':
            self.creates += 1
            tid = len(self.tasks) + 1
            self.tasks[tid] = dict(kwargs['json'], id=tid, size=0, annotations=dict(shapes=[], tracks=[], tags=[]))
            return copy.deepcopy(self.tasks[tid])
        tid = int(path.split('/')[3])
        task = self.tasks[tid]
        if path.endswith('/data/meta'):
            return dict(frames=[dict(name=name, width=256, height=256) for name in reversed(task['files'])])
        if path.endswith('/annotations'):
            if method == 'PUT':
                self.puts += 1
                task['annotations'] = copy.deepcopy(kwargs['json'])
                if self.fail_put_response:
                    self.fail_put_response = False
                    raise RuntimeError('simulated lost PUT response')
            return copy.deepcopy(task['annotations'])
        return copy.deepcopy(task)

    def upload_images(self, tid, path):
        self.uploads += 1
        with zipfile.ZipFile(str(path)) as archive:
            self.tasks[tid]['files'] = archive.namelist()
        return dict(rq_id='request-%d' % tid)

    def wait(self, rq_id):
        tid = int(rq_id.split('-')[1])
        self.tasks[tid]['size'] = len(self.tasks[tid]['files'])


class CvatUploadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        attr = dict(name='stroke_uid', mutable=False, input_type='text', default_value='', values=[''])
        self.labels = [dict(name='stroke', type='mask', attributes=[dict(attr)]),
                       dict(name='trajectory', type='any', attributes=[dict(attr)])]
        (self.root / 'labels.json').write_text(json.dumps(self.labels))
        for batch in ('batch001', 'batch002'):
            folder = self.root / batch
            folder.mkdir()
            root = ET.Element('annotations')
            ET.SubElement(root, 'version').text = '1.1'
            for index, name in enumerate(('b.png', 'a.png')):
                node = ET.SubElement(root, 'image', id=str(index), name=name, width='256', height='256')
                mask = ET.SubElement(node, 'mask', label='stroke', left='1', top='2', width='1', height='1', rle='0,1', group_id='1')
                path = ET.SubElement(node, 'polyline', label='trajectory', points='1,2;2,3', group_id='1')
                for shape in (mask, path):
                    ET.SubElement(shape, 'attribute', name='stroke_uid').text = name + '-stroke0'
            ET.ElementTree(root).write(str(folder / 'annotations.xml'), encoding='utf-8')
            with zipfile.ZipFile(str(folder / 'images.zip'), 'w') as archive:
                for name in ('b.png', 'a.png'):
                    archive.writestr(name, b'placeholder image bytes; server simulated')
        self.api = FakeAPI(self.labels)
        self.batches = discover_batches(self.root)
        self.state = self.root / 'state.json'

    def upload(self, **kwargs):
        return upload_batches(self.api, self.root, self.batches, self.state, log=lambda _: None, **kwargs)

    def test_upload_all_and_resume_without_replacing_manual_edits(self):
        result = self.upload()
        self.assertEqual(result['completed'], 2)
        self.assertEqual((self.api.creates, self.api.uploads, self.api.puts), (2, 2, 2))
        self.api.tasks[1]['annotations']['shapes'][0]['source'] = 'manual'
        self.upload()
        self.assertEqual((self.api.creates, self.api.uploads, self.api.puts), (2, 2, 2))
        self.assertEqual(self.api.tasks[1]['annotations']['shapes'][0]['source'], 'manual')
        self.assertNotIn('password', self.state.read_text())

    def test_frame_matching_uses_names_and_converts_mask_rle(self):
        labels = validate_labels(self.labels, self.api.labels)
        payload = annotation_payload(self.batches[0], dict(frames=[dict(name='a.png', width=256, height=256),
                                                                 dict(name='b.png', width=256, height=256)]), labels)
        self.assertEqual(payload['shapes'][0]['frame'], 1)
        self.assertEqual(payload['shapes'][0]['points'], [0, 1, 1, 2, 1, 2])
        self.assertEqual(payload['shapes'][0]['attributes'][0]['spec_id'], 11)
        self.assertEqual(payload['shapes'][1]['points'], [1, 2, 2, 3])
        self.assertEqual(payload['shapes'][0]['group'], payload['shapes'][1]['group'])

    def test_lost_annotation_response_does_not_repeat_put(self):
        self.api.fail_put_response = True
        with self.assertRaisesRegex(RuntimeError, 'lost PUT response'):
            self.upload()
        self.assertEqual(self.api.puts, 1)
        result = self.upload()
        self.assertEqual(result['completed'], 2)
        self.assertEqual(self.api.puts, 2)  # one PUT per task, not one extra on the first task

    def test_manual_changes_after_lost_response_are_preserved_and_not_claimed_imported(self):
        self.api.fail_put_response = True
        with self.assertRaises(RuntimeError):
            self.upload()
        self.api.tasks[1]['annotations']['shapes'][0]['points'][0] = 99
        result = self.upload()
        self.assertEqual(result['existing_preserved'], 1)
        self.assertEqual(result['completed'], 1)
        self.assertEqual(self.api.tasks[1]['annotations']['shapes'][0]['points'][0], 99)

    def test_existing_tasks_are_preserved_by_default(self):
        self.api.tasks[1] = dict(id=1, name='CHTR-batch001', project_id=1, size=2,
                                 files=['b.png', 'a.png'], annotations=dict(shapes=[dict(source='manual')]))
        result = self.upload()
        self.assertEqual(result['existing_preserved'], 1)
        self.assertEqual(self.api.puts, 1)
        self.assertEqual(self.api.tasks[1]['annotations']['shapes'][0]['source'], 'manual')

    def test_opt_in_adopts_only_empty_annotations_with_matching_frames(self):
        self.api.tasks[1] = dict(id=1, name='CHTR-batch001', project_id=1, size=2,
                                 files=['b.png', 'a.png'], annotations=dict(shapes=[], tracks=[], tags=[]))
        self.upload(adopt_empty=True)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(self.api.uploads, 1)
        self.assertEqual(self.api.puts, 2)

    def test_changed_package_rejected_on_resume(self):
        self.upload()
        path = self.root / 'batch001' / 'annotations.xml'
        path.write_bytes(path.read_bytes() + b' ')
        self.batches = discover_batches(self.root)
        with self.assertRaisesRegex(ValueError, 'package changed'):
            self.upload()
        self.assertEqual(self.api.puts, 2)

    def test_regex_selects_only_matching_directories(self):
        batches = discover_batches(self.root, r'batch002')
        self.assertEqual([b['name'] for b in batches], ['batch002'])
        with self.assertRaisesRegex(ValueError, 'No batches matched'):
            discover_batches(self.root, r'not_a_batch')

    def test_schema_mismatch_stops_before_creating_tasks(self):
        self.api.labels[0]['type'] = 'polygon'
        with self.assertRaisesRegex(ValueError, 'label type mismatch'):
            self.upload()
        self.assertEqual(self.api.creates, 0)

    def test_mismatched_remote_frames_are_rejected(self):
        labels = validate_labels(self.labels, self.api.labels)
        with self.assertRaisesRegex(ValueError, 'frame filenames'):
            annotation_payload(self.batches[0], dict(frames=[dict(name='wrong.png', width=256, height=256)]), labels)

    def test_duplicate_task_names_are_rejected(self):
        for tid in (1, 2):
            self.api.tasks[tid] = dict(id=tid, name='CHTR-batch001', project_id=1, size=0)
        with self.assertRaisesRegex(ValueError, 'Duplicate task names'):
            self.upload()

    def test_dry_preflight_rejects_incomplete_stroke_pairs(self):
        path = self.root / 'batch001' / 'annotations.xml'
        tree = ET.parse(str(path))
        image = tree.getroot().find('image')
        image.remove(image.find('polyline'))
        tree.write(str(path))
        with self.assertRaisesRegex(ValueError, 'every stroke requires'):
            discover_batches(self.root)


if __name__ == '__main__':
    unittest.main()
