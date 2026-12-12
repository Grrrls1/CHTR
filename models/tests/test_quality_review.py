import json
import shutil
import unittest
from pathlib import Path

from models.tests import test_cvat_annotations as fixtures
from data.stroke_quality_review import ReviewStore
from data.filter_chtr_quality_review import build
from data.cvat_cleanup import make_plan, snapshot_tasks, delete_tasks
from data.cvat_annotations import sha
from data.prepare_chtr_quality_review import prepare


class QualityReviewTests(unittest.TestCase):
    setUp = fixtures.CvatConversionTests.setUp

    def store(self, scope='mask_path', suffix='reviews'):
        self.split = self.root / 'split.json'
        if not self.split.exists():
            self.split.write_text(json.dumps(dict(schema='chtr-character-split-v1', train_ids=['sample'],
                                                val_ids=['v'], test_ids=['t'], groups=[['sample'], ['v'], ['t']])))
        return ReviewStore(self.package, self.root / suffix, self.split, 'tester', scope)

    def decision(self, store, subject_id, status='accepted', event='event-0001', revision=0):
        return store.decide(dict(id=subject_id, revision=revision, status=status, event_id=event))

    def chars(self, store):
        with store.connect() as c:
            return store.character_rows([dict(r) for r in c.execute('SELECT * FROM subjects')])

    def test_all_strokes_accepted_still_requires_structure(self):
        s = self.store()
        self.decision(s, 1)
        self.decision(s, 2, event='event-0002')
        char = self.chars(s)[0]
        self.assertEqual(char['status'], 'pending')
        self.assertFalse(char['review_complete'])
        self.decision(s, 3, event='event-0003')
        self.assertEqual(self.chars(s)[0]['status'], 'accepted')

    def test_rejected_does_not_complete_unseen_strokes(self):
        s = self.store()
        self.decision(s, 1, 'rejected')
        char = self.chars(s)[0]
        self.assertEqual(char['status'], 'rejected')
        self.assertFalse(char['review_complete'])
        self.assertEqual(s.first(), 2)

    def test_uncertain_resume_revision_history_and_idempotency(self):
        s = self.store()
        first = self.decision(s, 1, 'uncertain')
        self.assertEqual(first, self.decision(s, 1, 'uncertain'))
        with self.assertRaisesRegex(ValueError, 'reused'):
            self.decision(s, 1, 'rejected')
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.decision(s, 1, event='stale-tab')
        self.decision(s, 1, event='corrected', revision=1)
        resumed = self.store()
        self.assertEqual(resumed.first(), 2)
        with resumed.connect() as c:
            self.assertEqual(c.execute('SELECT count(*) FROM events').fetchone()[0], 2)

    def test_source_hash_change_blocks_save_and_read(self):
        s = self.store()
        s.subject(1)
        (self.package / 'images/sample.png').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.decision(s, 1)
        self.assertEqual(s.progress()['counts']['pending'], 3)
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            s.subject(1)

    def test_scope_change_and_output_in_source_blocked(self):
        self.store('mask')
        with self.assertRaisesRegex(ValueError, 'scope changed'):
            self.store()
        with self.assertRaisesRegex(ValueError, 'outside'):
            ReviewStore(self.package, self.package / 'results', self.split, 'tester')

    def test_export_filter_and_backup_recovery(self):
        s = self.store()
        for i in (1, 2):
            self.decision(s, i, event='stroke-%d' % i)
        self.decision(s, 3, 'rejected', event='structure-rejected')
        export = Path(s.export())
        report = build(export, self.split, self.root / 'filtered')
        self.assertEqual(report['subsets']['train'], dict(accepted_strokes=2, accepted_characters=0))
        self.assertFalse(json.loads((export / 'summary.json').read_text())['widths_verified'])
        restored = self.root / 'restored'
        restored.mkdir()
        shutil.copy2(export / 'reviews.sqlite3', restored / 'reviews.sqlite3')
        recovered = self.store(suffix='restored')
        self.assertEqual(recovered.progress()['counts']['accepted'], 2)
        self.assertIsNone(recovered.first())

    def test_mask_only_cannot_be_exported_as_path_reference(self):
        s = self.store('mask')
        for i in (1, 2, 3):
            self.decision(s, i, event='maskonly-%d' % i)
        export = s.export()
        report = build(export, self.split, self.root / 'filtered')
        self.assertEqual(report['subsets']['train']['accepted_strokes'], 0)

    def test_visual_uses_exact_asset_and_uids(self):
        s = self.store()
        visual = s.subject(1)['visual']
        self.assertEqual(len(visual['strokes']), 2)
        self.assertEqual(visual['strokes'][0]['uid'], 'sample_stroke000')
        self.assertEqual(visual['strokes'][0]['points'][0][2], 5.25)

    def test_random_candidates_keep_original_split_and_are_reproducible(self):
        import lmdb
        from models.datasets.dataset_split import create_split
        rows = []
        with lmdb.open(str(self.source), map_size=2 ** 24) as env:
            with env.begin(write=True) as txn:
                for sid in ('sample', 'sample2', 'sample3'):
                    row = dict(self.row, sample_id=sid)
                    rows.append(row)
                    txn.put(sid.encode(), json.dumps(row).encode())
                ids = json.dumps([r['sample_id'] for r in rows]).encode()
                txn.put(b'__ids__', ids)
                txn.put(b'__ids_ready__', ids)
        split = create_split(rows, [[r['sample_id']] for r in rows])
        path = self.root / 'original_split.json'
        path.write_text(json.dumps(split))
        for subset in ('train', 'val', 'test'):
            a = prepare(self.source, path, subset, 1)
            b = prepare(self.source, path, subset, 1)
            self.assertEqual(a, b)
            self.assertEqual(a['candidates'][0]['sample_id'], split[subset + '_ids'][0])
            self.assertEqual(a['split']['subset'], subset)

    def test_export_tampering_is_rejected(self):
        s = self.store()
        export = Path(s.export())
        (export / 'stroke_reviews.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError, 'export changed'):
            build(export, self.split, self.root / 'filtered')


class FakeAPI:
    host = 'http://localhost:8080'
    organization = None

    def __init__(self):
        self.deleted = []
        self.changed = False

    def pages(self, path, params):
        return []

    def request(self, method, path):
        if method == 'DELETE':
            self.deleted.append(int(path.split('/')[-1]))
            return {}
        if path.endswith('/annotations'):
            return dict(shapes=[{'id': 9}] if self.changed else [], tracks=[], tags=[])
        if path.endswith('/meta'):
            return dict(frames=[])
        return dict(id=2, name='CHTR-batch001', project_id=1)


class CleanupTests(unittest.TestCase):
    setUp = fixtures.CvatConversionTests.setUp

    def plan(self):
        root = self.root / 'batches'
        root.mkdir()
        shutil.copytree(self.package, root / 'batch001')
        state = dict(schema='chtr-cvat-upload-v1', project_id=1,
                     context=dict(host=FakeAPI.host, organization=None, root=str(root), prefix='CHTR-'),
                     batches=dict(batch001=dict(task_id=2, task_name='CHTR-batch001', phase='done',
                       signature=dict(images_sha256=sha((self.package / 'images.zip').read_bytes()),
                                      annotations_sha256=sha((self.package / 'annotations.xml').read_bytes())))))
        path = self.root / 'state.json'
        path.write_text(json.dumps(state))
        return make_plan(path)

    def test_confirmation_and_changed_annotations_block_delete(self):
        plan, api = self.plan(), FakeAPI()
        backup = self.root / 'snapshots'
        snapshot_tasks(api, plan, backup)
        with self.assertRaisesRegex(ValueError, 'confirmation'):
            delete_tasks(api, plan, backup, None)
        api.changed = True
        confirmation = 'DELETE-project-1-1-' + plan['plan_sha256'][:8]
        with self.assertRaisesRegex(ValueError, 'changed after snapshot'):
            delete_tasks(api, plan, backup, confirmation)
        self.assertEqual(api.deleted, [])

    def test_delete_exact_journal_ids_after_snapshot(self):
        plan, api = self.plan(), FakeAPI()
        backup = self.root / 'snapshots'
        snapshot_tasks(api, plan, backup)
        delete_tasks(api, plan, backup, 'DELETE-project-1-1-' + plan['plan_sha256'][:8])
        self.assertEqual(api.deleted, [2])


if __name__ == '__main__':
    unittest.main()
