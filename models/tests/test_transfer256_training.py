"""Checkpoint replay tests for the isolated accumulation trainers.

Small feature dimensions keep lifecycle tests cheap; the Slurm audit separately
checks native 256 dimensions at the full point/stroke capacities.
"""
import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from models.tests.test_single_stroke import fixture


class Transfer256TrainingTests(unittest.TestCase):
    def test_native256_initial_equivalence(self):
        from models.networks.single_stroke import SingleStrokeModel
        from models.networks.stroke_bridge import BridgePointModel, StrokeCondition
        from models.scripts.transfer256_pipeline import check_zero_bridge_equivalence
        torch.set_num_threads(2)
        settings = dict(dim=256, heads=4, encoder_layers=2, decoder_layers=4,
                        max_points=400, dropout=0.)
        point = SingleStrokeModel(**settings).eval().requires_grad_(False)
        bridge = BridgePointModel(**settings, source_dim=256, bridge_variant='token_spatial').eval()
        bridge.initialize_base(point.state_dict())
        images = torch.rand(1, 1, 256, 256)
        history = torch.rand(1, 4, 3)
        active = torch.ones(1, 4, dtype=torch.bool)
        condition = StrokeCondition(torch.randn(1, 256), torch.randn(1, 256, 64, 64), torch.rand(1, 256, 256))
        report = check_zero_bridge_equivalence(point, bridge, images, history, active, condition)
        self.assertTrue(report['base_state_exact'])
        self.assertTrue(report['residual_projection_exactly_zero'])
        self.assertTrue(report['short_generation_stops_match'])

    def test_fp32_audit_accepts_roundoff_but_rejects_real_changes(self):
        from models.networks.single_stroke import SingleStrokeModel
        from models.networks.stroke_bridge import BridgePointModel, StrokeCondition
        from models.scripts.transfer256_pipeline import check_zero_bridge_equivalence
        torch.set_num_threads(2)
        settings = dict(dim=16, heads=4, encoder_layers=1, decoder_layers=4,
                        max_points=4, dropout=0.)
        point = SingleStrokeModel(**settings).eval().requires_grad_(False)
        bridge = BridgePointModel(**settings, source_dim=16, bridge_variant='token_spatial').eval()
        bridge.initialize_base(point.state_dict())
        images = torch.rand(1, 1, 256, 256)
        history = torch.rand(1, 3, 3)
        active = torch.ones(1, 3, dtype=torch.bool)
        condition = StrokeCondition(torch.randn(1, 16), torch.randn(1, 16, 8, 8), torch.rand(1, 32, 32))
        forward = bridge.forward
        def rounded(*args, **kwargs):
            return {key: value + 1.2e-7 for key, value in forward(*args, **kwargs).items()}
        with patch.object(bridge, 'forward', side_effect=rounded):
            report = check_zero_bridge_equivalence(point, bridge, images, history, active, condition)
        self.assertTrue(report['base_state_exact'])
        self.assertTrue(report['short_generation_stops_match'])
        def changed(*args, **kwargs):
            return {key: value + .01 for key, value in forward(*args, **kwargs).items()}
        with patch.object(bridge, 'forward', side_effect=changed):
            with self.assertRaises(AssertionError):
                check_zero_bridge_equivalence(point, bridge, images, history, active, condition)
        with torch.no_grad():
            bridge.bridge_layers[0].output.bias[0] = 1e-7
        with self.assertRaisesRegex(AssertionError, 'exactly zero'):
            check_zero_bridge_equivalence(point, bridge, images, history, active, condition)
        with torch.no_grad():
            bridge.bridge_layers[0].output.bias.zero_()
            bridge.xy_head.bias[0] += 1e-7
        with self.assertRaisesRegex(AssertionError, 'copied base state'):
            check_zero_bridge_equivalence(point, bridge, images, history, active, condition)

    def test_bridge_checkpoint_lifecycle(self):
        from models.scripts.train_transfer256_bridge import train
        from models.tests.test_stroke_bridge import BridgeTests
        case = BridgeTests('test_runner_toy_training_validation_and_checkpoint_lifecycle')
        case.setUpClass()
        case.setUp()
        with patch('models.scripts.stroke_bridge_experiment.train', train), contextlib.redirect_stdout(io.StringIO()):
            case.test_runner_toy_training_validation_and_checkpoint_lifecycle()

    def run_trainer(self, module, config, path, resume=False):
        path.write_text(json.dumps(config))
        argv = ['trainer', '--config', str(path), '--device', 'cpu']
        if resume:
            argv += ['--resume', str(Path(config['output_dir']) / 'last.pt')]
        if config.get('test_allow_runtime_change'):
            argv += ['--allow-runtime-change']
        with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(module).main()

    def test_prefetch_preserves_order_targets_and_partial_accumulation_groups(self):
        from models.training.single_stroke import make_catalog
        from models.datasets.single_stroke import SingleStrokeDataset
        from models.training.transfer256_runtime import training_loader
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            db, split = fixture(Path(directory))
            config = dict(dataset=str(db), split_file=str(split), seed=42, batch_size=3,
                          microbatch_size=2, num_workers=0, pin_memory=False)
            catalog = make_catalog(config)
            try:
                dataset = SingleStrokeDataset(catalog, 'train', max_points=4)
                dataset.render_epoch = 0
                indices = list(range(len(dataset)))
                order = list(reversed(indices))
                serial = list(training_loader(dataset, order, indices, 0, config))
                parallel = list(training_loader(dataset, order, indices, 0, dict(config, num_workers=2)))
                self.assertEqual([len(batch['images']) for batch in serial], [2, 1, 1])
                for left, right in zip(serial, parallel):
                    self.assertEqual(left['keys'], right['keys'])
                    for key in ('images', 'history', 'targets', 'valid', 'active'):
                        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
                resumed = list(training_loader(dataset, order, indices, 3, dict(config, num_workers=2)))
                self.assertEqual(resumed[0]['keys'], serial[-1]['keys'])
            finally:
                catalog.close()

    def test_runtime_retuning_preserves_weights_optimizer_and_current_lr(self):
        root = Path(__file__).resolve().parents[2]
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            db, split = fixture(tmp)
            config = json.loads((root / 'models/configs/casia_single_stroke.json').read_text())
            config.update(dataset=str(db), split_file=str(split), dataset_backend='calligraphy_lmdb',
                          threads=2, epochs=4, max_steps=1, batch_size=3, microbatch_size=1,
                          eval_batch_size=2, checkpoint_every=1, visualize_characters=0,
                          selection_metric='free_trajectory_iou', decode_max_points=4,
                          cosine_over_training=True, cosine_final_factor=.1,
                          output_dir=str(tmp/'run'))
            config['model'].update(dim=16, encoder_layers=1, max_points=4)
            module = 'models.scripts.train_transfer256_point'
            self.run_trainer(module, config, tmp/'config.json')
            before = torch.load(tmp/'run/last.pt', map_location='cpu', weights_only=False)
            config.update(epochs=3, microbatch_size=2, eval_batch_size=4,
                          num_workers=2, eval_num_workers=2, prefetch_factor=2, pin_memory=False)
            argv = ['trainer', '--config', str(tmp/'config.json'), '--device', 'cpu',
                    '--resume', str(tmp/'run/last.pt'), '--allow-runtime-change']
            (tmp/'config.json').write_text(json.dumps(config))
            with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
                importlib.import_module(module).main()
            after = torch.load(tmp/'run/last.pt', map_location='cpu', weights_only=False)
            self.assertEqual(after['step'], before['step'])
            self.assertEqual(after['cursor'], before['cursor'])
            self.assertEqual(after['optimizer']['param_groups'][0]['lr'], before['optimizer']['param_groups'][0]['lr'])
            self.assertEqual(after['scheduler']['T_max'], 5)
            for key in before['model']:
                torch.testing.assert_close(before['model'][key], after['model'][key], rtol=0, atol=0)
            for parameter, state in before['optimizer']['state'].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, after['optimizer']['state'][parameter][key], rtol=0, atol=0)
            config['max_steps'] = 3
            self.run_trainer(module, config, tmp/'config.json', resume=True)
            final = torch.load(tmp/'run/last.pt', map_location='cpu', weights_only=False)
            self.assertEqual(final['step'], 3)
            self.assertEqual(final['scheduler']['last_epoch'], 2)

    def same_weights(self, a, b):
        left = torch.load(a, map_location='cpu', weights_only=False)
        right = torch.load(b, map_location='cpu', weights_only=False)
        self.assertEqual(left['step'], right['step'])
        self.assertEqual(left['epoch'], right['epoch'])
        self.assertEqual(left['cursor'], right['cursor'])
        self.assertEqual(left['scheduler'], right['scheduler'])
        for key in left['model']:
            torch.testing.assert_close(left['model'][key], right['model'][key], rtol=0, atol=0)

    def test_point_and_stroke_partial_batches_replay_exactly(self):
        torch.set_num_threads(2)
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            db, split = fixture(tmp)
            config = json.loads((root / 'models/configs/casia_single_stroke.json').read_text())
            config.update(dataset=str(db), split_file=str(split), dataset_backend='calligraphy_lmdb',
                          threads=2, epochs=3, max_steps=3, batch_size=3, microbatch_size=2,
                          eval_batch_size=2, checkpoint_every=1, visualize_characters=0,
                          selection_metric='free_trajectory_iou', decode_max_points=4,
                          cosine_over_training=True, cosine_final_factor=.1)
            config['model'].update(dim=16, encoder_layers=1, max_points=4)
            config['output_dir'] = str(tmp / 'point_full')
            self.run_trainer('models.scripts.train_transfer256_point', config, tmp / 'point.json')
            config.update(output_dir=str(tmp / 'point_resume'), max_steps=1)
            self.run_trainer('models.scripts.train_transfer256_point', config, tmp / 'point.json')
            config['max_steps'] = 3
            self.run_trainer('models.scripts.train_transfer256_point', config, tmp / 'point.json', resume=True)
            self.same_weights(tmp / 'point_full/last.pt', tmp / 'point_resume/last.pt')
            self.assertTrue((tmp / 'point_full/best.pt').is_file())

            stroke = json.loads((root / 'models/configs/casia_ordered_stroke.json').read_text())
            stroke.update(dataset=str(db), split_file=str(split), dataset_backend='calligraphy_lmdb',
                          threads=2, epochs=3, max_steps=2, batch_size=2, microbatch_size=1,
                          eval_batch_size=1, checkpoint_every=1, visualize_characters=0,
                          selection_metric='free.ordered_mask_iou', decode_max_strokes=2,
                          point_checkpoint=str(tmp / 'point_full/best.pt'),
                          point_decode_max_points=4, point_batch_size=2,
                          early_stopping=dict(patience=10, min_epochs=2, min_delta=.0001))
            stroke.pop('point_checkpoint_sha256')
            stroke['model'].update(dim=16, encoder_layers=1, decoder_layers=2,
                                   max_strokes=2, character_backbone='resnet18')
            stroke['output_dir'] = str(tmp / 'stroke_full')
            self.run_trainer('models.scripts.train_transfer256_stroke', stroke, tmp / 'stroke.json')
            stroke.update(output_dir=str(tmp / 'stroke_resume'), max_steps=1)
            self.run_trainer('models.scripts.train_transfer256_stroke', stroke, tmp / 'stroke.json')
            stroke['max_steps'] = 2
            self.run_trainer('models.scripts.train_transfer256_stroke', stroke, tmp / 'stroke.json', resume=True)
            self.same_weights(tmp / 'stroke_full/last.pt', tmp / 'stroke_resume/last.pt')


if __name__ == '__main__':
    unittest.main()
