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
        with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(module).main()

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
