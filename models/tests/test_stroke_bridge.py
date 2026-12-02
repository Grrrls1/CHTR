import copy
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

import numpy as np
import torch

from models.networks.ordered_stroke import OrderedStrokeModel
from models.networks.single_stroke import SingleStrokeModel
from models.networks.stroke_bridge import (MODE, BridgePointModel, BridgeStrokeModel, PointMemory,
    StrokeCondition, recover_bridge_trajectories)
from models.networks.two_stage import recover_trajectories
from models.training.stroke_bridge import (prepare_teacher_forced_batch, slice_point_batch,
    load_point_checkpoint, selected_ids, sha256)
from models.losses.single_stroke import single_stroke_loss


POINT = dict(dim=16, heads=4, encoder_layers=1, decoder_layers=4, max_points=8, dropout=0.)
STROKE = dict(dim=16, heads=4, encoder_layers=1, decoder_layers=2, max_strokes=3,
              dropout=0., character_backbone='resnet18')


def context(batch=2):
    return StrokeCondition(torch.randn(batch, 16), torch.randn(batch, 16, 16, 16),
                           torch.rand(batch, 256, 256))


def point(variant='token_spatial'):
    return BridgePointModel(**POINT, bridge_variant=variant, source_dim=16, spatial_grid=4)


def sample(sid='toy'):
    masks = torch.zeros(2, 256, 256)
    masks[0, 20:60, 20:60] = 1
    masks[1, 80:120, 80:120] = 1
    return dict(image=torch.rand(1, 256, 256), masks=masks,
                starts=torch.tensor([[.1, .1, .02], [.3, .3, .02]]),
                boxes=torch.tensor([[.05, .05, .3, .3], [.3, .3, .6, .6]]),
                trajectories_xyw_px=[np.array([[30, 30, 4], [40, 40, 5]], np.float32),
                                     np.array([[80, 80, 4], [90, 90, 5], [100, 100, 4]], np.float32)],
                sample_id=sid, character='永')


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(7)

    def test_zero_initialization_and_disabled_bridge_match_legacy(self):
        legacy = SingleStrokeModel(**POINT).eval()
        images = torch.rand(2, 1, 256, 256)
        history = torch.rand(2, 4, 3)
        active = torch.tensor([[True] * 4, [True, True, False, False]])
        with torch.no_grad():
            original = legacy(images, history, active)
            for variant in ('none', 'token', 'token_spatial'):
                model = point(variant).eval()
                model.initialize_base(legacy.state_dict())
                condition = None if variant == 'none' else context()
                actual = model(images, history, active, condition)
                for key in original:
                    torch.testing.assert_close(original[key], actual[key], rtol=0, atol=0)
                legacy.valid_head.weight.zero_()
                legacy.valid_head.bias.fill_(20)
                model.valid_head.load_state_dict(legacy.valid_head.state_dict())
                before = legacy.generate(images, history[:, 0], max_points=4)
                after = model.generate(images, history[:, 0], max_points=4, condition=condition)
                for a, b in zip(before, after):
                    torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
                    self.assertEqual(a['stop_reason'], b['stop_reason'])
                # Keep the reference for the next variant's forward comparison.
                original = legacy(images, history, active)

    def test_source_has_identical_weights_masks_and_generation(self):
        legacy = OrderedStrokeModel(**STROKE).eval()
        source = BridgeStrokeModel(**STROKE).eval()
        source.load_state_dict(legacy.state_dict(), strict=True)
        self.assertEqual(set(source.state_dict()), set(legacy.state_dict()))
        with torch.no_grad():
            legacy.valid_head.weight.zero_()
            legacy.valid_head.bias.fill_(20)
            source.load_state_dict(legacy.state_dict())
            images = torch.rand(2, 1, 256, 256)
            before = legacy.generate(images, max_strokes=2)
            after = source.generate(images, max_strokes=2)
        for a, b in zip(before, after):
            for key in ('masks', 'boxes', 'starts', 'confidences'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(a['stop_reason'], b['stop_reason'])
            self.assertEqual(b['stroke_tokens'].shape, (2, 16))
            self.assertEqual(b['pixel_features'].shape, (16, 64, 64))

    def test_bridge_gradients_open_and_conditions_affect_predictions(self):
        model = point().train()
        ctx = context()
        history = torch.rand(2, 4, 3)
        active = torch.ones(2, 4, dtype=torch.bool)
        visual = [torch.randn(2, n, 16) for n in (4, 9, 16, 25)]
        batch = dict(targets=torch.rand(2, 4, 3), active=active,
                     valid=torch.tensor([[True, True, True, False]] * 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=0)
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            out = model.decode(PointMemory(visual, model.bridge_encoder(ctx)), history, active)
            loss, _ = single_stroke_loss(out, batch)
            loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertGreater(float(model.bridge_layers[-1].output.weight.grad.abs().sum()), 0)
            grad = model.bridge_encoder.token[1].weight.grad
            if iteration == 0:
                self.assertEqual(float(grad.abs().sum()), 0)
            else:
                self.assertGreater(float(grad.abs().sum()), 0)
                self.assertGreater(float(model.bridge_encoder.spatial[0].weight.grad.abs().sum()), 0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            a = model.decode(PointMemory(visual, model.bridge_encoder(ctx)), history, active)
            modified = copy.deepcopy(ctx)
            modified.stroke_tokens += torch.randn_like(modified.stroke_tokens)
            b = model.decode(PointMemory(visual, model.bridge_encoder(modified)), history, active)
            self.assertGreater(float((a['points'] - b['points']).abs().max()), 1e-8)
            modified = copy.deepcopy(ctx)
            modified.mask_probabilities.zero_()
            b = model.decode(PointMemory(visual, model.bridge_encoder(modified)), history, active)
            self.assertGreater(float((a['points'] - b['points']).abs().max()), 1e-8)

    def test_spatial_context_retains_positions_and_outside_mask_information(self):
        model = point()
        ctx = context(1)
        ctx.mask_probabilities.zero_()
        before = model.bridge_encoder(ctx)
        self.assertEqual(before.shape, (1, 17, 16))
        self.assertTrue(torch.isfinite(before).all())
        ctx.pixel_features[:, :, :4, :4] += 2
        after = model.bridge_encoder(ctx)
        self.assertGreater(float((before[:, 1:] - after[:, 1:]).detach().abs().sum()), 0)
        ctx.mask_probabilities[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            model.bridge_encoder(ctx)
        with self.assertRaises(ValueError):
            model.bridge_encoder(None)

    def test_history_causality_and_padding_after_bridge_opens(self):
        model = point().eval()
        for bridge in model.bridge_layers:
            torch.nn.init.normal_(bridge.output.weight, std=.03)
        ctx = model.bridge_encoder(context())
        memory = PointMemory([torch.randn(2, n, 16) for n in (4, 9, 16, 25)], ctx)
        history = torch.rand(2, 4, 3)
        active = torch.tensor([[True] * 4, [True, True, False, False]])
        changed = history.clone()
        changed[:, 2:] = 100
        a = model.decode(memory, history, active)
        b = model.decode(memory, changed, active)
        for key in a:
            torch.testing.assert_close(a[key][:, :2], b[key][:, :2], rtol=0, atol=0)

    def test_mixed_stopping_retains_condition_owner_and_seed(self):
        model = point().eval()
        for bridge in model.bridge_layers:
            torch.nn.init.normal_(bridge.output.weight, std=.03)
        images = torch.rand(2, 1, 256, 256)
        first = torch.tensor([[.2, .3, .04], [.8, .3, .06]])
        ctx = context()
        original = model.decode
        def mixed(memory, history, active):
            out = original(memory, history, active)
            lengths = torch.where(history[:, 0, 0] < .5, 2, 4)
            out['valid_logits'][:, -1] = torch.where(history.shape[1] >= lengths, -20., 20.)
            return out
        model.decode = mixed
        batch = model.generate(images, first, max_points=6, condition=ctx)
        self.assertEqual([len(r['points']) for r in batch], [2, 4])
        for i, row in enumerate(batch):
            individual = model.generate(images[i:i+1], first[i:i+1], max_points=6,
                                        condition=ctx.index_select(torch.tensor([i])))[0]
            torch.testing.assert_close(row['points'], individual['points'], rtol=1e-5, atol=1e-6)
            self.assertTrue(torch.equal(row['points'][0], first[i]))
            self.assertTrue(row['terminated'])

    def test_teacher_condition_has_no_current_or_future_gt_mask_leakage(self):
        source = BridgeStrokeModel(**STROKE).eval().requires_grad_(False)
        original = sample()
        batch, ctx = prepare_teacher_forced_batch(source, [original], 'cpu', 'token_spatial', 8)
        changed = copy.deepcopy(original)
        changed['masks'][1] = torch.rand(256, 256)
        changed['trajectories_xyw_px'][1][:] = [120, 130, 5]
        other, changed_ctx = prepare_teacher_forced_batch(source, [changed], 'cpu', 'token_spatial', 8)
        torch.testing.assert_close(ctx.stroke_tokens, changed_ctx.stroke_tokens, rtol=0, atol=0)
        torch.testing.assert_close(ctx.mask_probabilities, changed_ctx.mask_probabilities, rtol=0, atol=0)
        torch.testing.assert_close(batch['images'][0], other['images'][0], rtol=0, atol=0)
        part, condition = slice_point_batch(batch, ctx, 1, 100)
        self.assertEqual(len(part['images']), 1)
        torch.testing.assert_close(condition.stroke_tokens, ctx.stroke_tokens[1:])
        model = point().train()
        loss, _ = single_stroke_loss(model(batch['images'], batch['history'], batch['active'], ctx), batch)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in source.parameters()))
        bad = copy.deepcopy(original)
        bad['trajectories_xyw_px'][0] = np.zeros((9, 3), np.float32)
        with self.assertRaises(ValueError):
            prepare_teacher_forced_batch(source, [bad], 'cpu', 'token', 8)

    def test_image_only_cascade_legacy_equivalence_and_empty_instances(self):
        source = BridgeStrokeModel(**STROKE).eval()
        legacy_source = OrderedStrokeModel(**STROKE).eval()
        source.valid_head.weight.data.zero_()
        source.valid_head.bias.data.fill_(20)
        legacy_source.load_state_dict(source.state_dict())
        model = point().eval()
        legacy_point = SingleStrokeModel(**POINT).eval()
        model.valid_head.weight.data.zero_()
        model.valid_head.bias.data.fill_(20)
        legacy_point.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith('bridge_')})
        images = torch.rand(2, 1, 256, 256)
        before = recover_trajectories(legacy_source, legacy_point, images, max_strokes=2, max_points=3, point_batch_size=3)
        after = recover_bridge_trajectories(source, model, images, max_strokes=2, max_points=3, point_batch_size=3)
        for a, b in zip(before, after):
            self.assertEqual(len(a['strokes']), len(b['strokes']))
            for x, y in zip(a['strokes'], b['strokes']):
                torch.testing.assert_close(x['points'], y['points'], rtol=0, atol=0)
        source.valid_head.bias.data.fill_(-20)
        empty = recover_bridge_trajectories(source, model, images, max_strokes=2, max_points=3)
        self.assertTrue(all(len(row['strokes']) == 0 for row in empty))
        self.assertEqual(empty[0]['instances']['stroke_tokens'].shape, (0, 16))

    def test_strict_checkpoint_mode_pairing_and_base_loading(self):
        model = point()
        legacy = SingleStrokeModel(**POINT)
        missing = dict(legacy.state_dict())
        del missing['xy_head.bias']
        with self.assertRaises(ValueError):
            model.initialize_base(missing)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.pt'
            config = dict(stroke_checkpoint_sha256='source-a', bridge=model.bridge_config)
            torch.save(dict(training_mode=MODE, config=config, architecture=dict(point=POINT), model=model.state_dict()), path)
            other, _ = load_point_checkpoint(path, 'cpu', 'source-a')
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                load_point_checkpoint(path, 'cpu', 'source-b')
            torch.save(dict(training_mode='single_stroke_xy_width_v1'), path)
            with self.assertRaises(ValueError):
                load_point_checkpoint(path, 'cpu')

    def test_manifest_forbids_test_leakage_and_split_moves(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / 'parent.json'
            manifest = Path(directory) / 'manifest.json'
            split = dict(train_ids=['train'], val_ids=['val'], test_ids=['test'])
            parent.write_text(json.dumps(split))
            values = dict(parent_split_sha256=sha256(parent), train_ids=['train'], val_ids=['val'])
            manifest.write_text(json.dumps(values))
            config = dict(split_file=str(parent), screening_manifest=str(manifest), screening_manifest_sha256=sha256(manifest))
            catalog = type('Catalog', (), dict(split=split))()
            self.assertEqual(selected_ids(config, catalog)['train'], ['train'])
            values['train_ids'] = ['test']
            manifest.write_text(json.dumps(values))
            config['screening_manifest_sha256'] = sha256(manifest)
            with self.assertRaises(ValueError):
                selected_ids(config, catalog)

    def test_shared_initialization_is_identical_across_enabled_variants(self):
        torch.manual_seed(42)
        token = point('token')
        torch.manual_seed(42)
        spatial = point('token_spatial')
        common = token.state_dict()
        for name, value in common.items():
            torch.testing.assert_close(value, spatial.state_dict()[name], rtol=0, atol=0)

    def test_runner_toy_training_validation_and_checkpoint_lifecycle(self):
        from models.tests.test_single_stroke import fixture
        from models.scripts.stroke_bridge_experiment import train
        from models.training.single_stroke import load_model as legacy_point_loader
        from models.networks.ordered_stroke import MODE as S_MODE
        from models.networks.single_stroke import MODE as P_MODE
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db, split_path = fixture(root)
            split = json.loads(split_path.read_text())
            source = BridgeStrokeModel(**STROKE)
            source.valid_head.weight.data.zero_()
            source.valid_head.bias.data.fill_(20)
            base = SingleStrokeModel(**POINT)
            base.valid_head.weight.data.zero_()
            base.valid_head.bias.data.fill_(20)
            for filename, model, mode, architecture in [('source.pt', source, S_MODE, STROKE), ('point.pt', base, P_MODE, POINT)]:
                torch.save(dict(training_mode=mode, model=model.state_dict(), config=dict(model=architecture)), root / filename)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(parent_split_sha256=sha256(split_path),
                train_ids=split['train_ids'], val_ids=split['val_ids'])))
            config = dict(training_mode=MODE, dataset=str(db), split_file=str(split_path),
                screening_manifest=str(manifest), screening_manifest_sha256=sha256(manifest),
                output_dir=str(root / 'run'), seed=42, device='cpu', epochs=1,
                char_microbatch=1, effective_char_batch=1, point_microbatch=3, point_eval_batch=3,
                decode_max_points=4, decode_max_strokes=2, validity_threshold=.5,
                base_learning_rate=1e-5, bridge_learning_rate=1e-4, weight_decay=0., cosine_final_factor=.1,
                grad_clip=1., width_weight=1., valid_weight=.2, conditioning_source='teacher_forced_previous_masks',
                stroke_checkpoint=str(root / 'source.pt'), stroke_checkpoint_sha256=sha256(root / 'source.pt'),
                point_checkpoint=str(root / 'point.pt'), point_checkpoint_sha256=sha256(root / 'point.pt'),
                bridge=dict(bridge_variant='token_spatial', source_dim=16, spatial_grid=4, mask_floor=.05))
            train(config, torch.device('cpu'))
            best = root / 'run/best.pt'
            loaded, checkpoint = load_point_checkpoint(best, 'cpu', config['stroke_checkpoint_sha256'])
            self.assertEqual(loaded.bridge_variant, 'token_spatial')
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertEqual(checkpoint['step'], len(split['train_ids']))
            self.assertFalse(checkpoint['test_used_for_model_selection'])
            report = json.loads((root / 'run/val_epoch_001/summary.json').read_text())
            self.assertEqual(report['characters'], len(split['val_ids']))
            self.assertIn('image only', report['inference_condition'])
            self.assertEqual(len(list((root / 'run/val_epoch_001/predictions').glob('*.npz'))), len(split['val_ids']))
            with self.assertRaises(ValueError):
                legacy_point_loader(best, 'cpu')
            import cv2
            image = root / 'input.png'
            cv2.imwrite(str(image), np.full((256, 256), 255, np.uint8))
            subprocess.run([sys.executable, 'models/scripts/infer_stroke_bridge.py', '--checkpoint', str(best),
                '--image', str(image), '--output', str(root / 'inference'), '--device', 'cpu', '--threads', '2'],
                check=True, capture_output=True, text=True)
            with np.load(root / 'inference/prediction.npz', allow_pickle=False) as prediction:
                self.assertEqual(prediction['points_xyw_px'].shape[1], 3)
                self.assertEqual(len(prediction['stroke_offsets']), 3)
            with self.assertRaises(ValueError):
                train(config, torch.device('cpu'))
            before = sha256(root / 'run/last.pt')
            train(config, torch.device('cpu'), str(root / 'run/last.pt'))
            self.assertEqual(sha256(root / 'run/last.pt'), before)


if __name__ == '__main__':
    unittest.main()
