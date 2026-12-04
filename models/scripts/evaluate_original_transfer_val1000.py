"""Evaluate untouched transfer S/P using the bridge pilot's exact val protocol."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from models.scripts.stroke_bridge_experiment import (
    evaluate, runtime_sources, set_seed, validate,
)
from models.datasets.ordered_stroke import OrderedStrokeDataset
from models.training.single_stroke import local_path, make_catalog
from models.training.stroke_bridge import initialize, sha256, selected_ids, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    config = json.loads(local_path(args.config).read_text())
    validate(config)
    if config['bridge']['bridge_variant'] != 'none':
        parser.error('original transfer evaluation requires the none config')
    expected_sources = json.loads(
        (local_path(config['output_dir']) / 'runtime_sources.json').read_text())
    sources = runtime_sources()
    if sources != expected_sources:
        raise ValueError('source code differs from the completed bridge pilot')
    device = torch.device(args.device)
    if device.type == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU evaluation must run through Slurm')
    output = local_path(args.output)
    if not args.check_only and output.exists():
        parser.error('output already exists; original artifacts must be preserved')
    torch.set_num_threads(config['threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(config['seed'])
    # initialize() checks both original weight hashes and strictly loads the
    # legacy point state. No trained bridge checkpoint or optimizer is loaded.
    stroke, point, architecture = initialize(config, device)
    stroke.eval().requires_grad_(False)
    point.eval().requires_grad_(False)
    catalog = make_catalog(config)
    try:
        ids = selected_ids(config, catalog)
        if len(ids['val']) != 1000:
            raise ValueError('expected the original fixed val1000 manifest')
        manifest = local_path(config['screening_manifest'])
        metadata = dict(
            schema='hiwtr-original-transfer-bridge-val1000-v1',
            model='original_transfer',
            config=config, architecture=architecture,
            stroke_checkpoint_sha256=sha256(local_path(config['stroke_checkpoint'])),
            point_checkpoint_sha256=sha256(local_path(config['point_checkpoint'])),
            screening_manifest_sha256=sha256(manifest),
            runtime_sources=sources,
            evaluator_sha256=sha256(Path(__file__)),
            val_characters=len(ids['val']),
            inference='same bridge-none wrapper initialized strictly from original S/P; image only',
            optimization_steps=0, test_executed=False,
            device=str(device), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        )
        if args.check_only:
            print(json.dumps(dict(passed=True, **metadata), ensure_ascii=False, indent=2))
            return
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'evaluation_metadata.json', metadata)
        write_json(output / 'screening_manifest.json', json.loads(manifest.read_text()))
        write_json(output / 'status.json', dict(state='running', optimization_steps=0))
        dataset = OrderedStrokeDataset(catalog, 'val', stroke.max_strokes)
        dataset.ids = list(ids['val'])
        summary = evaluate(stroke, point, dataset, config, device, output / 'val1000')
        write_json(output / 'status.json', dict(
            state='complete', characters=summary['characters'],
            optimization_steps=0, test_executed=False,
            summary_sha256=sha256(output / 'val1000/summary.json')))
        print('[original-transfer-val1000] complete', json.dumps(summary), flush=True)
    finally:
        catalog.close()


if __name__ == '__main__':
    main()
