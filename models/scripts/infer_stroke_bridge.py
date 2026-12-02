"""Image-only bridge inference; accepts only explicitly trained bridge checkpoints."""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.networks.ordered_stroke import MODE as STROKE_MODE
from models.networks.stroke_bridge import BridgeStrokeModel, recover_bridge_trajectories
from models.training.single_stroke import local_path
from models.training.stroke_bridge import checked_checkpoint, load_point_checkpoint, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--point-batch-size', type=int, default=16)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU work must be submitted through Slurm')
    if args.threads < 1 or args.point_batch_size < 1:
        parser.error('threads and point-batch-size must be positive')
    output = local_path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error('output must be empty')
    image = cv2.imread(str(local_path(args.image)), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (256, 256):
        parser.error('image must already be normalized 256x256 grayscale; no implicit resize')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    point, checkpoint = load_point_checkpoint(args.checkpoint, device)
    config = checkpoint['config']
    source_ck = checked_checkpoint(config['stroke_checkpoint'], config['stroke_checkpoint_sha256'], STROKE_MODE)
    source = BridgeStrokeModel(**source_ck['config']['model']).to(device)
    source.load_state_dict(source_ck['model'], strict=True)
    source.eval().requires_grad_(False)
    point.eval()
    result = recover_bridge_trajectories(source, point,
        torch.from_numpy(image.astype(np.float32)[None, None] / 255).to(device),
        max_strokes=config['decode_max_strokes'], max_points=config['decode_max_points'],
        stroke_threshold=config['validity_threshold'], point_threshold=config['validity_threshold'],
        point_batch_size=args.point_batch_size)[0]
    paths = [row['points'].cpu().numpy() * np.array([255, 255, 256], np.float32) for row in result['strokes']]
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'prediction.npz',
        points_xyw_px=np.concatenate(paths) if paths else np.empty((0, 3), np.float32),
        stroke_offsets=np.r_[0, np.cumsum([len(path) for path in paths])].astype(np.int64),
        mask_probabilities=result['instances']['masks'].cpu().numpy(),
        starts_xyw_px=result['instances']['starts'].cpu().numpy() * np.array([255, 255, 256], np.float32),
        boxes_xyxy_px=result['instances']['boxes'].cpu().numpy() * 255,
        stroke_tokens=result['instances']['stroke_tokens'].cpu().numpy(), image_size=256)
    write_json(output / 'summary.json', dict(
        protocol='image-only bridge v1; no GT; original hard-masked point image and start retained',
        checkpoint=str(local_path(args.checkpoint)), checkpoint_sha256=sha256(local_path(args.checkpoint)),
        source_checkpoint_sha256=config['stroke_checkpoint_sha256'], bridge=config['bridge'],
        strokes=len(paths), stroke_stop_reason=result['instances']['stop_reason'],
        point_stop_reasons=[row['stop_reason'] for row in result['strokes']],
        units='XY pixels, W diameter pixels on 256 canvas; masks are probabilities',
        prediction_sha256=sha256(output / 'prediction.npz')))


if __name__ == '__main__':
    main()
