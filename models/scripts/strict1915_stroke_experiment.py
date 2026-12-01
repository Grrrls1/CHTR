"""Fixed 1915-subset stroke training with the completed point model frozen."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.scripts.strict1915_point_experiment import FixedCatalog, read, sha, write
from models.datasets.ordered_stroke import OrderedStrokeDataset, collate_ordered_strokes
from models.networks.ordered_stroke import OrderedStrokeModel, MODE
from models.losses.ordered_stroke import ordered_stroke_loss
from models.training import ordered_stroke as shared
from models.training.single_stroke import initialize_finetuning, to_device
from models.training import ordered_stroke_evaluation as evaluator
from models.training.single_stroke_evaluation import raster, iou


def scoped_evaluate(model, dataset, device, config, output, indices=None, checkpoint=None, *, point_model=None, point_checkpoint=None):
    """Save all free masks/XYW and add image-reference and union diagnostics."""
    positions = list(range(len(dataset)) if indices is None else indices)
    ids = [dataset.ids[i] for i in positions]
    output = Path(output)
    original_stroke, original_point = model.generate, point_model.generate
    cache, pending, image_cursor, point_cursor = {}, [], 0, 0

    def stroke_generate(images, max_strokes=None, threshold=.5):
        nonlocal image_cursor
        results = original_stroke(images, max_strokes, threshold)
        for r in results:
            sid = ids[image_cursor];image_cursor += 1
            masks = (r['masks'] >= .5).detach().cpu().numpy()
            cache[sid] = dict(masks=masks, starts=r['starts'].detach().cpu().numpy(),
                boxes=r['boxes'].detach().cpu().numpy(), confidences=r['confidences'].detach().cpu().numpy(), paths={})
            pending.extend((sid, k) for k in range(len(masks)))
        return results

    def point_generate(images, first_points, max_points=None, threshold=.5):
        nonlocal point_cursor
        results = original_point(images, first_points, max_points, threshold)
        for r in results:
            sid, k = pending[point_cursor];point_cursor += 1
            cache[sid]['paths'][k] = r['points'].detach().cpu().numpy() * np.array([255,255,256], np.float32)
        return results

    model.generate, point_model.generate = stroke_generate, point_generate
    try:
        # Enable the existing benchmark scorer independently of the selection rule.
        report = evaluator.evaluate_split(model, dataset, device,
            dict(config, selection_metric='casia_metrics.aiou'), output, positions, checkpoint,
            point_model=point_model, point_checkpoint=point_checkpoint)
    finally:
        model.generate, point_model.generate = original_stroke, original_point
    assert image_cursor == len(ids) and point_cursor == len(pending)
    folder = output / 'predictions';folder.mkdir()
    rows = []
    for sid in ids:
        c = cache[sid]
        image, _, _, gt_masks = dataset.catalog.character_assets(sid)
        pred_union = c['masks'].any(0) if len(c['masks']) else np.zeros((256,256),bool)
        foreground = cv2.threshold(image,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1].astype(bool)
        paths = [c['paths'][k] for k in range(len(c['masks']))]
        offsets = np.r_[0,np.cumsum([len(p) for p in paths])].astype(np.int64)
        points = np.concatenate(paths) if paths else np.empty((0,3),np.float32)
        drawn = np.logical_or.reduce([raster(p) for p in paths]) if paths else np.zeros((256,256),bool)
        path = folder / (hashlib.sha256(sid.encode()).hexdigest()+'.npz')
        np.savez_compressed(path, sample_id=sid, mask_bits=np.packbits(c['masks'],axis=-1),
            starts_xyw_px=c['starts']*[255,255,256], boxes_xyxy_px=c['boxes']*255,
            confidences=c['confidences'], points_xyw_px=points, stroke_offsets=offsets, image_size=256)
        rows.append(dict(sample_id=sid,mask_union_gt_iou=iou(pred_union,gt_masks.any(0)),
            mask_union_image_iou=iou(pred_union,foreground),image_char_iou=iou(drawn,foreground),
            prediction_sha256=sha(path)))
    with (output/'supplemental_characters.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report['free'].update({k:float(np.mean([r[k] for r in rows])) for k in ('mask_union_gt_iou','mask_union_image_iou')})
    report['point_layer']['image_char_iou']=float(np.mean([r['image_char_iou'] for r in rows]))
    report.update(full_subset_split=report['full_split'],full_split=False,parent_full_split=False,
        evaluation_scope='strict1915_original_'+dataset.split+'_intersection',
        selection_metric=config['selection_metric'],subset_manifest_sha256=config['subset_manifest_sha256'],
        test_used_for_model_selection=False,all_free_predictions_saved=True)
    write(output/'summary.json',report)
    return report


def initialized(config,device):
    torch.manual_seed(config['seed'])
    model=OrderedStrokeModel(**config['model']).to(device)
    lineage=initialize_finetuning(model,config,training_mode=MODE,capacity_key='max_strokes')
    return model,lineage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('audit','train','evaluate'),required=True)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume')
    args=parser.parse_args();config=read(args.config);run=args.config.resolve().parent
    if (run/'runtime_sources.json').exists():
        assert all(sha(ROOT/rel)==expected for rel,expected in read(run/'runtime_sources.json').items())
    assert sha(args.config)==read(run/'protocol.json')['config_sha256']
    device=torch.device(args.device);torch.set_num_threads(4)
    if args.mode=='train' or device.type=='cuda':
        assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available(),'GPU work must use Slurm'
    if args.mode=='train':
        from models.scripts import train_ordered_stroke as trainer
        trainer.make_catalog=FixedCatalog
        trainer.evaluate_split=scoped_evaluate
        sys.argv=['train_ordered_stroke.py','--config',str(args.config)]+(['--resume',args.resume] if args.resume else [])
        trainer.main();return
    catalog=FixedCatalog(config)
    try:
        if args.mode=='audit':
            train=OrderedStrokeDataset(catalog,'train',config['model']['max_strokes'])
            model,lineage=initialized(config,device)
            batch=to_device(collate_ordered_strokes([train[0]]),device)
            model.train();prediction=model(batch['images'],batch['history_masks'],batch['history_active'])
            loss,_=ordered_stroke_loss(prediction,batch,config['loss_weights'],config['auxiliary_weight'])
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            point,point_ref=shared.load_point_stage(config,device)
            assert not point.training and not any(p.requires_grad for p in point.parameters())
            val=OrderedStrokeDataset(catalog,'val',config['model']['max_strokes'])
            model.eval()
            with tempfile.TemporaryDirectory(prefix='hiwtr-stroke-smoke-') as temporary:
                smoke=scoped_evaluate(model,val,device,dict(config,decode_max_strokes=2,point_decode_max_points=4,
                    eval_batch_size=1,visualize_characters=0),Path(temporary)/'eval',indices=[0],
                    point_model=point,point_checkpoint=point_ref)
                assert smoke['characters']==1 and smoke['all_free_predictions_saved']
            write(args.output,dict(passed=True,device=str(device),finite_loss=float(loss.detach()),finite_gradients=True,
                point_frozen=True,full_cascade_cache_smoke=True,initialization=lineage,train_characters=len(train)))
            print('STROKE AUDIT PASSED',flush=True)
        else:
            model,ck=shared.load_model(run/'train/best.pt',device)
            assert ck['signature']==shared.signature(config,catalog)
            point,point_ref=shared.load_point_stage(config,device)
            test=OrderedStrokeDataset(catalog,'test',config['model']['max_strokes'])
            report=scoped_evaluate(model,test,device,config,run/'test_best',
                checkpoint=dict(epoch=ck['epoch'],step=ck['step']),point_model=point,point_checkpoint=point_ref)
            out=ROOT/'models/reports/HiWTR_1915笔画层训练_20261201_附件';out.mkdir(parents=True,exist_ok=True)
            write(out/'test_summary.json',report)
            write(run/'completed.json',dict(passed=True,characters=report['characters'],best_epoch=ck['epoch'],
                best_step=ck['step'],point_checkpoint_sha256=config['point_checkpoint_sha256']))
            print(json.dumps(dict(best_epoch=ck['epoch'],free=report['free'],point=report['point_layer']),ensure_ascii=False),flush=True)
    finally:
        catalog.close()


if __name__=='__main__':main()
