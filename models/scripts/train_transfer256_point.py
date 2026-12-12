"""Transfer256 point training: original trainer with explicit stroke microbatches."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from models.datasets.single_stroke import collate_single_strokes, SingleStrokeDataset
from models.losses.single_stroke import single_stroke_loss
from models.networks.single_stroke import SingleStrokeModel,MODE
from models.training.single_stroke import local_path,to_device,make_data,signature,validate_continuation,initialize_finetuning
from models.training.transfer256_evaluation import evaluate_split, visualization_ids
from models.training.transfer256_runtime import validate_runtime_change, training_loader, batch_to_device
from models.training.early_stopping import EarlyStopping


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='models/configs/single_stroke.json')
    p.add_argument('--output-dir');p.add_argument('--device');p.add_argument('--resume')
    p.add_argument('--allow-runtime-change', action='store_true', help='record a compatible batch/worker/epoch retuning during resume')
    p.add_argument('--continue-from',help='trusted parent checkpoint; new run, optionally changed train/eval batch')
    p.add_argument('--require-evaluated-epoch',type=int,help='continuation parent must have committed at least this validation epoch')
    p.add_argument('--max-steps',type=int);p.add_argument('--epochs',type=int)
    args=p.parse_args();config=json.loads(local_path(args.config).read_text())
    if args.resume and args.continue_from:p.error('--resume and --continue-from are mutually exclusive')
    if args.continue_from and config.get('init_checkpoint'):
        p.error('--continue-from cannot be combined with fine-tuning init_checkpoint')
    if args.require_evaluated_epoch is not None and (not args.continue_from or args.require_evaluated_epoch<1):
        p.error('--require-evaluated-epoch requires --continue-from and a positive epoch')
    for k in ('output_dir','device','max_steps','epochs'):
        if getattr(args,k) is not None:config[k]=getattr(args,k)
    if config['training_mode']!=MODE:raise ValueError('incorrect mode')
    if config.get('evaluation_protocol')!='full_split_free_v2':
        raise ValueError('requires full_split_free_v2 config; old runs keep their historical evaluation protocol')
    for k in ('batch_size','epochs','threads','eval_every_epochs','eval_batch_size','checkpoint_every','decode_max_points'):
        if type(config[k]) is not int or config[k]<1:raise ValueError(k+' must be positive')
    for k in ('max_steps','train_char_limit','train_stroke_limit','visualize_characters'):
        if type(config[k]) is not int or config[k]<0:raise ValueError(k+' must be nonnegative')
    if config['decode_max_points']>config['model']['max_points']:raise ValueError('decode cap exceeds model cap')
    if not 0<config['validity_threshold']<1:raise ValueError('invalid validity threshold')
    for k in ('learning_rate','width_weight','valid_weight','grad_clip'):
        if not np.isfinite(config[k]) or config[k]<=0:raise ValueError(k+' must be positive and finite')
    microbatch = config.get('microbatch_size', config['batch_size'])
    if type(microbatch) is not int or not 1 <= microbatch <= config['batch_size']:
        raise ValueError('invalid microbatch_size')
    selection_metric=config.get('selection_metric','free_trajectory_iou')
    if selection_metric not in ('free_trajectory_iou','casia_metrics.aiou'):
        raise ValueError('unknown selection metric')
    if config.get('dataset_backend') == 'casia_pot' and selection_metric != 'casia_metrics.aiou':
        raise ValueError('CASIA requires validation AIoU selection')
    stopper=EarlyStopping(config.get('early_stopping'))
    cosine_steps=config.get('cosine_steps',991000)
    if type(cosine_steps) is not int or cosine_steps<0:raise ValueError('cosine_steps must be nonnegative')
    optimizer_name=config.get('optimizer','adam')
    if optimizer_name not in ('adam','adamw'):raise ValueError('optimizer must be adam or adamw')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if config['device']=='auto' else config['device'])
    torch.set_num_threads(config['threads']);random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output=local_path(config['output_dir']).resolve()
    if args.resume:
        if local_path(args.resume).resolve().parent!=output:raise ValueError('resume must use same output directory')
    elif output.exists() and any(output.iterdir()):raise ValueError('new run needs an empty output directory')
    catalog,train,val,indices,val_indices=make_data(config)
    try:
        sig=signature(config,catalog)
        fixed_ids=visualization_ids(val,config['visualize_characters'])
        model=SingleStrokeModel(**config['model']).to(device)
        optimizer_class=torch.optim.AdamW if optimizer_name=='adamw' else torch.optim.Adam
        optimizer=optimizer_class(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        scheduler=(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cosine_steps) if cosine_steps
                   else torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda _:1.))
        if config.get('cosine_over_training'):
            total = config['epochs'] * ((len(indices) + config['batch_size'] - 1) // config['batch_size'])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total,
                eta_min=config['learning_rate'] * config.get('cosine_final_factor', .1))
        step=epoch=cursor=last_evaluated_epoch=0;best=None;last_val_loss=None;lineage=None
        if config.get('init_checkpoint') and not args.resume:
            lineage=initialize_finetuning(model,config)
            print(json.dumps(dict(event='fine_tuning_initialization',**lineage)),flush=True)
        runtime_changed=False
        if args.resume or args.continue_from:
            source=local_path(args.resume or args.continue_from).resolve()
            if args.continue_from:
                output.mkdir(parents=True,exist_ok=True)
                snapshot=output/'parent_last.pt'
                shutil.copyfile(source,snapshot)
            else:
                snapshot=source
            ck=torch.load(snapshot,map_location='cpu',weights_only=False)
            if args.continue_from:
                changed=validate_continuation(ck,config,catalog,args.require_evaluated_epoch)
                from models.datasets.casia_training import sha256_file
                lineage=dict(parent_checkpoint=str(source),parent_sha256=sha256_file(snapshot),
                             parent_step=ck['step'],parent_epoch=ck['epoch'],parent_cursor=ck['cursor'],
                             parent_last_evaluated_epoch=ck['last_evaluated_epoch'],changed_settings=changed,
                             inherited_lineage=ck.get('lineage'))
            elif (ck.get('training_mode')!=MODE or ck['signature']!=sig
                  or (args.allow_runtime_change and ck['config']['epochs']!=config['epochs'])):
                if not args.allow_runtime_change:
                    raise ValueError('resume architecture/data/split/settings differ; runtime changes require explicit opt-in')
                changed=validate_runtime_change(ck,config,catalog)
                runtime_changed=True
                lineage=dict(kind='runtime_retuning', parent_step=ck['step'], parent_epoch=ck['epoch'],
                             changed_settings=changed, inherited_lineage=ck.get('lineage'),
                             batchnorm_note='microbatch change changes BatchNorm training statistics')
            else:
                lineage=ck.get('lineage')
            model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
            step,epoch,cursor=ck['step'],ck['epoch'],ck['cursor']
            best=ck.get('best_selection_score',ck.get('best_val_free_iou'));last_val_loss=ck['best_val_loss'];last_evaluated_epoch=ck['last_evaluated_epoch']
            if ck['visualization_ids']!=fixed_ids:raise ValueError('fixed visualization IDs changed')
            stopper.load_state_dict(ck['early_stopping'])
            if runtime_changed:
                remaining=config['epochs']*((len(indices)+config['batch_size']-1)//config['batch_size'])-step
                if remaining <= 0:
                    raise ValueError('no updates remain under the new epoch cap')
                for group in optimizer.param_groups:
                    group['initial_lr']=group['lr']
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=remaining,
                    eta_min=config['learning_rate']*config.get('cosine_final_factor',.1))
                lineage['scheduler_replanned_from_step']=step
                lineage['scheduler_remaining_updates']=remaining
                lineage['starting_learning_rates']=[group['lr'] for group in optimizer.param_groups]
            torch.set_rng_state(ck['rng']['torch'].cpu());random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy'])
            if ck['rng']['cuda'] is not None and device.type=='cuda':torch.cuda.set_rng_state_all([s.cpu() for s in ck['rng']['cuda']])
            if args.continue_from:
                if not 0<=cursor<len(indices):raise ValueError('parent cursor outside the training subset')
                if best is not None:
                    parent_best=source.with_name('best.pt')
                    shutil.copyfile(parent_best,output/'best.pt')
                    best_ck=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
                    validate_continuation(best_ck,config,catalog)
                    if (best_ck.get('best_selection_score',best_ck.get('best_val_free_iou'))!=best
                            or best_ck['step']>step):
                        raise ValueError('parent best.pt inconsistent with parent last.pt; stop parent job before continuation')
                    lineage['inherited_best_sha256']=sha256_file(output/'best.pt')
                    del best_ck
                (output/'continuation.json').write_text(json.dumps(lineage,indent=2)+'\n')
            del ck
        output.mkdir(parents=True,exist_ok=True)
        (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        if lineage and lineage.get('kind')=='fine_tuning_weights_only':
            (output/'fine_tuning.json').write_text(json.dumps(lineage,indent=2)+'\n')
        if lineage and lineage.get('kind')=='runtime_retuning':
            (output/'runtime_retuning.json').write_text(json.dumps(lineage,indent=2)+'\n')
        usage=dict(training_mode=MODE,dataset_fingerprint=catalog.fingerprint,signature=sig,
                   train_characters=len({train.key(i)[0] for i in indices}),train_strokes=len(indices),
                   train_keys=[train.key(i) for i in indices],val_keys=[val.key(i) for i in val_indices],
                   evaluation_split='val',validation_strokes=len(val_indices),visualization_ids=fixed_ids,
                   test_used_for_model_selection=False,evaluation_protocol=config['evaluation_protocol'],
                   training='all true historical XY/width; first XYZ given; subsequent points predicted',lineage=lineage)
        (output/'data_usage.json').write_text(json.dumps(usage,ensure_ascii=False,indent=2)+'\n')
        (output/'visualization_selection.json').write_text(json.dumps(dict(split='val',sample_ids=fixed_ids),ensure_ascii=False,indent=2)+'\n')
        def save():
            ck=dict(training_mode=MODE,config=config,signature=sig,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=step,epoch=epoch,cursor=cursor,lineage=lineage,
                    best_selection_score=best, selection_metric=selection_metric,
                    best_val_free_iou=best if selection_metric=='free_trajectory_iou' else None,best_val_loss=last_val_loss,last_evaluated_epoch=last_evaluated_epoch,
                    visualization_ids=fixed_ids,rng=dict(torch=torch.get_rng_state(),python=random.getstate(),numpy=np.random.get_state(),
                                              cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                    early_stopping=stopper.state_dict())
            temp=output/'last.pt.tmp';torch.save(ck,temp);temp.replace(output/'last.pt')
        def fresh_evaluation_path(path):
            if path.exists():path.rename(path.with_name(path.name+f'_previous_{time.time_ns()}'))
            return path
        def validate(log):
            nonlocal best,last_evaluated_epoch,last_val_loss
            target=fresh_evaluation_path(output/f'eval_total_epoch_{epoch:03d}')
            report=evaluate_split(model,val,device,config,target,fixed_ids,val_indices)
            metric = config.get('selection_metric', 'free_trajectory_iou')
            score = report['casia_metrics']['aiou'] if metric == 'casia_metrics.aiou' else report['free_trajectory_iou']
            last_val_loss=report['teacher_forced']['loss']
            improved=best is None or score>best
            if improved:best=score
            # Patience counts validation rounds (10 epochs per round in the full config).
            stopper.add(1.-score,1);_,significant,stop=stopper.finish_epoch(epoch)
            last_evaluated_epoch=epoch
            report.update(epoch=epoch,step=step,selection_metric=metric,best_selection_score=best,best_val_free_iou=best if selection_metric=='free_trajectory_iou' else None)
            (target/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            record=dict(kind='validation',step=step,epoch=epoch,split='val',strokes=report['strokes'],
                        full_split=report['full_split'],teacher_forced=report['teacher_forced'],free=report['free'],
                        selection_metric=metric,best_selection_score=best,best_val_free_iou=best if selection_metric=='free_trajectory_iou' else None,gallery=str(target/'index.html'))
            log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
            record=dict(kind='early_stopping',step=step,epoch=epoch,monitor='1-'+metric,
                        bad_evaluations=stopper.bad_epochs,improved=significant,stop=stop)
            log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
            save()
            if improved:shutil.copyfile(output/'last.pt',output/'best.pt')
        start=time.monotonic();model.train();order_epoch=None;order=None
        with (output/'metrics.jsonl').open('a') as log:
            if cursor==0 and epoch>last_evaluated_epoch and epoch%config['eval_every_epochs']==0:
                validate(log)
            while epoch<config['epochs'] and not stopper.should_stop and (not config['max_steps'] or step<config['max_steps']):
                train.render_epoch = epoch
                if order_epoch!=epoch:
                    order=torch.randperm(len(indices),generator=torch.Generator().manual_seed(config['seed']+epoch)).tolist()
                    order_epoch=epoch
                    loader=training_loader(train,order,indices,cursor,dict(config,microbatch_size=microbatch))
                    loader_iterator=iter(loader)
                batch_indices=order[cursor:cursor+config['batch_size']]
                update_started=time.monotonic()
                data_wait_seconds=0.
                optimizer.zero_grad(set_to_none=True)
                terms = {}
                for offset in range(0, len(batch_indices), microbatch):
                    data_started=time.monotonic()
                    cpu_batch=next(loader_iterator)
                    data_wait_seconds+=time.monotonic()-data_started
                    batch = batch_to_device(cpu_batch,device,config.get('pin_memory',False))
                    predictions = model(batch['images'], batch['history'], batch['active'])
                    loss, chunk_terms = single_stroke_loss(predictions, batch, config['width_weight'], config['valid_weight'])
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite loss')
                    fraction = len(batch['images']) / len(batch_indices)
                    (loss * fraction).backward()
                    for key, value in chunk_terms.items():
                        terms[key] = terms.get(key, 0.) + value.detach() * fraction
                    del predictions, loss, chunk_terms, batch
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'])
                if not torch.isfinite(norm):raise ValueError('nonfinite gradients')
                optimizer.step();scheduler.step();step+=1;cursor+=len(batch_indices)
                if cursor==len(indices):epoch+=1;cursor=0
                row=dict(kind='train',step=step,epoch=epoch,cursor=cursor,grad_norm=float(norm),
                         **{k:float(v.detach()) for k,v in terms.items()},
                         peak_cuda_allocated_mb=torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else 0.)
                elapsed=time.monotonic()-update_started
                row.update(update_seconds=elapsed,data_wait_seconds=data_wait_seconds,
                           strokes_per_second=len(batch_indices)/max(elapsed,1e-9))
                log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
                if cursor==0 and epoch%config['eval_every_epochs']==0:
                    save()
                    validate(log)
                elif step%config['checkpoint_every']==0 or cursor==0:save()
            # A step limit does not trigger an extra, partial-epoch validation.
            save()
        reason=('early_stopping' if stopper.should_stop else
                'max_steps' if config['max_steps'] and step>=config['max_steps'] else 'epochs')
        status=dict(step=step,epoch=epoch,cursor=cursor,device=str(device),seconds=time.monotonic()-start,
                    best_selection_score=best, selection_metric=selection_metric,
                    best_val_free_iou=best if selection_metric=='free_trajectory_iou' else None,last_val_teacher_forced_loss=last_val_loss,last_evaluated_epoch=last_evaluated_epoch,
                    parameters=sum(p.numel() for p in model.parameters()),reason=reason,
                    early_stopping_monitor='1-'+selection_metric,early_stopping=stopper.state_dict())
        (output/'training_status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status),flush=True)
        if config.get('final_test',False) and reason in ('epochs','early_stopping'):
            if not (output/'best.pt').exists():raise ValueError('no validated best checkpoint; final test requires at least one scheduled validation')
            test_output=output/'test_best'
            ck=torch.load(output/'best.pt',map_location=device,weights_only=False)
            existing=json.loads((test_output/'summary.json').read_text()) if (test_output/'summary.json').exists() else {}
            if existing.get('checkpoint_step')!=ck['step']:
                model.load_state_dict(ck['model'])
                test=SingleStrokeDataset(catalog,'test',config['model']['max_points'])
                report=evaluate_split(model,test,device,config,fresh_evaluation_path(test_output),visualization_ids(test,config['visualize_characters']))
                report.update(checkpoint=str(output/'best.pt'),checkpoint_epoch=ck['epoch'],checkpoint_step=ck['step'],test_used_for_model_selection=False)
                (test_output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    finally:catalog.close()


if __name__=='__main__':main()
