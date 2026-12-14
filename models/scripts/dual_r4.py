"""Run frozen R4 with the six original sampled HiWTR combinations."""
import hashlib
import os
from pathlib import Path
from multiprocessing import get_context
import sys
import time
import traceback
import book_refine as r
import dual_r4_masks as src
import cv2
import numpy as np

old = src.old
c = r.c
ROOT = old.ROOT
KEYS = r.g.KEYS+['aligned_width_bias_px','aligned_strokes','true_strokes','predicted_strokes',
                 'count_exact','stroke_count_mae','ordered_mask_iou','character_trajectory_iou']


def evaluate(mid,domain,sid):
    token = c.digest(sid)
    ident = identities[mid,domain]
    rec = src.original(mid,domain,sid,ident)
    source = src.BASE/'predictions'/mid/domain/(token+'.json')
    prior = c.read_json(src.BASE/'image_reference_metrics_v1/per_character_cache'/mid/domain/(token+'.json'))
    assert prior['source_prediction_sha256']==old.sha256_file(source)
    paths = c.paths_from(rec)
    pred = rec['prediction']
    states = pred['point_states']
    if mid=='M_CASIA':
        file = out/'masks'/domain/(token+'.npz')
        with np.load(file,allow_pickle=False) as z:
            assert z['identity'].item()==ident
            masks = np.unpackbits(z['mask_bits'],axis=-1,count=256).astype(bool)
            starts = z['starts']
    else:
        stage = mid[2:]
        inst = exp.load_stage('test',domain,stage,sid)
        file = exp.stage_path('test',domain,stage,sid).with_suffix('.npz')
        masks,starts = inst['masks'],inst['starts']
        assert inst['meta']['sample_id']==sid and inst['terminated']==pred['terminated']
    assert len(paths)==len(states)==len(starts)>0 and masks.shape==(len(paths),256,256)
    np.testing.assert_allclose(np.array([p[0] for p in paths]),starts*c.SCALE,rtol=0,atol=1e-5)
    inst = dict(masks=masks,terminated=pred['terminated'],truncated=pred['truncated'])
    image,gt,gm = exp.assets(domain,sid)
    assert hashlib.sha256(image.tobytes()).hexdigest()==prior['input_image_sha256']
    fg = cv2.threshold(image,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
    initial = c.score_character(image,gt,gm,paths,states,inst)
    for k in KEYS+['strict_sequence_mask50','empty_masks']:
        ref = prior[k] if k=='image_char_iou' else rec['metrics'][k]
        assert initial[k]==ref or abs(initial[k]-ref)<1e-6,(k,initial[k],ref)
    start = time.monotonic()
    refined = r.SoftInk(paths,masks,fg).solve('R4',paths)
    elapsed = time.monotonic()-start
    assert len(paths)==len(refined)
    for p,q in zip(paths,refined):
        assert np.isfinite(q).all() and p.shape==q.shape and np.array_equal(p[[0,-1]],q[[0,-1]])
        assert np.linalg.norm(p[:,:2]-q[:,:2],axis=1).max()<=3.0001
        assert (abs(p[:,2]-q[:,2])<=.2*abs(p[:,2])+1e-5).all()
    final = c.score_character(image,gt,gm,refined,states,inst)
    assert initial['aligned_endpoint_l2_px']==final['aligned_endpoint_l2_px']
    rows = [dict(domain=domain,model=mid,sample_id=sid,method=label,
                 **{k:m[k] for k in KEYS},**r.motion(ps))
            for label,m,ps in [('A',initial,paths),('R4',final,refined)]]
    return dict(identity=key,rows=rows,mask_sha256=old.sha256_file(file),seconds=elapsed,
                refined=[p.tolist() for p in refined])


def worker(task):
    mid,domain,sid = task
    path = out/'scores'/domain/mid/(c.digest(sid)+'.json')
    for attempt in range(2):
        try:
            if path.exists():
                result = c.read_json(path)
            else:
                result = evaluate(*task)
                c.write_json(path,result)
            assert result['identity']==key and result['rows'][0]['sample_id']==sid
            return result['rows']
        except Exception:
            print(task,traceback.format_exc(),flush=True)
            if attempt:
                raise


def main(folder,mode):
    global out,identities,key,exp
    if not __debug__:
        raise RuntimeError('Assertions required')
    out = folder
    assert mode in ('existing','recovered')
    cfg = src.config()
    exp = r.g.Experiment(r.g.RUN,gpu=False)
    p = c.read_json(ROOT/'models/reports/HiWTR_BOOK_R4追加测试_20261214_附件/protocol.json')
    for name,h in p['sha256'].items():
        assert old.sha256_file(Path(__file__).parent/name)==h
    weights = {mid:{k:w[k]['sha256'] for k in ['stroke','point']} for mid,w in cfg['weights'].items()}
    for mid in ('M_BOOK','M_TRANSFER'):
        for k,h in weights[mid].items():
            assert exp.cfg['weights'][mid[2:]][k]['sha256']==h
    identities = {(mid,domain):old.identity(cfg,mid,domain) for mid in cfg['weights'] for domain in cfg['domains']}
    protocol = dict(primary='image_char_iou',weights=weights,source=exp.identity,
                    manifests={d:v['manifest_sha256'] for d,v in cfg['domains'].items()},
                    hashes={**p['sha256'],**{Path(f).name:old.sha256_file(Path(f)) for f in (__file__,src.__file__)}},
                    steps=p['steps'],lr=p['lr'],loss=p['loss'],seed=20261214,bootstrap=2000)
    key = c.digest(protocol)
    header = out/(mode+'.json')
    if header.exists():
        assert c.read_json(header)==protocol
    else:
        c.write_json(header,protocol)
    for d,v in cfg['domains'].items():
        assert exp.cfg['domains'][d]['test_manifest_sha256']==v['manifest_sha256']
        assert exp.catalog(d).fingerprint==v['fingerprint']
    models = ['M_BOOK','M_TRANSFER'] if mode=='existing' else ['M_CASIA']
    n = min(16,int(os.getenv('SLURM_CPUS_PER_TASK','1')),len(os.sched_getaffinity(0)))
    with get_context('fork').Pool(n) as pool:
        for domain in ['CASIA','BOOK']:
            for mid in models:
                tasks = [(mid,domain,sid) for sid in cfg['domains'][domain]['union_ids']]
                rows = []
                t = time.monotonic()
                for batch in (tasks[:10],tasks[10:]):
                    for pair in pool.imap(worker,batch,chunksize=1):
                        rows.extend(pair)
                        count = len(rows)//2
                        if count==10 or count%50==0 or count==len(tasks):
                            print(mid,domain,count,round(time.monotonic()-t,2),flush=True)
                c.write_csv(out/f'{domain}_{mid}.csv',rows)
    exp.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
