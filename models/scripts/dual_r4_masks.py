"""Recover only missing M_CASIA masks on the original two test manifests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import os
import io
import time
import numpy as np
import torch
from models.scripts import evaluate_cross_domain_sampled as old

BASE = old.ROOT/'models/runs/sampled_cross_domain_test/run_20261120_n100'


def config():
    # Check every source present at freeze. Allow added files (including this adapter).
    for name,h in old.read_json(BASE/'code_revision.json')['source_sha256'].items():
        assert old.sha256_file(old.ROOT/name)==h,name
    cfg = old.read_json(BASE/'config.json')
    cfg['_output'] = str(BASE.resolve())
    for w in cfg['weights'].values():
        for k in ('stroke','point'):
            assert old.sha256_file(w[k]['path'])==w[k]['sha256']
    for domain,d in cfg['domains'].items():
        assert old.sha256_file(old.ROOT/d['config']['split_file'])==d['split_sha256']
        ids = set()
        assert list(map(int,d['manifest_sha256']))==old.SEEDS
        for seed,h in d['manifest_sha256'].items():
            path = BASE/'manifests'/domain/f'seed_{seed}.json'
            assert old.sha256_file(path)==h
            batch = old.read_json(path)['ids']
            assert len(batch)==len(set(batch))==100
            ids.update(batch)
        assert ids==set(d['union_ids']) and len(ids)==len(d['union_ids'])=={'CASIA':500,'BOOK':483}[domain]
    return cfg


def original(mid,domain,sid,identity):
    row = old.cached_record(BASE/'predictions'/mid/domain/(old.digest(sid)+'.json'),identity,sid)
    assert row and row['metrics']['model_id']==mid and row['metrics']['test_domain']==domain
    return row


def main(out):
    assert os.environ['SLURM_JOB_ID'] and torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    cfg = config()
    mid = 'M_CASIA'
    w = cfg['weights'][mid]
    model,ck = old.load_stroke(w['stroke']['path'],'cuda:0')
    del ck
    model.eval()
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    for domain,d in cfg['domains'].items():
        ident = old.identity(cfg,mid,domain)
        cat = old.make_catalog(d['config'])
        assert cat.fingerprint==d['fingerprint']
        t = time.monotonic()
        for i,sid in enumerate(d['union_ids'],1):
            path = out/'masks'/domain/(old.digest(sid)+'.npz')
            if path.exists():
                continue
            image = cat.character_assets(sid)[0]
            x = torch.from_numpy(image.astype(np.float32)[None,None]/255).cuda()
            with torch.inference_mode():
                inst = model.generate(x,max_strokes=w['max_strokes'],threshold=.5)[0]
            pred = original(mid,domain,sid,ident)['prediction']
            starts = inst['starts'].cpu().numpy()
            np.testing.assert_allclose(starts*[255,255,256],np.array(pred['predicted_starts_xyw_px']).reshape(-1,3),rtol=0,atol=1e-5)
            assert bool(inst['truncated'])==pred['truncated'] and bool(inst['terminated'])==pred['terminated']
            masks = (inst['masks']>=.5).cpu().numpy()
            assert len(masks)==len(pred['point_states'])
            buf = io.BytesIO()
            np.savez_compressed(buf,mask_bits=np.packbits(masks,axis=-1),starts=starts,identity=ident)
            old.atomic_bytes(path,buf.getvalue())
            if i in (1,10,len(d['union_ids'])) or i%50==0:
                print(domain,i,round(time.monotonic()-t,2),flush=True)
        cat.close()


if __name__=='__main__':
    main(Path(sys.argv[1]))
