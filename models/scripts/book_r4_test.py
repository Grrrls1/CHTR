"""Independent post-hoc test of the previous val100 ImageCharIoU winner."""
from pathlib import Path
import csv
import sys
import os
import time
from multiprocessing import get_context
import book_refine as r

PREV = r.g.ROOT/'models/reports/HiWTR_BOOK_图像引导轨迹精修_20261214_附件'


def main(out):
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    p = r.c.read_json(PREV/'protocol.json')
    frozen = r.c.read_json(PREV/'frozen_config.json')
    assert r.c.digest(p)==frozen['identity']
    for name,h in p['sha256'].items():
        assert r.g.old.sha256_file(Path(__file__).parent/name)==h
    k = max(frozen['means'],key=lambda x:frozen['means'][x][0])
    assert k=='R4' and frozen['keys'][0]=='image_char_iou'
    r.g.exp = r.g.Experiment(r.g.RUN,gpu=False)
    assert r.g.exp.identity==p['source']
    m = r.g.RUN/'manifests/BOOK'
    val = r.c.read_json(m/'val100.json')['ids']
    lists = [r.c.read_json(m/f'seed_{s}.json')['ids'] for s in p['test']]
    ids = sorted(set().union(*lists))
    assert len(lists)==5 and all(len(set(x))==len(x)==100 for x in lists)
    assert len(ids)==483 and not set(ids)&set(val) and set(ids)==set(r.g.exp.ids('test','BOOK'))
    cfg = dict(post_hoc=True,prior_protocol=frozen['identity'],selected=k,
               primary='image_char_iou',val_mean=frozen['means'][k][0],
               test=p['test'],sha256=p['sha256'],steps=p['steps'],loss=p['loss'],lr=p['lr'],
               script=r.g.old.sha256_file(Path(__file__)))
    r.identity = r.c.digest(cfg)
    r.out = out
    if (out/'protocol.json').exists():
        assert r.c.read_json(out/'protocol.json')==cfg
    else:
        r.c.write_json(out/'protocol.json',cfg)
    with (PREV/'per_image.csv').open() as stream:
        old = {(x['sample_id'],x['group']):x for x in csv.DictReader(stream)}
    n = min(10,int(os.getenv('SLURM_CPUS_PER_TASK','1')),len(os.sched_getaffinity(0)))
    r.groups = ['A',k]
    for part,batch in [('val',val[:10]),('test',ids)]:
        r.split = part
        (out/part).mkdir(exist_ok=True)
        t = time.monotonic()
        rows = []
        with get_context('fork').Pool(n) as pool:
            for row in pool.imap(r.worker,batch,chunksize=1):
                for group in r.groups:
                    x = row[group]
                    if part=='val' or group=='A':
                        y = old[x['sample_id'],group]
                        assert all(abs(x[m]-float(y[m]))<1e-6 for m in r.g.KEYS)
                rows.append(row[k])
                if len(rows)%25==0 or len(rows)==len(batch):
                    print(part,len(rows),time.monotonic()-t,flush=True)
        r.c.write_csv(out/f'{part}.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
