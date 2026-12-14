from common import *
import common as z
from collections import Counter,defaultdict
from scipy.fft import dctn
def run():
    p=PUB/'P1'
    exp=g.Experiment(g.RUN,gpu=False);cat=exp.catalog('BOOK')
    sets={k:set(split[k+'_ids']) for k in ('train','val','test')}
    ids=set(pd.read_csv(HAND/'book483.csv').sample_id)
    job=ROOT/'models/runs/ordered_stroke_full/job_679/test_job_877'
    seen={json.loads(x)['sample_id'] for x in open(job/'characters.jsonl')}
    assert seen==sets['test'] and ids<=seen
    raw=ROOT/'data/chtr_mmah_lmdb/summary.json'
    srcfile=Path(c.read_json(raw)['manifest'])
    assert sha(srcfile)==c.read_json(raw.with_name('complete.json'))['signature']['manifest_sha256']
    crp=c.read_json(CR/'runs/pretrained_sampled_20261123/plan.json')
    for w in crp['weights']:assert sha(CR/'seq_extract/outputs/snapshot'/w['path'])==w['sha256']
    print('verified CR weights',flush=True)
    hist={}
    for line in open(srcfile):
        x=json.loads(line);sid=x['sample_id']
        hist[sid]=(x.get('image_sha256'),x.get('original_image_sha256'),x.get('original_image_path'),x['character'],x.get('stroke_count'),x.get('schema','unknown'))
    assert set(cat.rows)<=hist.keys()
    legacy=Path(c.read_json(ROOT/'data/chtr_mmah_lmdb_1915/summary.json')['source_manifest'])
    prev=[json.loads(l) for l in open(legacy)]
    shared=set(x['sample_id'] for x in prev)&set(hist)
    audit=[]
    for label,ss,why in [('train',sets['train'],'training'),('val',sets['val'],'development'),('test',seen,'full job877'),('other',set(hist)-cat.rows.keys(),'same source, previously filtered'),('legacy',set(x['sample_id'] for x in prev),'previous pipeline')]:
        audit.append(dict(pool=label,n=len(ss),classes=len({x.split('_')[1] for x in ss}),overlap483=len(ss&ids),reason=why,eligible=0))
    savecsv(p/'summary.csv',audit)
    freeze(p/'manifest.json',dict(ids=[],target=500,reason='no verified independent source',split_sha256=sha(splitfile),job877=sha(job/'characters.jsonl'),old483=sha(HAND/'book483.csv'),source=sha(srcfile),legacy_overlap=len(shared),weights={x['path']:x['sha256'] for x in crp['weights']}))
    freeze(p/'protocol.json',dict(status='BLOCKED',manifest=sha(p/'manifest.json'),primary='ImageCharIoU',seed=seed,bootstrap=2000,models=['T/A','T/R4','CR','B/A','B/R4'],pairs=['T/R4-T/A','T/R4-CR','T/R4-B/R4']))
    print(audit,len(shared))
    warm=list(np.random.default_rng(seed).choice(sorted(sets['val']-set(val)),10,replace=False))
    p6=OUT/'P6';p6.mkdir(exist_ok=True)
    freeze(PUB/'P6/manifest.json',dict(warm=warm,ids=val,rounds=3,steps=[0,1,2,5,10,20,40],split='BOOK val',seed=seed))
    for sid in warm+val:
        im=cat.character_assets(sid)[0]
        c.atomic_bytes(p6/'inputs'/(sid+'.png'),cv2.imencode('.png',im)[1].tobytes())
    print('timing prepared')
    names=['image','origin','crop']
    groups=[{} for _ in names]
    records=[]
    with cat._env().begin() as txn:
        for i,sid in enumerate(sorted(hist)):
            imhash,orig,path,ch,n,schema=hist[sid]
            cluster=[groups[k].setdefault(v,len(groups[k])) if v else -1 for k,v in enumerate((imhash,orig,path))]
            name=next((k for k,v in sets.items() if sid in v),'excluded')
            ph=''
            if name!='excluded':
                im=cv2.imdecode(np.frombuffer(txn.get(cat.rows[sid]['image_key'].encode()),np.uint8),0)
                co=dctn(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(float),norm='ortho')[:8,:8].ravel()
                ph=np.packbits(co>np.median(co[1:])).tobytes().hex()
            records.append([sid,name,ch,n,schema,*cluster,ph])
    d=pd.DataFrame(records,columns=['sample_id','pool','char','strokes','schema']+names+['phash'])
    d.to_csv(OUT/'P1/source_index.csv',index=False)
    rows=[]
    for k in names+['phash']:
        q=d[d[k]!=''] if k=='phash' else d[d[k]>=0]
        m=q.groupby(k).pool.agg(['size','nunique'])
        rows.append(dict(key=k,n=len(q),duplicates=(m['size']>1).sum(),multiple_pools=(m['nunique']>1).sum()))
    savecsv(p/'duplicates.csv',rows)
    d[d.pool=='test'].assign(selected483=lambda v:v.sample_id.isin(ids),exclusion='job877').drop(columns=['phash']).to_csv(p/'per_image.csv',index=False)
    print(rows)
    exp.close()
if __name__=='__main__':run()
