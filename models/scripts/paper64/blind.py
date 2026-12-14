from common import *
import random,base64
from scipy.optimize import linear_sum_assignment
import itertools
F=OUT/'P5'
A=PUB/'P5'
def prepare():
    exp=g.Experiment(g.RUN,gpu=False)
    candidates=sorted(set(split['test_ids'])-set(pd.read_csv(HAND/'book483.csv').sample_id))
    bad=pd.read_csv(PUB/'P1/near_pairs.csv')
    bad=bad[bad.foreground_iou>.85]
    candidates=sorted(set(candidates)-set(bad.id1)-set(bad.id2))
    rng=random.Random(seed);rng.shuffle(candidates)
    poolrows=[]
    for sid in candidates[:900]:
        im,gt,m=exp.assets('BOOK',sid)
        ratio=(m.sum(0)>1).sum()/max(1,m.any(0).sum())
        poolrows.append(dict(sample_id=sid,n=len(gt),overlap=ratio,group='1-6' if len(gt)<=6 else '7-12' if len(gt)<=12 else '13+'))
    df=pd.DataFrame(poolrows)
    df['band']=np.where(df.overlap>df.groupby('group').overlap.transform('median'),'high','low')
    bins=list(df.groupby(['group','band']))
    selected=[];pilot=[]
    for i,(_,rows) in enumerate(bins):
        sub=list(rows.sample(n=16+int(i<4),random_state=seed+i).index)
        cut=2 if i<4 else 1
        pilot+=sub[:cut];selected+=sub[cut:]
    rng.shuffle(pilot);rng.shuffle(selected)
    d=df.loc[pilot+selected].copy()
    d['key']=[f'B{i:03d}' for i in range(1,101)]
    d['phase']=['pilot']*10+['main']*90
    assert d.sample_id.nunique()==100
    savecsv(A/'per_image.csv',d)
    savecsv(A/'summary.csv',d.groupby(['group','band','phase']).size().reset_index(name='n'))
    savecsv(A/'difficult.csv',df.drop(index=pilot+selected).nlargest(10,'overlap'))
    payload={}
    for k,sid in zip(d.key,d.sample_id):
        im=exp.assets('BOOK',sid)[0]
        payload[k]=base64.b64encode(cv2.imencode('.png',im)[1]).decode()
    exp.close()
    freeze(A/'protocol.json',dict(status='WAITING_HUMAN',seed=seed,pilot=10,main=90,source='BOOK test minus 483, exclude flagged pairs IoU>0.85',draw=900,sha=sha(A/'per_image.csv'),threshold=.5,short_px=3))
    c.write_json(A/'schema.json',dict(type='object',required=['annotator','samples'],properties={
        'annotator':{'type':'string'},'samples':dict(type='object',additionalProperties=dict(type='object',required=['status','strokes'],
        properties={'status':{'enum':['pending','complete','uncertain']},'strokes':dict(type='array',items=dict(type='object',required=['polygon','start','end','uncertain'],
        properties={'polygon':dict(type='array',minItems=3,items={'$ref':'#/$defs/point'}),'start':{'$ref':'#/$defs/point'},'end':{'$ref':'#/$defs/point'},'uncertain':dict(type='boolean')}))}))},
        **{'$defs':dict(point=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=255)))}))
    for who in ['A','B','adjudicated']:
        folder=F/who;folder.mkdir(exist_ok=True)
        empty=dict(annotator=who,samples={k:dict(status='pending',strokes=[]) for k in payload})
        c.write_json(folder/'blank.json',empty);c.write_json(A/(who+'_blank.json'),empty)
        html=(Path(__file__).parent/'blind.html').read_text().replace('__DATA__',json.dumps(payload)).replace('__EMPTY__',json.dumps(empty))
        (folder/'index.html').write_text(html)
        for name in ['guide.md','schema.json']:shutil.copyfile(A/name,folder/name)
        shutil.make_archive(str(F/who),'zip',folder)
    print('ready',len(d))
def match(a,b):
    # Input entries consist of binary raster, start, end and ambiguity flag.
    overlaps=np.array([[c.iou(x[0],y[0]) for y in b] for x in a]).reshape(len(a),len(b))
    rows,cols=linear_sum_assignment(-overlaps)
    matched=[(i,j) for i,j in zip(rows,cols) if overlaps[i,j]>=.5]
    confident=[(i,j) for i,j in matched if not a[i][3] and not b[j][3]]
    order=list(itertools.combinations(confident,2))
    start=[];end=[];direction=[];ties=short=0
    norm=np.linalg.norm
    for i,j in confident:
        p,q=a[i][1:3];u,v=b[j][1:3]
        start.append(norm(p-u));end.append(norm(q-v))
        if min(norm(p-q),norm(u-v))<3:short+=1;continue
        f=norm(p-u)+norm(q-v);rev=norm(p-v)+norm(q-u)
        if abs(f-rev)<1e-6:ties+=1;continue
        direction.append(f<rev)
    mean=lambda x:float(np.mean(x)) if x else None
    return dict(reference=len(a),pred=len(b),matched=len(matched),missing=len(a)-len(matched),extra=len(b)-len(matched),
        precision=len(matched)/len(b) if b else None,recall=len(matched)/len(a) if a else None,
        coverage=len(matched)/max(len(a),len(b),1),iou=mean([overlaps[i,j] for i,j in matched]),
        uncertain=len(matched)-len(confident),order_n=len(order),order=mean([(i-k)*(j-l)>0 for (i,j),(k,l) in order]),
        valid_endpoints=len(start),start=mean(start),end=mean(end),direction_n=len(direction),direction=mean(direction),short=short,ties=ties)
def human(d):
    for x in d['strokes']:
        mask=np.zeros((256,256),np.uint8)
        cv2.fillPoly(mask,[np.rint(x['polygon']).astype(np.int32)],1)
        yield mask>0,np.array(x['start']),np.array(x['end']),x['uncertain']
def score(files):
    exp=g.Experiment(g.RUN,gpu=False)
    annotations=[c.read_json(Path(f)) for f in files];assert len(annotations)==3
    assert [x['annotator'] for x in annotations]==['A','B','adjudicated']
    rows=[]
    for item in pd.read_csv(A/'per_image.csv').itertuples():
        im,gt,m=exp.assets('BOOK',item.sample_id)
        refs=[d['samples'][item.key] for d in annotations]
        auto=[(q,p[0,:2],p[-1,:2],False) for p,q in zip(gt,m)]
        for k,i,j in [('agreement',0,1),('auto',2,None)]:
            valid=refs[i]['status']=='complete' and (j is None or refs[j]['status']=='complete')
            rec=match(list(human(refs[i])),auto if j is None else list(human(refs[j]))) if valid else {}
            rows.append(dict(key=item.key,contrast=k,available=valid,**rec))
    exp.close()
    if not any(x['available'] for x in rows):raise ValueError('No completed human comparisons')
    savecsv(F/'human_metrics.csv',rows)
if __name__=='__main__':
    if len(sys.argv)==1:prepare()
    else:score(sys.argv[1:])
