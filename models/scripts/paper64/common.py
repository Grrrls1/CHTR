import os,sys,json,csv,hashlib,time,traceback,platform,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'models/scripts'))
import book_refine as r
import dual_r4_masks as src
from dual_r4_masks import old,BASE
import cv2,numpy as np,pandas as pd,torch
from PIL import Image,ImageDraw,ImageFont
from multiprocessing import get_context
g,c=r.g,r.c
reports=ROOT/'models/reports'
HAND=reports/'HiWTR_R4_论文补实验与图册交接_20261214'
DUAL=ROOT/'models/runs/book_refine/20261214_2042_dual'
DATA=reports/'HiWTR_R4双域三模型_20261214_附件'
OUT=ROOT/os.environ.get('PAPER_RUN','models/runs/paper_r4/20261214_2144')
PUB=ROOT/os.environ.get('PAPER_ART','models/reports/HiWTR_R4_论文补实验_20261214')
MOD=dict(C='M_CASIA',B='M_BOOK',T='M_TRANSFER')
sha=old.sha256_file
def fg(im):return cv2.threshold(im,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
def union(ps):return c.masks_union([c.raster(p) for p in ps])
def pack(m):return np.where(m,0,255).astype('uint8')
def savecsv(file,rows):pd.DataFrame(rows).to_csv(file,index=False,float_format='%.10g')
def pool(n=10):return get_context('fork').Pool(min(n,int(os.getenv('SLURM_CPUS_PER_TASK','1'))))
def init():
    global cfg,exp,ident,score,protocol
    cfg=src.config()
    exp=g.Experiment(g.RUN,gpu=False)
    protocol=c.read_json(DATA/'protocol.json')
    assert protocol['source']==exp.identity
    for name,h in protocol['hashes'].items():assert sha(ROOT/'models/scripts'/name)==h
    for m,w in protocol['weights'].items():
        for k,h in w.items():assert cfg['weights'][m][k]['sha256']==h
    for dom,h in protocol['manifests'].items():assert cfg['domains'][dom]['manifest_sha256']==h
    ident={(m,d):old.identity(cfg,m,d) for m in MOD.values() for d in cfg['domains']}
    score=pd.read_csv(DATA/'per_image.csv').set_index(['domain','model','sample_id','method']).sort_index()
def cached(dom,sid,code):
    m=MOD[code];key=c.digest(sid)
    rec=src.original(m,dom,sid,ident[m,dom])
    imgref=c.read_json(BASE/'image_reference_metrics_v1/per_character_cache'/m/dom/(key+'.json'))
    assert sha(BASE/'predictions'/m/dom/(key+'.json'))==imgref['source_prediction_sha256']
    res=c.read_json(DUAL/'scores'/dom/m/(key+'.json'))
    assert res['identity']==c.digest(protocol)
    assert all((x['domain'],x['sample_id'],x['model'])==(dom,sid,m) for x in res['rows'])
    ps=c.paths_from(rec);qs=[np.asarray(p,np.float32) for p in res['refined']]
    if code=='C':
        f=DUAL/'masks'/dom/(key+'.npz')
        with np.load(f,allow_pickle=False) as z:
            assert z['identity'].item()==ident[m,dom]
            masks=np.unpackbits(z['mask_bits'],axis=-1,count=256).astype(bool)
            starts=z['starts']
    else:
        st=m[2:]
        ins=exp.load_stage('test',dom,st,sid)
        masks=ins['masks'];starts=ins['starts']
        f=exp.stage_path('test',dom,st,sid).with_suffix('.npz')
    assert sha(f)==res['mask_sha256']
    assert len(ps)==len(qs)==len(masks)==len(rec['prediction']['point_states'])==len(starts)
    for u,v,w in zip(ps,qs,starts):
        assert u.shape==v.shape and np.array_equal(u[[0,-1]],v[[0,-1]])
        assert np.allclose(u[0],w*c.SCALE,rtol=0,atol=1e-5)
        assert np.isfinite(v).all() and np.isfinite(u).all() and (np.linalg.norm(u[:,:2]-v[:,:2],axis=1)<=3.0001).all()
    return ps,qs,masks,imgref
