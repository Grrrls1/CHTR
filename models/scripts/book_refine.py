"""No-training refinement of BOOK trajectories. See book_refine.slurm."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.scripts import evaluate_book_geometry as g
import time
import traceback
import os
from multiprocessing import get_context
import numpy as np
import cv2
import torch
from scipy.ndimage import convolve1d
from scipy.spatial import cKDTree

c = g.c
VAL = 'A C1 C2 C3 AC1 AC2 AC3 AC4 R1 R2 R3 R4 R5'.split()
GT = 'G0 G1 G2 G3'.split()
STEPS = 20
torch.set_num_threads(1)


def normals(p):
    i = np.arange(len(p))
    v = p[np.minimum(i+2,len(p)-1),:2].astype(float)-p[np.maximum(i-2,0),:2]
    n = v[:,::-1]*[-1,1]/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-10)
    n[[0,-1]] = 0
    return n


def adaptive(p, d, level):
    n = normals(p)
    limit = np.clip(.15*p[:,2], .5, 3)
    shift = np.clip((n*d[:,:2]).sum(1), -limit, limit)
    if level>=2:
        i = np.arange(len(p))
        u = np.diff(p[:,:2].astype(float), axis=0)
        u /= np.maximum(np.linalg.norm(u, axis=1)[:,None],1e-8)
        bend = np.ones(len(p))
        bend[1:-1] = np.clip((u[1:]*u[:-1]).sum(1),0,1)**2
        shift *= bend*np.minimum(1,np.minimum(i,len(p)-1-i)/3)
    if level>=3:
        vec = convolve1d(n*shift[:,None], [1/9,2/9,3/9,2/9,1/9],axis=0,mode='nearest')
        shift = np.clip((vec*n).sum(1),-limit,limit)
        shift[~d.any(1)] = 0
    if level>=4:
        shift *= np.clip(1-2*np.abs(d[:,2])/np.maximum(p[:,2],.01),0,1)
    q = p.copy()
    q[:,:2] += n*shift[:,None]
    return q


class SoftInk:
    """Sparse differentiable union of variable-radius disks, shared by five solvers."""
    def __init__(self, paths, masks, fg):
        xyw = np.concatenate(paths)
        self.base = torch.tensor(xyw,dtype=torch.float32)
        self.n = torch.tensor(np.concatenate([normals(p) for p in paths]),dtype=torch.float32)
        self.sid = torch.tensor(np.repeat(np.arange(len(paths)),list(map(len,paths))))
        self.same = self.sid[1:]==self.sid[:-1]
        self.fg = torch.tensor(fg.ravel(),dtype=torch.float32)
        self.gtmask = torch.tensor(np.array(masks).reshape(len(paths),-1),dtype=torch.float32)
        # Each patch includes maximum displacement, width change and sigmoid tail.
        point, pixel = [], []
        for j,(x,y,w) in enumerate(xyw):
            r = int(np.ceil(.6*w+7))
            xx = np.arange(max(0,int(x)-r), min(256,int(x)+r+1))
            yy = np.arange(max(0,int(y)-r), min(256,int(y)+r+1))
            pix = (yy[:,None]*256+xx).ravel()
            pixel.append(pix)
            point.append(np.full(len(pix),j))
        self.pt = torch.tensor(np.concatenate(point))
        pix = torch.tensor(np.concatenate(pixel))
        self.x = (pix%256).float()
        self.y = (pix//256).float()
        self.sp, self.inv = torch.unique(self.sid[self.pt]*65536+pix,return_inverse=True)
        self.ix = self.sp%65536
        self.stroke = self.sp//65536
        self.target = self.gtmask.flatten()[self.sp]
        self.area = self.gtmask.sum(1)

    def losses(self, shift, dw, use_mask):
        offset = self.n*shift[:,None]
        xy = self.base[:,:2]+offset
        w = self.base[:,2]+dw
        dist = ((self.x-xy[:,0][self.pt]).square()+(self.y-xy[:,1][self.pt]).square()+1e-6).sqrt()
        z = torch.sigmoid((w[self.pt]*.5+.35-dist)/.55)
        stroke = z.new_zeros(len(self.sp)).scatter_reduce(0,self.inv,z,'amax')
        image = z.new_zeros(65536).scatter_reduce(0,self.ix,stroke,'amax')
        inter = (self.fg*image).sum()
        photo = 1-inter/(self.fg.sum()+image.sum()-inter+1e-6)
        mask = 0.
        if use_mask:
            a = z.new_zeros(len(self.area)).scatter_add(0,self.stroke,stroke*self.target)
            b = z.new_zeros(len(self.area)).scatter_add(0,self.stroke,stroke)
            mask = (1-a/(self.area+b-a+1e-6)).mean()
        anchor = offset.square().sum(1).mean()+.25*dw.square().mean()
        smooth = ((offset.diff(dim=0).square().sum(1)+.25*dw.diff().square())*self.same).sum()/self.same.sum().clamp_min(1)
        return photo,mask,anchor,smooth

    def solve(self, group, initial):
        start = torch.tensor(np.concatenate(initial))
        shift = ((start[:,:2]-self.base[:,:2])*self.n).sum(1)
        params = torch.stack([shift,torch.zeros_like(shift)]).requires_grad_()
        cap = .2*self.base[:,2].abs()*(self.n.square().sum(1)>.5)
        if group!='R4':
            cap.zero_()
        bounds = torch.stack([torch.full_like(shift,3.),cap])
        m,v = torch.zeros_like(params),torch.zeros_like(params)
        for step in range(1,STEPS+1):
            photo,mask,anchor,smooth = self.losses(*params,group in ('R3','R4','R5'))
            loss = photo+.35*mask+.004*anchor+(.0 if group=='R1' else .025)*smooth
            grad, = torch.autograd.grad(loss,params)
            with torch.no_grad():
                m.mul_(.9).add_(grad,alpha=.1)
                v.mul_(.999).addcmul_(grad,grad,value=.001)
                params.addcdiv_(m/(1-.9**step),(v/(1-.999**step)).sqrt()+1e-8,value=-.20)
                params.clamp_(-bounds,bounds)
        q = self.base.clone()
        q[:,:2] += params[0].detach()[:,None]*self.n
        q[:,2] += params[1].detach()
        return list(np.split(q.numpy(),np.cumsum(list(map(len,initial)))[:-1]))


def variants(paths, masks, fg, groups):
    """Only predicted XYW, predicted instance masks and Otsu input enter here."""
    d = [g.section(p,m)[0] for p,m in zip(paths,masks)]
    opt = None
    for k in groups:
        if k=='A' or not paths:
            yield k,paths
        elif k.startswith('C'):
            yield k,g.apply(paths,d,int(k[1]),0)
        elif k.startswith('AC'):
            yield k,[adaptive(p,v,int(k[2])) for p,v in zip(paths,d)]
        else:
            if opt is None:
                opt = SoftInk(paths,masks,fg)
            init = [adaptive(p,v,4) for p,v in zip(paths,d)] if k=='R5' else paths
            yield k,opt.solve(k,init)


def crossings(p):
    if len(p)<4:
        return 0
    a,b = p[:-1,:2].astype(float),p[1:,:2].astype(float)
    radius = np.linalg.norm(b-a,axis=1).max()
    ij = cKDTree((a+b)/2).query_pairs(radius,output_type='ndarray')
    i,j = ij[ij[:,1]-ij[:,0]>1].T
    def side(x,y):
        return np.cross(b[x]-a[x],a[y]-a[x])*np.cross(b[x]-a[x],b[y]-a[x])<0
    return int((side(i,j)&side(j,i)).sum())


def motion(paths):
    length,turns,flips,inter = 0.,[],0,0
    for p in paths:
        v = np.diff(p[:,:2].astype(float),axis=0)
        norm = np.linalg.norm(v,axis=1)
        length += norm.sum()
        u = v[norm>1e-6]/norm[norm>1e-6,None]
        angle = np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1))
        turns.extend(angle)
        flips += int((angle>2*np.pi/3).sum())
        inter += crossings(p)
    return dict(length=length,turn_rad=float(np.mean(turns)) if turns else 0.,
                reversals=flips,crossings=inter)


def diagnostics(gt,gm):
    parts = [g.section(p,m) for p,m in zip(gt,gm)]
    d = [x[0] for x in parts]
    count = sum(h['accepted'] for _,h in parts)
    total = sum(map(len,gt))
    off = sum(h['outside_mask'] for _,h in parts)
    diagnostics = dict(accepted=count,points=total,outside=off,
                       mid_gap=sum(np.linalg.norm(x[:,:2],axis=1).sum() for x in d)/max(count,1),
                       width_gap=sum(np.abs(x[:,2]).sum() for x in d)/max(count,1))
    for k,(limit,blend) in zip(GT,[(0,0),(2,0),(0,.25),(2,.25)]):
        yield k,g.apply(gt,d,limit,blend),diagnostics


def evaluate(sid):
    paths,states,inst,rec = g.load(split,sid)
    image,gt,gm = g.exp.assets('BOOK',sid)
    fg = cv2.threshold(image,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
    results = {}
    saved = {}
    def score(k,pred,base,diagnostic=None):
        assert len(pred)==len(base)
        for p,q in zip(base,pred):
            assert p.shape==q.shape and np.isfinite(q).all()
            assert np.array_equal(p[[0,-1]],q[[0,-1]])
            assert np.linalg.norm(q[:,:2]-p[:,:2],axis=1).max()<=3.0001
            if diagnostic is None:
                assert np.all(np.abs(q[:,2]-p[:,2])<=.2*np.abs(p[:,2])+1e-5)
                if k!='R4':
                    assert np.array_equal(q[:,2],p[:,2])
        ref = diagnostic is not None
        m = c.score_character(image,gt,gm,pred,[] if ref else states,
                              dict(masks=gm,truncated=False,terminated=False) if ref else inst)
        if k=='A':
            assert all(v==rec['metrics'][key] or abs(v-rec['metrics'][key])<=1e-5 for key,v in m.items())
        result = {key:m[key] for key in g.KEYS+['true_strokes','predicted_strokes','count_exact']}
        results[k] = dict(sample_id=sid,split=split,group=k,ink=int(fg.sum()),
                          **result,**motion(pred),**(diagnostic or {}))
        if split=='test' or k in ('G3','G1'):
            saved[k] = [p.tolist() for p in pred]
    for k,pred in variants(paths,inst['masks'],fg,groups):
        score(k,pred,paths)
    if split=='val':
        for k,pred,info in diagnostics(gt,gm):
            score(k,pred,gt,info)
    return results,saved


def worker(sid):
    path = out/split/(c.digest(sid)+'.json')
    for attempt in range(2):
        try:
            if not path.exists():
                rows,saved = evaluate(sid)
                c.write_json(path,dict(identity=identity,rows=rows,saved=saved))
            record = c.read_json(path)
            assert record['identity']==identity
            assert list(record['rows'])==groups+(GT if split=='val' else [])
            return record['rows']
        except Exception:
            print(sid,attempt,traceback.format_exc(),flush=True)
            if attempt:
                raise


def ranking(means):
    a = means['A']
    gain = {k:.5*(m[0]/a[0]+m[1]/a[1])-1 for k,m in means.items() if k in VAL}
    ok = [k for k in gain if means[k][0]>a[0] and means[k][1]>a[1]
          and means[k][2]>=a[2]-.002 and means[k][3]<=a[3]*1.01]
    order = sorted(ok,key=lambda k:(-gain[k],-means[k][0],-means[k][1],k))
    points = {k:np.array(means[k][:4])*[1,1,1,-1] for k in gain}
    frontier = [k for k,x in points.items() if not any(np.all(x<=y) and np.any(x<y) for y in points.values())]
    return dict(selected=order[0] if order else None,qualified=order,relative_gain=gain,pareto=frontier)


def run():
    global split,out,groups,identity
    if not __debug__:
        raise RuntimeError('Assertions required')
    out = Path(sys.argv[1])
    g.exp = g.Experiment(g.RUN,gpu=False)
    domain = g.exp.cfg['domains']['BOOK']
    lists = g.RUN/'manifests/BOOK'
    val = c.read_json(lists/'val100.json')['ids']
    tests = [c.read_json(lists/f'seed_{s}.json')['ids'] for s in domain['test_manifest_sha256']]
    test = sorted(set().union(*tests))
    assert len(val)==len(set(val))==100 and set(val)==set(domain['val_ids'])
    assert len(test)==483 and len(tests)==5 and all(len(set(x))==len(x)==100 for x in tests)
    assert set(test)==set(domain['test_ids']) and not set(val)&set(test)
    protocol = dict(source=g.exp.identity,sha256={Path(p).name:g.old.sha256_file(Path(p)) for p in [__file__,g.__file__]},
                    val=domain['val_manifest_sha256'],test=domain['test_manifest_sha256'],runtime=g.exp.cfg['runtime_versions'],
                    weights={k:g.exp.cfg['weights']['TRANSFER'][k]['sha256'] for k in ('stroke','point')},
                    validation=VAL,diagnostics=GT,steps=STEPS,lr=.2,loss=[1,.35,.004,.025],
                    primary=g.KEYS[:2],guardrails={'ordered_trajectory_iou':-.002,'ldtw_ratio':1.01},
                    score='mean relative gain over A, both positive; ties Image, AIoU then name',
                    bootstrap=2000,seed=20261214)
    identity = c.digest(protocol)
    def freeze(name,data):
        path = out/name
        if path.exists():
            assert c.read_json(path)==data
        else:
            c.write_json(path,data)
    freeze('protocol.json',protocol)
    n = min(10,int(os.environ.get('SLURM_CPUS_PER_TASK',1)),len(os.sched_getaffinity(0)))
    groups = VAL
    for split,ids in [('val',val),('test',test)]:
        (out/split).mkdir(exist_ok=True)
        print(split,groups,flush=True)
        t = time.monotonic()
        rows = []
        with get_context('fork').Pool(n) as pool:
            for chunk in [ids[:10],ids[10:]]:
                for row in pool.imap(worker,chunk,chunksize=1):
                    rows.append(row)
                    if len(rows)%10==0:
                        print(split,len(rows),round(time.monotonic()-t,2),flush=True)
        if split=='val':
            c.write_csv(out/'reference.csv',[r[k] for r in rows for k in GT])
        c.write_csv(out/f'{split}.csv',[r[k] for r in rows for k in groups])
        means = {k:[float(np.mean([r[k][m] for r in rows])) for m in g.KEYS] for k in groups}
        print(means,'seconds',time.monotonic()-t,flush=True)
        if split=='val':
            decision = ranking(means)
            freeze('frozen_config.json',dict(**decision,identity=identity,means=means,keys=g.KEYS))
            print(decision,flush=True)
            if not decision['selected']:
                break
            groups = list(dict.fromkeys(['A','C2',decision['selected']]))


if __name__=='__main__':
    run()
