from common import *
import common as z
from models.scripts import evaluate_book_geometry as gb
# Parameterize only the permissions of the frozen projected optimizer.
def optimize(ink,paths,move=True,width=True,mask=True):
    v=torch.zeros((2,len(ink.base)),requires_grad=True)
    cap=.2*ink.base[:,2].abs()*(ink.n.square().sum(1)>.5)
    bound=torch.stack([torch.full_like(cap,3. if move else 0.),cap if width else torch.zeros_like(cap)])
    m,u=torch.zeros_like(v),torch.zeros_like(v)
    for j in range(1,21):
        photo,local,anchor,smooth=ink.losses(*v,mask)
        loss=photo+.35*local+.004*anchor+.025*smooth
        grad,=torch.autograd.grad(loss,v)
        with torch.no_grad():
            m.mul_(.9).add_(grad,alpha=.1)
            u.mul_(.999).addcmul_(grad,grad,value=.001)
            v.addcdiv_(m/(1-.9**j),(u/(1-.999**j)).sqrt()+1e-8,value=-.20)
            v.clamp_(-bound,bound)
            if not move:assert not v[0].any()
            if not width:assert not v[1].any()
    q=ink.base.clone()
    q[:,:2]+=v[0].detach()[:,None]*ink.n
    q[:,2]+=v[1].detach()
    return list(np.split(q.numpy(),np.cumsum(list(map(len,paths)))[:-1]))

def load(sid):
    ps,states,inst,rec=gb.load(part,sid)
    image,gt,gm=z.exp.assets('BOOK',sid)
    return ps,states,inst,image,gt,gm

def fixed(ps,w):
    out=[]
    for p in ps:
        q=p.copy();q[:,2]=w if w else p[0,2];out.append(q)
    return out

def search(sid):
    file=OUT/'P3/search'/(sid+'.json')
    if not file.exists():
        ps,_,_,im,gt,_=load(sid)
        f=fg(im)
        c.write_json(file,dict(scores=[c.iou(f,union(fixed(ps,w))) for w in range(1,65)],
                               cv=float(np.std(np.concatenate(gt)[:,2])/np.mean(np.concatenate(gt)[:,2]))))
    return c.read_json(file)

def work(sid):
    path=OUT/task/part/(sid+'.json')
    if path.exists():
        saved=c.read_json(path);assert saved['key']==key
        return saved['rows']
    ps,states,inst,im,gt,gm=load(sid)
    rows=[]
    if task=='P2':
        ink=r.SoftInk(ps,inst['masks'],fg(im))
        variants={'A':ps,'R2':ink.solve('R2',ps),'R3':ink.solve('R3',ps),
                  'W':optimize(ink,ps,False,True,True),'R4':ink.solve('R4',ps)}
        if sid in val[:10]:
            compare=optimize(ink,ps)
            for p,q in zip(compare,variants['R4']):np.testing.assert_array_equal(p,q)
    else:
        variants={'A':ps,'global':fixed(ps,diameter),'first':fixed(ps,None)}
    cv=float(np.std(np.concatenate(gt)[:,2])/np.mean(np.concatenate(gt)[:,2]))
    for k,q in variants.items():
        verify(ps,q,k)
        m=metrics(im,gt,gm,q,states,inst)
        if k in ['global','first','W']:
            for name in ('aiou','ldtw_px','count_exact','aligned_xy_mae_px','aligned_endpoint_l2_px'):
                assert m[name]==rows[0][name]
        if (part,sid,k) in history.index:
            h=history.loc[part,sid,k]
            assert all(abs(float(h[x])-m[x])<1e-6 for x in g.KEYS)
        a,b=np.concatenate(ps),np.concatenate(q)
        dw=b[:,2]-a[:,2]
        rows.append(dict(sample_id=sid,split=part,method=k,xy_hash=datahash(q),width_cv=cv,
                     points=len(dw),wider=int((dw>0).sum()),narrower=int((dw<0).sum()),same=int((dw==0).sum()),
                     at_limit=int(np.isclose(abs(dw),.2*abs(a[:,2]),atol=1e-5).sum()) if task=='P2' else None,**m))
    c.write_json(path,dict(key=key,rows=rows))
    return rows

def main():
    global part,task,history,diameter,key
    task=sys.argv[1];assert task in ('P2','P3')
    art=PUB/task
    init();gb.exp=z.exp
    hist=reports/'HiWTR_BOOK_图像引导轨迹精修_20261214_附件/per_image.csv'
    test=pd.read_csv(reports/'HiWTR_BOOK_R4追加测试_20261214_附件/per_image.csv')
    history=pd.concat([pd.read_csv(hist),test]).set_index(['split','sample_id','group']).sort_index()
    assert history.index.is_unique
    tests=sorted(pd.read_csv(HAND/'book483.csv').sample_id)
    assert len(tests)==483 and not set(val)&set(tests)
    part='val'
    spec=dict(version='5da8c2d',script=sha(Path(__file__)),task=task,weights=z.protocol['weights']['M_TRANSFER'],split='val100 regression + old BOOK483 exploratory',seed=seed,bootstrap=2000,source=z.exp.identity,ids_hash=c.digest([val,tests]),steps=20 if task=='P2' else 0)
    if task=='P3':
        with pool() as workers:results=workers.map(search,val,chunksize=1)
        means=np.mean([x['scores'] for x in results],axis=0)
        diameter=int(np.argmax(means)+1)
        spec.update(diameter=diameter,cv_median=float(np.median([x['cv'] for x in results])))
        savecsv(art/'curve.csv',[dict(w=i+1,image_char_iou=x) for i,x in enumerate(means)])
        print('frozen',diameter,spec['cv_median'],flush=True)
    freeze(art/'protocol.json',spec);key=c.digest(spec)
    for part,ids in [('val',val),('test',tests)]:
        rows=[]
        with pool() as workers:
            for sub in (ids[:4],ids[4:]):
                for i,v in enumerate(workers.imap(work,sub,chunksize=1),1):
                    rows.extend(v)
                    if i%20==0 or i==len(sub):print(part,len(rows),flush=True)
        savecsv(art/(part+'.csv'),rows)
    z.exp.close()
if __name__=='__main__':main()
