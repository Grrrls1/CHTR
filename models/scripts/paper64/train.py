"""Matched short-budget training only on nested BOOK train groups."""
from common import *
from collections import defaultdict
import random,gc
from models.training.single_stroke import initialize_finetuning,to_device
from models.training.ordered_stroke import atomic_checkpoint
from models.datasets.ordered_stroke import OrderedStrokeDataset,collate_ordered_strokes
from models.datasets.single_stroke import SingleStrokeDataset,collate_single_strokes
from models.networks.ordered_stroke import OrderedStrokeModel
from models.networks.single_stroke import SingleStrokeModel
from models.losses.ordered_stroke import ordered_stroke_loss
from models.losses.single_stroke import single_stroke_loss

F=OUT/'P4';A=PUB/'P4'
sizes=(1,5,10,25,50,100)
seeds=(17,29,43)
configs=[c.read_json(ROOT/'models/configs'/f'calligraphy_{name}_stroke_finetune.json') for name in ['ordered','single']]
bs=[8,32]
eval_ids=list(np.random.default_rng(seed).choice(val,32,replace=False))

def manifests():
    table=pd.read_csv(OUT/'P1/source_index.csv').query("pool=='train'").set_index('sample_id')
    ids=set(split['train_ids']);assert set(table.index)==ids
    groups=[x for x in split['groups'] if x[0] in ids]
    mapping={sid:i for i,group in enumerate(groups) for sid in group}
    for col in ['origin','image','crop']:
        assert table.assign(group=[mapping[x] for x in table.index]).groupby(col).group.nunique().max()==1
    cats=defaultdict(list)
    for group in groups:cats[table.at[group[0],'char']].append(group)
    rows=[]
    for s in seeds:
        rng=random.Random(s)
        order=[]
        for ch,lst in cats.items():
            sub=lst.copy();rng.shuffle(sub)
            for i,item in enumerate(sub):
                order.append(((i+rng.random())/len(sub),item))
        order.sort();flat=[sid for _,group in order for sid in group]
        ends=np.cumsum([len(x) for _,x in order])
        for pct in sizes:
            n=int(ends[np.abs(ends-len(ids)*pct/100).argmin()])
            batch=sorted(flat[:n]);sel=table.loc[batch]
            path=F/f'{s}_{pct}.json'
            freeze(path,dict(seed=s,pct=pct,ids=batch))
            rows.append(dict(seed=s,pct=pct,samples=n,classes=sel.char.nunique(),missing=table.char.nunique()-sel.char.nunique(),strokes=int(sel.strokes.sum()),sha256=sha(path)))
    savecsv(A/'manifests.csv',rows)
    freeze(A/'design.json',dict(seeds=list(seeds),fractions=list(sizes),split=sha(splitfile),val=eval_ids,
        d=64,caps=[64,400],batch=bs,learning_rates=[x['learning_rate'] for x in configs],augment=False,
        optimizer='AdamW',schedule='constant',clip=1,init=[x['init_checkpoint_sha256'] for x in configs],
        source_updates=[151632,1120224],script=sha(Path(__file__))))
    print('manifest rows',len(rows))

def batches(n,batch,s,steps):
    rng=np.random.default_rng(s)
    data=[]
    for i in range(steps):
        if len(data)<batch:data+=rng.permutation(n).tolist()
        yield data[:batch]
        data=data[batch:]

def fit(cat,folder,b,t,s,steps,trial):
    cfg=configs[b]
    name=['stroke','point'][b]
    torch.manual_seed(s+100*b);np.random.seed(s);random.seed(s)
    cls=[OrderedStrokeModel,SingleStrokeModel][b]
    model=cls(**cfg['model'])
    if t=='T':
        initialize_finetuning(model,cfg,training_mode=cfg['training_mode'],capacity_key=['max_strokes','max_points'][b])
    model=model.cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=0.)
    ds=[OrderedStrokeDataset,SingleStrokeDataset][b](cat,'train',[64,400][b])
    collate=[collate_ordered_strokes,collate_single_strokes][b]
    signature=c.digest([cfg,cat.split['train_ids'],s,steps,t,bs[b],sha(Path(__file__))])
    state=folder/f'{name}.pt'
    def restore():
        ck=torch.load(state,map_location='cpu',weights_only=False)
        assert ck['signature']==signature
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['cuda'])
        return ck['step'],ck['history']
    start,history=restore() if state.exists() else (0,[])
    ticks=[steps//2,steps]
    if start==steps:return
    dl=torch.utils.data.DataLoader(ds,batch_sampler=list(batches(len(ds),bs[b],s,steps))[start:],
        collate_fn=collate,num_workers=2,prefetch_factor=2,pin_memory=True,generator=torch.Generator().manual_seed(s))
    since=time.monotonic()
    for step,batch in enumerate(dl,start+1):
        data=to_device(batch,'cuda:0');opt.zero_grad(set_to_none=True)
        if b==0:
            pred=model(data['images'],data['history_masks'],data['history_active'])
            loss,_=ordered_stroke_loss(pred,data,cfg['loss_weights'],cfg['auxiliary_weight'])
        else:
            pred=model(data['images'],data['history'],data['active'])
            loss,_=single_stroke_loss(pred,data,cfg['width_weight'],cfg['valid_weight'])
        assert torch.isfinite(loss)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([step,float(loss.detach()),float(norm)])
        del data,pred,loss
        if step in ticks or step%64==0:
            atomic_checkpoint(state,dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),
                step=step,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),history=history))
            if step in ticks:atomic_checkpoint(folder/f'{name}_{step}.pt',model.state_dict())
            if trial and step==ticks[0]:
                assert restore()[0]==step
                print('restored',name,step)
            print(folder.name,name,step,history[-1][1],round(time.monotonic()-since,2),flush=True)
    savecsv(folder/f'{name}.csv',[dict(step=x,loss=y,norm=v) for x,y,v in history])

def evaluate(cat,folder,step,ids):
    sm,pm=[cls(**cfg['model']).cuda().eval() for cls,cfg in zip([OrderedStrokeModel,SingleStrokeModel],configs)]
    for model,name in [(sm,'stroke'),(pm,'point')]:
        model.load_state_dict(torch.load(folder/f'{name}_{step}.pt',map_location='cpu',weights_only=True))
    rows=[]
    for sid in ids:
        im,pt,off,gm=cat.character_assets(sid)
        gt=[pt[i:j] for i,j in zip(off,off[1:])]
        with torch.inference_mode():
            x=torch.from_numpy(im.astype(np.float32)[None,None]/255).cuda()
            inst=sm.generate(x,max_strokes=64,threshold=.5)
            ps,states,ins=decode(pm,x,inst)
        m=metrics(im,gt,gm,ps,states,ins)
        rows.append(dict(sample_id=sid,step=step,**m))
    savecsv(folder/f'val_{step}.csv',rows)
    print(folder.name,step,'validation',len(rows),np.mean([x['image_char_iou'] for x in rows]),flush=True)

def run(trial,jobs):
    gpu()
    if trial:manifests()
    steps=4 if trial else c.read_json(A/'protocol.json')['steps']
    design=c.read_json(A/'design.json')
    assert design['script']==sha(Path(__file__))
    cat=old.make_catalog(configs[0])
    catalog=cat.split.copy()
    for s,pct,t in jobs:
        folder=F/(('pilot_' if trial else '')+f'{s}_{pct}_{t}')
        folder.mkdir(exist_ok=True)
        path=F/f'{s}_{pct}.json'
        assert pd.read_csv(A/'manifests.csv').query('seed==@s and pct==@pct').iloc[0].sha256==sha(path)
        cat.split=dict(catalog,train_ids=c.read_json(path)['ids'])
        for b in [0,1]:
            fit(cat,folder,b,t,s,steps,trial)
            gc.collect();torch.cuda.empty_cache()
        for n in [steps//2,steps]:
            if not (folder/f'val_{n}.csv').exists():evaluate(cat,folder,n,eval_ids[:4] if trial else eval_ids)
        cat.close()
    if trial:
        freeze(A/'pilot.json',dict(steps=steps,n=4,branches=['B','T'],resume_step=2,complete=True))
if __name__=='__main__':
    trial=sys.argv[1]=='pilot'
    jobs=[(17,10,t) for t in ['T','B']] if trial else [(int(s),pct,t) for s in sys.argv[1:] for pct in (10,100,1,5,25,50) for t in ['T','B']]
    run(trial,jobs)
