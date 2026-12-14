"""Prospective P1 adapter. No old predictions, manifests with independent IDs only."""
from common import *
from ablations import fixed,optimize
from stats import pair,I
def freeze_inputs(csvfile,dest):
    frame=pd.read_csv(csvfile,dtype=str,keep_default_na=False)
    assert len(frame)>0 and frame.sample_id.is_unique and frame.sha256.is_unique
    assert frame.origin_sha256.is_unique and frame.source_id.is_unique
    srcfile=Path(c.read_json(ROOT/'data/chtr_mmah_lmdb/summary.json')['manifest'])
    known=set();known_char=set()
    for line in open(srcfile):
        x=json.loads(line)
        known.update([x['sample_id'],x.get('image_sha256'),x.get('original_image_sha256')])
        known_char.add(x['character'])
    old_hash=set(pd.read_csv(OUT/'P1/source_index.csv',dtype=str).phash.dropna())
    entries=[]
    for row in frame.itertuples(index=False):
        assert row.char in known_char and row.provenance and row.schema_version and row.independence_review=='passed'
        assert row.sample_id not in known and row.sha256 not in known and row.origin_sha256 not in known
        imfile=(csvfile.parent/row.image).resolve()
        assert sha(imfile)==row.sha256
        im=cv2.imread(str(imfile),0);assert im.shape==(256,256)
        from scipy.fft import dctn
        co=dctn(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(float),norm='ortho')[:8,:8].ravel()
        ph=np.packbits(co>np.median(co[1:])).tobytes().hex()
        assert not any((int(ph,16)^int(h,16)).bit_count()<=4 for h in old_hash)
        old_hash.add(ph)
        token=hashlib.sha256(('BOOK:'+row.sample_id).encode()).hexdigest()
        img=dest/'inputs'/(token+'.png')
        c.atomic_bytes(img,cv2.imencode('.png',im)[1].tobytes())
        rec=dict(domain='BOOK',sample_id=row.sample_id,token=token,image=str(img.relative_to(dest)),image_sha256=sha(img))
        if row.reference:
            reference=csvfile.parent/row.reference
            target=dest/'ref'/(token+'.npz')
            c.atomic_bytes(target,reference.read_bytes())
            rec.update(ref=str(target.relative_to(dest)),ref_sha256=sha(target))
        entries.append(rec)
    freeze(dest/'test_samples.json',entries)
    plan=c.read_json(CR/'runs/pretrained_sampled_20261123/plan.json')
    plan['domains']={'BOOK':dict(unique_test=len(entries))};plan['repeats']=[]
    freeze(dest/'plan.json',plan)
    freeze(dest/'lock.json',dict(source=sha(csvfile),manifest=sha(dest/'test_samples.json'),plan=sha(dest/'plan.json'),
        weights=c.read_json(DATA/'protocol.json')['weights'],seed=seed,bootstrap=2000,
        diameter=c.read_json(PUB/'P3/protocol.json')['diameter'],hashes={p.name:sha(p) for p in list(Path(__file__).parent.glob('*.py'))+[Path(r.__file__),Path(g.__file__)]}))
def execute(dest,mode):
    lock=c.read_json(dest/'lock.json')
    assert sha(dest/'test_samples.json')==lock['manifest'] and sha(dest/'plan.json')==lock['plan']
    for path in list(Path(__file__).parent.glob('*.py'))+[Path(r.__file__),Path(g.__file__)]:
        assert lock['hashes'][path.name]==sha(path)
    entries=c.read_json(dest/'test_samples.json')
    if mode=='infer':
        gpu()
        for code in ['T','B']:
            sm,pm=loadpair(MOD[code])
            for entry in entries:
                target=dest/code/(entry['token']+'.json')
                if target.exists():continue
                file=dest/entry['image'];assert sha(file)==entry['image_sha256']
                im=cv2.imread(str(file),0)
                with torch.inference_mode():
                    x=torch.from_numpy(im.astype(np.float32)[None,None]/255).cuda()
                    inst=sm.generate(x,max_strokes=64,threshold=.5)
                    ps,states,ins=decode(pm,x,inst)
                variants={'A':ps,'R4':ps}
                if ps:
                    ink=r.SoftInk(ps,ins['masks'],fg(im))
                    variants['R4']=ink.solve('R4',ps)
                    if code=='T':
                        variants.update(R2=ink.solve('R2',ps),R3=ink.solve('R3',ps),W=optimize(ink,ps,False),
                                        first=fixed(ps,None),global_w=fixed(ps,lock['diameter']))
                elif code=='T':variants.update({k:[] for k in ('R2','R3','W','first','global_w')})
                c.write_json(target,dict(terminated=ins['terminated'],truncated=ins['truncated'],variants={k:c.pack_prediction(q,states) for k,q in variants.items()}))
        return
    rows=[]
    from models.training.casia_benchmark_metrics import adaptive_iou
    for e in entries:
        assert sha(dest/e['image'])==e['image_sha256']
        im=cv2.imread(str(dest/e['image']),0)
        def add(method,q,states,stop,cut,extra=None):
            res=dict(sample_id=e['sample_id'],method=method,image_char_iou=c.iou(fg(im),union(q)),aiou=adaptive_iou(im,q)['aiou'],**(extra or {}))
            if 'ref' in e:
                assert sha(dest/e['ref'])==e['ref_sha256']
                with np.load(dest/e['ref']) as z:
                    gt=np.split(z['points'][:,:3],z['offsets'][1:-1])
                    res.update(metrics(im,gt,z['masks'],q,states,dict(masks=[],terminated=stop,truncated=cut)))
            rows.append(res)
        for code in ['T','B']:
            d=c.read_json(dest/code/(e['token']+'.json'))
            for k,rec in d['variants'].items():
                add(code+'/'+k,c.paths_from(dict(prediction=rec)),rec['point_states'],d['terminated'],d['truncated'])
        path=dest/'predictions/test'/(e['token']+'.npz')
        status=c.read_json(path.with_suffix('.json'))
        assert sha(path)==status['prediction_sha256'] and status['plan_sha256']==lock['plan']
        with np.load(path) as z:
            q=np.split(z['points_xyw_px'],z['stroke_offsets'][1:-1]) if len(z['points_xyw_px']) else []
            states=[dict(truncated=k=='selected_prefix_end',terminated=k!='selected_prefix_end') for k in z['end_reasons']]
            add('CR',q,states,status['character_terminated'],status['character_truncated'],dict(native_image_char_iou=c.iou(fg(im),z['native_canvas']>.5)))
    df=pd.DataFrame(rows)
    savecsv(dest/'per_image.csv',df);df.groupby('method').mean(numeric_only=True).to_csv(dest/'summary.csv')
    savecsv(dest/'paired.csv',pair(df,[('T/R4',k) for k in ['T/A','CR','B/R4','T/R3','T/W']]+[('T/R3','T/R2'),('T/A','T/first'),('T/A','T/global_w')]))
if __name__=='__main__':
    mode=sys.argv[1];dest=Path(sys.argv[2]).resolve()
    if mode=='freeze':
        assert not dest.exists()
        freeze_inputs(Path(sys.argv[3]),dest)
    elif mode in ('infer','score'):execute(dest,mode)
    else:raise ValueError(mode)
