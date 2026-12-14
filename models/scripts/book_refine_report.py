"""Verified paired statistics on frozen BOOK runs. Never selects on test."""
import sys
import shutil
from pathlib import Path

import book_refine as r
import numpy as np
import pandas as pd

out,dest = map(Path,sys.argv[1:3])
dest.mkdir(exist_ok=True,parents=True)
K = r.g.KEYS
D = K+['count_exact','length','turn_rad','reversals','crossings']
protocol = r.c.read_json(out/'protocol.json')
decision = r.c.read_json(out/'frozen_config.json')
assert r.c.digest(protocol)==decision['identity']
assert r.ranking(decision['means'])['selected']==decision['selected']
winner = decision['selected']
prev = r.g.ROOT/'models/reports/HiWTR_BOOK_几何校正实验_20261214_附件'
ref = r.g.ROOT/'models/reports/CalliRewrite_预训练粗序列_双域抽样评估_20261123_附件'
hist = pd.read_csv(prev/'per_image.csv')
lists = {s:r.c.read_json(r.g.RUN/f'manifests/BOOK/seed_{s}.json')['ids'] for s in protocol['test']}
val = r.c.read_json(r.g.RUN/'manifests/BOOK/val100.json')['ids']
test = sorted(set().union(*lists.values()))
frames,summary,pairs,strata,repeats = [],[],[],[],[]


def paired(split,group,base,d,b,draws):
    for m in (K if 'CR' in (group,base) else D):
        diff = d[m]-b[m]
        low,high = np.percentile(diff.to_numpy()[draws].mean(1),[2.5,97.5])
        pairs.append(dict(split=split,group=group,base=base,metric=m,delta=diff.mean(),
                          percent=100*diff.mean()/b[m].mean() if b[m].mean()!=0 else None,
                          low=low,high=high,positive=(diff>0).sum(),negative=(diff<0).sum(),
                          equal=(diff==0).sum()))


for split,ids,groups in [('reference',val,r.GT),('val',val,r.VAL),
                         ('test',test,list(dict.fromkeys(['A','C2',winner])))]:
    if split=='test' and not winner:
        continue
    df = pd.read_csv(out/f'{split}.csv',float_precision='round_trip')
    assert len(df)==len(ids)*len(groups) and df[D].notna().all().all()
    assert not df.duplicated(['group','sample_id']).any()
    data = {k:df[df.group==k].set_index('sample_id').loc[ids] for k in groups}
    base = data[groups[0]]
    draws = np.random.default_rng(20261214).integers(len(ids),size=(2000,len(ids)))
    if split=='reference':
        (dest/'reference.csv').write_text((out/'reference.csv').read_text())
        quality = pd.qcut(base.image_char_iou,4,labels=['q1','q2','q3','q4'])
        assert (base.ldtw_px==0).all()
        np.testing.assert_allclose(base.image_char_iou,hist.query("split=='val' and group=='A'").set_index('sample_id').loc[ids].ref_image)
    else:
        frames.append(df)
        for name,key in [('A','A'),('C','C2')]:
            old = hist[(hist.group==name)&(hist.split==split)].set_index('sample_id').loc[ids]
            np.testing.assert_allclose(data[key][K],old[K],atol=1e-6,rtol=0)
        for k,d in data.items():
            assert (d.predicted_strokes==base.predicted_strokes).all()
            assert (d.aligned_endpoint_l2_px==base.aligned_endpoint_l2_px).all()
            if split=='val':
                np.testing.assert_allclose(d[K].mean(),decision['means'][k])
    if split=='test':
        cr = pd.read_csv(ref/'characters.csv').query("domain=='BOOK'").set_index('sample_id')
        assert cr.index.is_unique and set(cr.index)==set(test)
        data['CR'] = cr.loc[ids]
        source = pd.read_csv(ref/'comparison_in_domain.csv').query("domain=='BOOK'")
        for k,d in data.items():
            results = pd.DataFrame([d.loc[ls,K].mean() for ls in lists.values()],index=lists)
            if k in ('A','CR'):
                row = source[source.model.str.startswith('HiWTR' if k=='A' else 'CalliRewrite')].iloc[0]
                for m in K[:4]:
                    assert abs(row[m+'_mean']-results[m].mean())<=1e-5
                    assert abs(row[m+'_sd']-results[m].std())<=1e-5
            for seed,x in results.iterrows():
                repeats.append(dict(group=k,seed=seed,**x))
            summary.append(dict(split='five_means',group=k,n=5,**results.mean(),
                                **{m+'_sd':results[m].std() for m in K}))
    for k,d in data.items():
        fields = K if k=='CR' else D
        row = dict(split=split,group=k,n=len(d),**d[fields].mean())
        if split=='val':
            row.update(gain=decision['relative_gain'][k],qualified=k in decision['qualified'],
                       pareto=k in decision['pareto'])
        summary.append(row)
        if k!=groups[0]:
            paired(split,k,groups[0],d,base,draws)
        if split!='reference' and k not in ('C2','A','CR'):
            paired(split,k,'C2',d,data['C2'],draws)
        strata_masks = {'1-6':base.true_strokes<=6,'7-12':base.true_strokes.between(7,12),
                        '13+':base.true_strokes>12,'ink_low':base.ink<=base.ink.median(),
                        'ink_high':base.ink>base.ink.median()}
        if split=='reference':
            strata_masks.update({q:quality==q for q in quality.cat.categories})
        for label,mask in strata_masks.items():
            strata.append(dict(split=split,group=k,stratum=label,n=mask.sum(),**d.loc[mask,fields].mean(),
                               **{'delta_'+m:v for m,v in (d.loc[mask,K]-base.loc[mask,K]).mean().items()}))
    if split=='test':
        paired(split,winner,'CR',data[winner],data['CR'],draws)

for name,table in [('summary',pd.DataFrame(summary)),('per_image',pd.concat(frames)),
                   ('paired',pd.DataFrame(pairs)),('strata',pd.DataFrame(strata)),
                   ('repeats',pd.DataFrame(repeats))]:
    table.to_csv(dest/f'{name}.csv',index=False,float_format='%.12g')
for name in ('protocol.json','frozen_config.json'):
    shutil.copyfile(out/name,dest/name)
print(pd.DataFrame(summary)[['split','group']+D+['gain','qualified','pareto']].round(6).to_string(index=False))
