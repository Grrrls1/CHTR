"""Summarize frozen BOOK results, with paired bootstrap on unique IDs."""
from pathlib import Path
import sys
import evaluate_book_geometry as g
import pandas as pd
import numpy as np

K = g.KEYS
out, dest = map(Path, sys.argv[1:3])
ref = g.ROOT/'models/reports/CalliRewrite_预训练粗序列_双域抽样评估_20261123_附件'
frozen = g.c.read_json(out/'frozen_config.json')
assert frozen['selected']=='C'
lists = {seed:g.c.read_json(g.RUN/f'manifests/BOOK/seed_{seed}.json')['ids']
         for seed in frozen['test_sha256']}
val = g.c.read_json(g.RUN/'manifests/BOOK/val100.json')['ids']
test = sorted(set().union(*lists.values()))
frames = []
summary, pairs, repeats, strata = [], [], [], []
for split, ids, groups in [('val',val,'ABCD'), ('test',test,'AC')]:
    df = pd.read_csv(out/f'{split}.csv',float_precision='round_trip')
    assert len(df)==len(ids)*len(groups) and df.baseline_max_error.max()<=1e-5
    frames.append(df)
    data = {k:df[df.group==k].set_index('sample_id').loc[ids] for k in groups}
    base = data['A']
    assert all(len(d)==len(ids) and d[K].notna().all().all() for d in data.values())
    if split=='test':
        source = pd.read_csv(ref/'comparison_in_domain.csv').query("domain=='BOOK'")
        cr = pd.read_csv(ref/'characters.csv').query("domain=='BOOK'").set_index('sample_id')
        assert cr.index.is_unique and set(cr.index)==set(ids)
        data['CR'] = cr.loc[ids]
        for k,d in data.items():
            values = pd.DataFrame([d.loc[ls,K].mean() for ls in lists.values()],index=lists)
            if k in ('A','CR'):
                row = source[source.model.str.startswith('HiWTR' if k=='A' else 'CalliRewrite')].iloc[0]
                for m in K[:4]:
                    assert abs(row[m+'_mean']-values[m].mean())<=1e-5
                    assert abs(row[m+'_sd']-values[m].std())<=1e-5
            for seed,r in values.iterrows():
                repeats.append(dict(group=k, seed=seed, **r))
            summary.append(dict(split=split,group=k,scope='five_means',n=5,
                                **values.mean(), **{m+'_sd':values[m].std() for m in K}))
    draws = np.random.default_rng(20261214).integers(len(ids),size=(2000,len(ids)))
    for k,d in data.items():
        assert d[K].notna().all().all()
        stats = dict(split=split,group=k,scope='unique',n=len(d),**d[K].mean())
        if k!='CR':
            stats.update(score_s=d.score_s.sum(), shared_prep_s=d.prep_s.sum(),
                         **{x+'_rate':d[x].sum()/d.points.sum() for x in g.REASONS+['changed']})
        summary.append(stats)
        for label,mask in {
            'strokes_1_6':base.true_strokes<=6,'strokes_7_12':base.true_strokes.between(7,12),
            'strokes_13_plus':base.true_strokes>12,'ink_low':base.ink_px<=base.ink_px.median(),
            'ink_high':base.ink_px>base.ink_px.median(),'count_exact':base.count_exact==1,
            'count_mismatch':base.count_exact==0,'mask_low':base.mask_image<=base.mask_image.median(),
            'mask_high':base.mask_image>base.mask_image.median()
        }.items():
            strata.append(dict(split=split,group=k,stratum=label,n=mask.sum(),
                               **d.loc[mask,K].mean(), **{'delta_'+m:v for m,v in
                               (d.loc[mask,K]-base.loc[mask,K]).mean().items()}))
    contrasts = [('B','A'),('C','A'),('D','A'),('D','C'),('D','B')] if split=='val' else [
        ('C','A'),('C','CR'),('A','CR')]
    for k,b in contrasts:
        for m in K:
            x = data[k][m]-data[b][m]
            lo,hi = np.percentile(x.to_numpy()[draws].mean(1),[2.5,97.5])
            pairs.append(dict(split=split,contrast=k+'-'+b,metric=m,delta=x.mean(),
                              percent=100*x.mean()/data[b][m].mean(),low=lo,high=hi,
                              positive=(x>0).sum(),negative=(x<0).sum(),equal=(x==0).sum()))
    print(split,base[['mask_image','ref_image','ordered_mask_iou','count_exact','ink_px','points',
                      'baseline_max_error','empty_output']].agg(['mean','median','max','sum']).to_string())
sens = pd.read_csv(out/'sensitivity/val.csv')
for k,d in sens.groupby('group'):
    assert len(d)==100 and set(d.sample_id)==set(val)
    summary.append(dict(split='val', group=k, scope='sensitivity', n=100, **d[K].mean()))
for name,table in [('summary',pd.DataFrame(summary)),('paired',pd.DataFrame(pairs)),
                   ('strata',pd.DataFrame(strata)),('per_image',pd.concat(frames)),
                   ('sensitivity',sens),('repeats',pd.DataFrame(repeats))]:
    table.to_csv(dest/f'{name}.csv',index=False)
