"""Summaries for paired dual-domain R4. Run from CHTR root."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd

out,dest = map(Path,sys.argv[1:3])
reports = Path('models/reports')
prior = pd.read_csv(reports/'HiWTR_三模型_双域逐次测试指标_20261121.csv')
refine = pd.read_csv(reports/'HiWTR_BOOK_R4追加测试_20261214_附件/per_image.csv').set_index('sample_id')
crdir = reports/'CalliRewrite_预训练粗序列_双域抽样评估_20261123_附件'
cr = pd.read_csv(crdir/'characters.csv')
cr_summary = pd.read_csv(crdir/'comparison_in_domain.csv')
manifest = Path('models/runs/sampled_cross_domain_test/run_20261120_n100/manifests')
cfg = json.loads((out/'existing.json').read_text())
assert cfg==json.loads((out/'recovered.json').read_text())
for name,h in cfg['hashes'].items():
    assert hashlib.sha256((Path('models/scripts')/name).read_bytes()).hexdigest()==h
I = 'image_char_iou'
K = [I,'aiou','ordered_trajectory_iou','ldtw_px']
W = ['aligned_xy_mae_px','aligned_width_mae_px','aligned_endpoint_l2_px','aligned_width_bias_px']
D = ['stroke_count_mae','count_exact','ordered_mask_iou','character_trajectory_iou']
motion = ['length','turn_rad','reversals','crossings']
M = ['M_CASIA','M_BOOK','M_TRANSFER']
stats,repeats,pairs,frames,strata,bench,changes = [],[],[],[],[],[],[]


def aggregate(d):
    result = d[K+D+motion].mean().to_dict()
    for name in W:
        result[name] = np.average(d[name],weights=d.aligned_strokes)
    return result


for domain,hashes in cfg['manifests'].items():
    lists = {}
    for seed,h in hashes.items():
        file = manifest/domain/f'seed_{seed}.json'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==h
        lists[int(seed)] = json.loads(file.read_text())['ids']
    ids = sorted(set().union(*lists.values()))
    n = len(ids)
    assert n=={'CASIA':500,'BOOK':483}[domain]
    draws = np.random.default_rng(cfg['seed']).integers(n,size=(cfg['bootstrap'],n))
    coarse = cr[cr.domain==domain].set_index('sample_id').loc[ids]
    assert len(coarse)==n
    crtable = pd.DataFrame([coarse.loc[ls,K].mean() for ls in lists.values()])
    oldcr = cr_summary[(cr_summary.domain==domain)&cr_summary.model.str.startswith('CalliRewrite')].iloc[0]
    for metric in K:
        assert abs(crtable[metric].mean()-oldcr[metric+'_mean'])<1e-6
    for model in M:
        df = pd.read_csv(out/f'{domain}_{model}.csv',float_precision='round_trip')
        assert len(df)==2*n and not df.duplicated(['method','sample_id']).any()
        assert (df.model==model).all() and (df.domain==domain).all() and df.notna().all().all()
        dfs = {k:df[df.method==k].set_index('sample_id').loc[ids] for k in ['A','R4']}
        a,b = dfs.values()
        frames.append(df)
        label = dict(domain=domain,model=model)
        np.testing.assert_array_equal(a[['predicted_strokes','true_strokes','aligned_endpoint_l2_px']],
                                      b[['predicted_strokes','true_strokes','aligned_endpoint_l2_px']])
        if domain=='BOOK' and model=='M_TRANSFER':
            np.testing.assert_allclose(b[K+W[:3]],refine.loc[ids,K+W[:3]],rtol=0,atol=1e-6)
        tabs = {}
        for method,d in dfs.items():
            table = pd.DataFrame([aggregate(d.loc[ls]) for ls in lists.values()],index=lists)
            tabs[method] = table
            if method=='A':
                hist = prior[(prior.model_id==model)&(prior.test_domain==domain)].set_index('seed')
                np.testing.assert_allclose(table[K+W+D],hist.loc[table.index,K+W+D],rtol=0,atol=1e-6)
            for seed,x in table.iterrows():
                repeats.append(dict(**label,method=method,seed=seed,**x))
            stats.append(dict(**label,method=method,**table.mean(),**{k+'_sd':v for k,v in table.std().items()}))
        delta = tabs['R4']-tabs['A']
        for metric in delta:
            changes.append(dict(**label,metric=metric,A=tabs['A'][metric].mean(),R4=tabs['R4'][metric].mean(),
                                change=delta[metric].mean(),positive_lists=(delta[metric]>0).sum(),
                                relative_pct=100*delta[metric].mean()/tabs['A'][metric].mean()
                                if tabs['A'][metric].mean()!=0 else None))
        for base,d in [('A',a),('CalliRewrite',coarse)]:
            for metric in (K if base!='A' else K+W+D+motion):
                diff = b[metric]-d[metric]
                lo,hi = np.percentile(diff.to_numpy()[draws].mean(axis=1),[2.5,97.5])
                pairs.append(dict(**label,base=base,metric=metric,n=n,delta=diff.mean(),low=lo,high=hi,
                                  positive=(diff>1e-9).sum(),negative=(diff<-1e-9).sum(),ties=(abs(diff)<=1e-9).sum()))
        for key,mask in [('count_match',a.count_exact==1),('count_mismatch',a.count_exact==0),
                         ('1-6',a.true_strokes<=6),('7-12',a.true_strokes.between(7,12)),('13+',a.true_strokes>12)]:
            if mask.any():
                strata.append(dict(**label,stratum=key,n=mask.sum(),A=a.loc[mask,I].mean(),R4=b.loc[mask,I].mean(),
                                   **{m+'_delta':(b.loc[mask,m]-a.loc[mask,m]).mean() for m in K}))
        seconds = []
        for sid in ids:
            token = hashlib.sha256(json.dumps(sid,ensure_ascii=False).encode()).hexdigest()
            row = json.loads((out/'scores'/domain/model/(token+'.json')).read_text())
            assert row['rows'][0]['sample_id']==sid
            seconds.append(row['seconds'])
        bench.append(dict(**label,n=n,mean_s=np.mean(seconds),median_s=np.median(seconds),p95_s=np.percentile(seconds,95)))
        print(domain,model,'baseline checked',flush=True)
assert len(repeats)==60 and sum(map(len,frames))==5898
dest.mkdir(exist_ok=True,parents=True)
(dest/'protocol.json').write_text((out/'existing.json').read_text())
for name,data in [('per_image',pd.concat(frames)),('summary',stats),('repeats',repeats),
                  ('paired',pairs),('changes',changes),('strata',strata),('timing',bench)]:
    pd.DataFrame(data).to_csv(dest/f'{name}.csv',index=False,float_format='%.10g')
print(pd.DataFrame(stats)[['domain','model','method']+K+W].round(6).to_string(index=False))
