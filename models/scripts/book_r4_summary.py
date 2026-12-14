"""Reconstruct repeat means and paired comparisons with historical methods."""
from pathlib import Path
import sys
import json
import shutil
import numpy as np
import pandas as pd

out,dest = map(Path,sys.argv[1:3])
reports = Path('models/reports')
prev = reports/'HiWTR_BOOK_图像引导轨迹精修_20261214_附件'
cr = reports/'CalliRewrite_预训练粗序列_双域抽样评估_20261123_附件'
m = Path('models/runs/start_noise_stage_cross/run_20261120_v1/manifests/BOOK')
cfg = json.loads((out/'protocol.json').read_text())
lists = {s:json.loads((m/f'seed_{s}.json').read_text())['ids'] for s in cfg['test']}
ids = sorted(set().union(*lists.values()))
K = json.loads((prev/'frozen_config.json').read_text())['keys']
D = K+['length','turn_rad','reversals','crossings','count_exact']
hist = pd.read_csv(prev/'per_image.csv')
r4 = pd.read_csv(out/'test.csv',float_precision='round_trip')
assert len(r4)==len(ids)==483 and set(r4.sample_id)==set(ids)
data = {k:hist[(hist.group==k)&(hist.split=='test')].set_index('sample_id').loc[ids] for k in ('A','C2','R2')}
data['R4'] = r4.set_index('sample_id').loc[ids]
data['CR'] = pd.read_csv(cr/'characters.csv').query("domain=='BOOK'").set_index('sample_id').loc[ids]
prior = pd.read_csv(prev/'repeats.csv')
draws = np.random.default_rng(20261214).integers(483,size=(2000,483))
repeats,summary,pairs = [],[],[]
for k,d in data.items():
    assert len(d)==483 and d[K].notna().all().all()
    fields = K if k=='CR' else D
    table = pd.DataFrame([d.loc[ls,K].mean() for ls in lists.values()],index=lists)
    for seed,row in table.iterrows():
        if k!='R4':
            original = prior[(prior.group==k)&(prior.seed==int(seed))].iloc[0]
            assert max(abs(row[x]-original[x]) for x in K)<1e-6
        repeats.append(dict(group=k,seed=seed,**row))
    summary.append(dict(group=k,scope='five_means',**table.mean(),**{x+'_sd':table[x].std() for x in K}))
    summary.append(dict(group=k,scope='unique',**d[fields].mean()))
    if k=='R4':
        continue
    for x in fields:
        diff = data['R4'][x]-d[x]
        lo,hi = np.percentile(diff.to_numpy()[draws].mean(1),[2.5,97.5])
        pairs.append(dict(base=k,metric=x,delta=diff.mean(),relative_pct=100*diff.mean()/d[x].mean(),
                          low=lo,high=hi,positive=(diff>1e-9).sum(),negative=(diff<-1e-9).sum(),
                          ties=(diff.abs()<=1e-9).sum()))
dest.mkdir(exist_ok=True,parents=True)
shutil.copyfile(out/'protocol.json',dest/'protocol.json')
for name,df in [('per_image',r4),('summary',pd.DataFrame(summary)),('paired',pd.DataFrame(pairs)),
                ('repeats',pd.DataFrame(repeats))]:
    df.to_csv(dest/f'{name}.csv',index=False,float_format='%.12g')
print(pd.DataFrame(summary).iloc[:,:13].round(6).to_string(index=False))
print(pd.DataFrame(repeats).pivot(index='seed',columns='group',values=K[0]).round(6))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig,axes = plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.1,bottom=.18,right=.97,top=.73,wspace=.32)
navy,teal = '#152e47','#007f74'
fig.text(.06,.9,'BOOK    /    ImageCharIoU with joint XYW refinement',color=navy,weight='bold',size=18)
fig.text(.06,.81,'Five fixed samples of 100 images each     •     483 unique images     •     Post-hoc evaluation',color=navy,size=11)
tab = pd.DataFrame(repeats).pivot(index='seed',columns='group',values=K[0])
for k,color in [('A','#93a3b2'),('CR','#c37a24'),('R2',navy),('R4',teal)]:
    axes[0].plot(range(5),tab[k],marker='o',lw=2,label=k,color=color)
axes[0].set_xticks(range(5),[s[-4:] for s in tab.index])
axes[0].set(xlabel='Seed suffix (2026xxxx)',ylabel='Mean ImageCharIoU')
axes[0].legend(frameon=False,ncol=4,loc='lower right',fontsize=9)
x = data['R4'][K[0]]-data['R2'][K[0]]
axes[1].hist(x,bins=28,color=teal,edgecolor='white')
axes[1].axvline(0,color=navy,ls='--')
axes[1].set(xlabel='ImageCharIoU difference   /   R4 − R2',ylabel='Unique images')
axes[1].text(.97,.94,f'{(x>0).sum()} improved\n{(x<0).sum()} declined',transform=axes[1].transAxes,ha='right',va='top',color=navy)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.2)
fig.savefig(dest/'image_iou.pdf')
fig.savefig(dest/'image_iou.png',dpi=160)

# Inspect the actual XY/W corrections, without choosing variants on test images.
import hashlib
audit = []
for sid in ids:
    key = hashlib.sha256(json.dumps(sid,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    record = json.loads((out/'test'/(key+'.json')).read_text())
    assert record['rows']['R4']['sample_id']==sid
    a,b = [np.concatenate(record['saved'][k]) for k in ['A','R4']]
    dw = b[:,2]-a[:,2]
    xy = np.linalg.norm(b[:,:2]-a[:,:2],axis=1)
    assert np.all(abs(dw)<=.2*np.abs(a[:,2])+1e-5) and xy.max()<3.0001
    audit.append(dict(sample_id=sid,points=len(dw),wider=(dw>0).sum(),narrower=(dw<0).sum(),
                      same=(dw==0).sum(),width_limit=np.isclose(abs(dw),.2*np.abs(a[:,2]),atol=1e-5).sum(),
                      avg_dw=dw.mean(),avg_abs_dw=abs(dw).mean(),avg_shift=xy.mean(),
                      delta_image_vs_R2=x.loc[sid]))
pd.DataFrame(audit).to_csv(dest/'width_audit.csv',index=False,float_format='%.10g')
v = hist[hist.split=='val'].pivot(index='sample_id',columns='group',values=K[0])
print('val R4 vs R3', (v.R4-v.R3).mean(), (v.R4>v.R3).sum())
