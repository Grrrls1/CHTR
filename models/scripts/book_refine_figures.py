"""Diagnostic plots and reference-only geometry audit for the frozen run."""
import sys
from pathlib import Path
import book_refine as r
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.training.casia_benchmark_metrics import centerline_mask

out,dest = map(Path,sys.argv[1:3])
winner = r.c.read_json(out/'frozen_config.json')['selected']
pred = pd.read_csv(dest/'per_image.csv')
gtrows = pd.read_csv(dest/'reference.csv')
r.g.exp = r.g.Experiment(r.g.RUN,gpu=False)
plt.rcParams.update({'font.size':10,'text.color':'#152f47','axes.titlecolor':'#152f47',
                     'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
ink = np.array([25,44,62],dtype=np.uint8)
warm = np.array([212,77,43],dtype=np.uint8)
cool = np.array([0,137,136],dtype=np.uint8)


def read_paths(split,sid,k):
    cache = r.c.read_json(out/split/(r.c.digest(sid)+'.json'))
    return [np.array(p,np.float32) for p in cache['saved'][k]]


def audit():
    rows = []
    for sid in gtrows.sample_id.unique():
        _,paths,gm = r.g.exp.assets('BOOK',sid)
        cross = gm.sum(0)>1
        for i,(p,m) in enumerate(zip(paths,gm)):
            d,h = r.g.section(p,m)
            x,y = np.rint(p[:,:2]).astype(int).T
            idx = np.arange(len(p))
            edge = np.minimum(idx,len(p)-1-idx)<3
            at_cross = cross[y,x]
            for region,select in [('all',idx>=0),('first_last_3',edge),('overlap',at_cross),
                                  ('other',~edge&~at_cross)]:
                if not select.any():
                    continue
                rows.append(dict(sample_id=sid,stroke=i,region=region,n=select.sum(),
                                 outside=(~m[y,x]&select).sum(),
                                 displacement=np.minimum(2,np.linalg.norm(d[select,:2],axis=1)).sum(),
                                 width_residual=np.abs(d[select,2]).sum()))
    pd.DataFrame(rows).to_csv(dest/'reference_regions.csv',float_format='%.7g',index=False)


def rgb(m):
    return np.where(m[...,None],ink,255).astype(np.uint8)


def error(fg,m):
    im = rgb(fg&m)
    im[fg&~m] = warm
    im[m&~fg] = cool
    return im


def cases(name,split,baseline,method,metric):
    table = gtrows if split=='val' else pred[pred.split=='test']
    a,b = [table[table.group==k].set_index('sample_id') for k in [baseline,method]]
    diff = b[r.g.KEYS]-a[r.g.KEYS]
    gains = diff[metric]
    samples = [gains.idxmax(),(gains-gains.median()).abs().idxmin(),gains.idxmin()]
    fig,axes = plt.subplots(3,7,figsize=(15,7.9))
    fig.subplots_adjust(left=.025,right=.98,bottom=.105,top=.83,hspace=.34,wspace=.055)
    title = 'Reference audit   /   validation' if split=='val' else 'Frozen prediction   /   test'
    fig.text(.025,.94,f'{title}     ·     {method} vs {baseline}',size=19,weight='bold')
    fig.text(.025,.896,'Largest, median and smallest change in '+metric+'     /     Error maps show missing ink in orange and excess in teal.',size=11)
    for i,sid in enumerate(samples):
        im,ref,gm = r.g.exp.assets('BOOK',sid)
        fg = cv2.threshold(im,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
        if split=='val':
            p,masks = ref,gm
        else:
            p = read_paths(split,sid,baseline)
            masks = r.g.load(split,sid)[2]['masks']
        q = read_paths(split,sid,method)
        ma,mb = [r.c.masks_union([r.c.raster(x) for x in paths]) for paths in [p,q]]
        assert abs(r.c.iou(fg,mb)-b.loc[sid,'image_char_iou'])<1e-8
        u,v = centerline_mask(p),centerline_mask(q)
        overlay = np.where(fg[...,None],205,255).astype(np.uint8).repeat(3,axis=2)
        overlay[u],overlay[v],overlay[u&v] = warm,cool,ink
        y,x = np.clip(np.unravel_index(cv2.boxFilter((u^v).astype('float32'),-1,(64,64),
                      borderType=cv2.BORDER_CONSTANT).argmax(),fg.shape),32,224)
        patch = overlay[y-32:y+32,x-32:x+32]
        for j,m in enumerate([im,rgb(r.c.masks_union(masks)),rgb(ma),rgb(mb),error(fg,ma),error(fg,mb),patch]):
            ax = axes[i,j]
            ax.imshow(m,cmap='gray',interpolation='nearest')
            if j==3:
                ax.add_patch(plt.Rectangle((x-32,y-32),64,64,fill=False,edgecolor='#df9b15',lw=1))
            ax.axis('off')
            if i==0:
                ax.set_title(['Input','Mask union',baseline,method,baseline+' error',method+' error','4× centerline'][j],weight='bold')
        info = '     '.join(f'{title} {diff.loc[sid,k]:+.5f}' for title,k in zip(['Image','AIoU','OrdIoU','LDTW'],r.g.KEYS))
        axes[i,0].text(.02,-.13,sid+'          '+info,transform=axes[i,0].transAxes,weight='bold')
    fig.text(.025,.025,f'Gold square marks crop.   Orange = {baseline} only     Teal = {method} only     Navy = shared centerline     Grey = input foreground')
    fig.savefig(dest/(name+'.png'),dpi=155)
    plt.close(fig)


audit()
cases('reference_cases','val','G0','G1','image_char_iou')
if winner:
    cases('image_cases','test','A',winner,'image_char_iou')
    cases('aiou_cases','test','A',winner,'aiou')
r.g.exp.close()

if winner:
    vals = pd.read_csv(dest/'summary.csv').query("split=='val'").set_index('group')
    pair = pd.read_csv(dest/'paired.csv').query("split=='test' and group==@winner and base=='A'").set_index('metric')
    fig = plt.figure(figsize=(13,7.3))
    navy,teal,red = '#152f47','#007e78','#c74420'
    fig.text(.055,.92,'Image-guided refinement of brush trajectories',fontsize=21,weight='bold')
    fig.text(.055,.86,'BOOK     /     HiWTR 64     /     Frozen network     /     '+winner+' selected on 100 validation images',fontsize=12)
    ax = fig.add_axes([.11,.16,.35,.57])
    fig.text(.078,.766,'Validation   ·   joint gain (%)',weight='bold',fontsize=13)
    table = vals.drop(index='A').sort_values('gain')
    y = np.arange(len(table))
    colors = [red if not q else teal if k==winner else '#7492a9' for k,q in table.qualified.items()]
    ax.barh(y,table.gain*100,color=colors,height=.64)
    ax.set_yticks(y,table.index)
    ax.set_xlim(0,5)
    ax.spines['left'].set_visible(False)
    for i,x in enumerate(table.gain):
        ax.text(x*100+.07,i,f'{100*x:.2f}',va='center',weight='bold',color=colors[i])
    fig.text(.073,.064,'Orange bars failed the OrdIoU constraint.',color=red)
    fig.text(.56,.766,'Test   ·   paired difference vs A   /   483 images',weight='bold',fontsize=13)
    for i,(k,name) in enumerate(zip(r.g.KEYS,['ImageCharIoU','AIoU','OrdIoU','LDTW (px)'])):
        ax = fig.add_axes([.56,.627-.153*i,.37,.065])
        row = pair.loc[k]
        ax.set_title(f'{name}    {row.delta:+.5f}    [{row.low:+.5f}, {row.high:+.5f}]',loc='left',weight='bold',fontsize=10)
        col = teal if i<2 else navy
        ax.axvline(0,color=navy,ls='--',lw=1)
        ax.plot([row.low,row.high],[0,0],color=col,lw=5)
        ax.plot(row.delta,0,'o',color=col,ms=9)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.locator_params(axis='x',nbins=5)
        ax.tick_params(labelsize=9)
        ax.margins(x=.13)
    fig.text(.56,.064,'95% bootstrap intervals     /     Higher IoU and lower LDTW are better.')
    for ext in ['pdf','png']:
        fig.savefig(dest/('overview.'+ext),dpi=170)
    plt.close(fig)
