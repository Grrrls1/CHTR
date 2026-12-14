"""Matched charts and same-character panels for the six R4 comparisons."""
from pathlib import Path
import sys
import book_refine as r
from dual_r4_masks import BASE
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

out,dest = map(Path,sys.argv[1:3])
M = ['M_CASIA','M_BOOK','M_TRANSFER']
domains = ['CASIA','BOOK']
navy,teal,rust = '#19324b','#00796d','#b04627'
plt.rcParams.update({'font.size':10,'text.color':navy,'axes.labelcolor':navy,'pdf.fonttype':42,
                     'axes.titlecolor':navy,'axes.spines.top':False,'axes.spines.right':False})
def finish(fig,name):
    fig.savefig(dest/(name+'.png'),dpi=150)
    fig.savefig(dest/(name+'.pdf'),dpi=240)
    plt.close(fig)


def chart(s,p):
    fig,axes = plt.subplots(1,2,figsize=(13,6.8))
    fig.subplots_adjust(top=.77,bottom=.19,left=.19,right=.94,wspace=.26)
    fig.text(.055,.91,'Joint XYW refinement across six model–domain pairs',size=21,weight='bold')
    fig.text(.055,.85,'HiWTR   /   frozen weights   /   five fixed samples of 100 images per domain',size=12)
    a,b = axes
    labels = []
    for i,(domain,model) in enumerate((d,m) for d in domains for m in M):
        y = 5-i
        labels.append(domain+'   ·   '+model)
        lo,hi = [s.loc[domain,model,k].image_char_iou for k in ('A','R4')]
        row = p.loc[domain,model]
        a.plot([lo,hi],[y,y],color='#9bb4bc',lw=3)
        for x,color,off,align in [(lo,navy,-.012,'right'),(hi,teal,.012,'left')]:
            a.plot(x,y,'o',color=color,ms=8)
            a.text(x+off,y,f'{x:.4f}',color=color,ha=align,va='center',size=10,weight='bold')
        b.plot([row.low,row.high],[y,y],lw=4,color=teal)
        b.plot(row.delta,y,'o',ms=8,color=teal)
        b.text(row.high+.005,y,f'{row.delta:+.4f}',va='center',weight='bold')
    for ax,title in zip(axes,['ImageCharIoU   /   five-list mean','R4 − baseline   /   unique images, 95% CI']):
        ax.set_ylim(-.6,5.6)
        ax.set_title(title,loc='left',pad=12,weight='bold',fontsize=12)
        ax.spines['left'].set_visible(False)
        ax.axhline(2.5,color='#b5c6cd')
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='x',alpha=.22)
    a.set_yticks(range(5,-1,-1),labels)
    a.set_xlim(.44,.98)
    b.set_yticks([])
    b.set_xlim(0,p.high.max()*1.38)
    fig.text(.19,.09,'●  Baseline',weight='bold',color=navy)
    fig.text(.31,.09,'●  R4',weight='bold',color=teal)
    fig.text(.61,.09,'Paired bootstrap, 2,000 draws per comparison')
    finish(fig,'dual_image_iou')


def examples(df):
    exp = r.g.Experiment(r.g.RUN,gpu=False)
    fig,ax = plt.subplots(2,7,figsize=(15,6.3))
    fig.subplots_adjust(left=.03,right=.97,top=.76,bottom=.13,hspace=.43,wspace=.06)
    fig.text(.03,.91,'One shared input per domain   /   before and after R4',size=19,weight='bold')
    fig.text(.03,.835,'The image nearest the median three-model gain is shown in each domain. Numbers are ImageCharIoU.',size=11)
    for i,domain in enumerate(domains):
        t = df[df.domain==domain].pivot(index='sample_id',columns=['model','method'],values='image_char_iou')
        gain = (t.xs('R4',axis=1,level=1)-t.xs('A',axis=1,level=1)).mean(axis=1)
        sid = (gain-gain.median()).abs().idxmin()
        image = exp.assets(domain,sid)[0]
        fg = cv2.threshold(image,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
        token = r.c.digest(sid)
        ax[i,0].imshow(image,cmap='gray')
        ax[i,0].set_title(domain,weight='bold')
        ax[i,0].text(.5,-.13,sid,transform=ax[i,0].transAxes,ha='center',size=9)
        for j,model in enumerate(M):
            initial = r.c.paths_from(r.c.read_json(BASE/'predictions'/model/domain/(token+'.json')))
            final = r.c.read_json(out/'scores'/domain/model/(token+'.json'))['refined']
            for h,(method,ps) in enumerate([('A',initial),('R4',final)]):
                canvas = r.c.masks_union([r.c.raster(np.asarray(p,np.float32)) for p in ps])
                score = t.loc[sid,(model,method)]
                assert abs(r.c.iou(fg,canvas)-score)<1e-7
                axis = ax[i,1+2*j+h]
                axis.imshow(~canvas,cmap='gray',vmin=0,vmax=1)
                color = teal if h else navy
                axis.set_title(model[2:]+' / '+method,color=color,weight='bold',size=10)
                axis.text(.5,-.13,f'{score:.4f}',transform=axis.transAxes,ha='center',weight='bold',color=color)
    for axis in ax.flat:
        axis.axis('off')
    exp.close()
    finish(fig,'matched_examples')


summary = pd.read_csv(dest/'summary.csv').set_index(['domain','model','method'])
paired = pd.read_csv(dest/'paired.csv').query("base=='A' and metric=='image_char_iou'").set_index(['domain','model'])
chart(summary,paired)
examples(pd.read_csv(dest/'per_image.csv'))
