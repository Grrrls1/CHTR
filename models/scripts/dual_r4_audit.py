"""Post-hoc error decomposition on CASIA/M_CASIA. No changes to predictions."""
import sys
from pathlib import Path
import book_refine as r
import dual_r4_masks as src
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out,dest = map(Path,sys.argv[1:3])
mid,domain = 'M_CASIA','CASIA'
df = pd.read_csv(out/'CASIA_M_CASIA.csv')
a,b = [df[df.method==k].set_index('sample_id') for k in ('A','R4')]
delta = b.image_char_iou-a.image_char_iou
samples = [delta.idxmax(),(delta-delta.median()).abs().idxmin(),delta.idxmin()]
quartile = pd.qcut(a.image_char_iou,4,labels=False)+1
cfg = src.config()
cat = src.old.make_catalog(cfg['domains'][domain]['config'])
ident = src.old.identity(cfg,mid,domain)
rows = []
fig,axes = plt.subplots(3,5,figsize=(11,8.2))
fig.subplots_adjust(top=.84,left=.025,right=.98,bottom=.075,hspace=.32,wspace=.08)
fig.text(.04,.93,'CASIA model on CASIA    /    why the mean can hide regressions',fontsize=16,weight='bold')
fig.text(.04,.88,'Largest, median and smallest gains.   Orange = missing ink    /    Teal = excess ink')
for sid in a.index:
    im = cat.character_assets(sid)[0]
    fg = cv2.threshold(im,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
    orig = r.c.paths_from(src.original(mid,domain,sid,ident))
    new = r.c.read_json(out/'scores'/domain/mid/(r.c.digest(sid)+'.json'))['refined']
    diag = dict(sample_id=sid,quartile=quartile[sid],gain=delta[sid],ink=fg.sum())
    panels = [im]
    errors = []
    for label,paths,d in [('A',orig,a),('R4',new,b)]:
        ps = [np.asarray(p,np.float32) for p in paths]
        pm = r.c.masks_union([r.c.raster(p) for p in ps])
        assert abs(r.c.iou(fg,pm)-d.loc[sid,'image_char_iou'])<1e-7
        diag[label+'_image'] = d.loc[sid,'image_char_iou']
        diag[label+'_w'] = np.concatenate(ps)[:,2].mean()
        diag[label+'_missing'] = (fg&~pm).sum()
        diag[label+'_excess'] = (~fg&pm).sum()
        if sid in samples:
            rgb = np.full((256,256,3),255,np.uint8)
            rgb[fg&pm] = [25,44,65]
            rgb[fg&~pm] = [211,73,31]
            rgb[~fg&pm] = [0,137,136]
            panels.append(~pm)
            errors.append(rgb)
    rows.append(diag)
    if sid in samples:
        i = samples.index(sid)
        for j,x in enumerate(panels+errors):
            ax = axes[i,j]
            ax.imshow(x,cmap='gray')
            ax.axis('off')
            if not i:
                ax.set_title(['Input','Baseline','R4','Baseline error','R4 error'][j])
        axes[i,0].text(0,-.11,f"{sid}           {diag['A_image']:.4f}    →    {diag['R4_image']:.4f}          Δ {delta[sid]:+.4f}",transform=axes[i,0].transAxes)
cat.close()
fig.savefig(dest/'casia_audit.png',dpi=150)
table = pd.DataFrame(rows)
table.to_csv(dest/'casia_audit.csv',index=False,float_format='%.9g')
print(table.groupby('quartile').mean(numeric_only=True).round(5).to_string())
