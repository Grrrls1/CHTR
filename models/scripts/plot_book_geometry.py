"""Poster panels from measured test trajectories, without exporting raw samples."""
import sys
from pathlib import Path
import evaluate_book_geometry as g
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from models.training.casia_benchmark_metrics import centerline_mask

dest = Path(sys.argv[1])
df = pd.read_csv(dest/'per_image.csv').query("split=='test'").set_index('sample_id')
a, c = [df[df.group==k] for k in 'AC']
delta = c[g.KEYS]-a[g.KEYS]
gain = delta.image_char_iou
g.exp = g.Experiment(g.RUN, gpu=False)
navy = '#162842'
teal = '#007E76'
orange = '#D95026'


def label(x,y,t,size=24,color=navy,bold=False):
    font = ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',size)
    pen.text((x,y),t,fill=color,font=font)


def render(paths):
    return g.c.masks_union([g.c.raster(p) for p in paths])


def gray(m):
    return Image.fromarray(np.where(m,30,255).astype('uint8')).convert('RGB')


def error(fg,m):
    rgb = np.full((256,256,3),255,np.uint8)
    rgb[fg&m] = (34,48,69)
    rgb[fg&~m] = (216,73,33)
    rgb[~fg&m] = (0,141,153)
    return Image.fromarray(rgb)


sets = [('best','Largest image gains',gain.nlargest(3)),
        ('median','Near the median image gain',(gain-gain.median()).abs().nsmallest(3)),
        ('least','Smallest image gains',gain.nsmallest(3)),
        ('fail','Largest AIoU declines',delta.aiou.nsmallest(3)),
        ('order','Lowest ordered overlap',c.ordered_trajectory_iou.nsmallest(3))]
for tag,title,subset in sets:
    canvas = Image.new('RGB',(2256,1232),'#EFF3F6')
    pen = ImageDraw.Draw(canvas)
    label(36,20,title,42,navy,True)
    label(1540,33,'BOOK    /    HiWTR 64    /    TEST   ·   C − A',28,teal,True)
    for j,name in enumerate(['Input','Mask union','A   Original','C   Centered','Reference','A   Error','C   Error','4×   XY overlay']):
        label(36+j*274,100,name,25,navy,True)
    for i,sid in enumerate(subset.index):
        paths,_,inst,_ = g.load('test',sid)
        masks = inst['masks']
        pred = g.apply(paths,[g.section(p,m)[0] for p,m in zip(paths,masks)],2,0)
        im,gt,_ = g.exp.assets('BOOK',sid)
        fg = cv2.threshold(im,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]>0
        ma,mc = render(paths),render(pred)
        assert abs(g.c.iou(fg,mc)-c.loc[sid,'image_char_iou'])<1e-10
        density = cv2.boxFilter((ma^mc).astype(np.float32),-1,(64,64),borderType=cv2.BORDER_CONSTANT)
        y,x = np.clip(np.unravel_index(density.argmax(),density.shape),32,224)
        box = (x-32,y-32,x+32,y+32)
        overlay = np.where(fg[:,:,None],190,255).astype(np.uint8).repeat(3,axis=2)
        overlay[centerline_mask(paths)] = (215,73,33)
        overlay[centerline_mask(pred)] = (0,130,140)
        overlay[centerline_mask(paths)&centerline_mask(pred)] = (25,36,52)
        zoom = Image.fromarray(overlay).crop(box).resize((256,256),Image.Resampling.NEAREST)
        panels = [Image.fromarray(im),gray(g.c.masks_union(masks)),gray(ma),gray(mc),
                  gray(render(gt)),error(fg,ma),error(fg,mc),zoom]
        ImageDraw.Draw(panels[3]).rectangle(box,outline='#A77600',width=2)
        top = 149+i*336
        for j,panel in enumerate(panels):
            canvas.paste(panel,(36+j*274,top))
        label(36,top+266,sid,23,navy,True)
        for j,(metric,m) in enumerate(zip(['ImageCharIoU','AIoU','OrdIoU','LDTW'],g.KEYS)):
            v = delta.loc[sid,m]
            label(420+455*j,top+266,f'{metric}   {v:+.5f}',24,teal if (v>0)==(j!=3) else orange,True)
    label(36,1164,'ERROR',23,navy,True)
    label(154,1164,'Missing ink',23,orange,True)
    label(344,1164,'Excess ink',23,teal,True)
    label(530,1164,'Overlap',23)
    label(855,1164,'ZOOM',23,navy,True)
    label(970,1164,'A only',23,orange,True)
    label(1100,1164,'C only',23,teal,True)
    label(1235,1164,'Shared XY in navy   /   Input ink in grey   /   Gold box marks crop',23)
    canvas.save(dest/f'{tag}.png',dpi=(300,300))
g.exp.close()

# Scatter and marginal distributions describe unique IDs, not repeated lists.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig = plt.figure(figsize=(13,6.8))
fig.text(.055,.91,'Centering improves image coverage at a small path cost',size=21,weight='bold')
fig.text(.055,.85,'BOOK    /    483 unique test images    /    Paired change from the original 64D model    /    C − A',size=12)
ax = fig.add_axes([.08,.18,.38,.57])
ax.axhline(0,color=navy,lw=.9)
ax.scatter(gain,delta.aiou,c=np.where(delta.aiou<0,orange,teal),s=20,alpha=.65,lw=0)
ax.set(xlabel='Change in ImageCharIoU',ylabel='Change in AIoU',xlim=(0,.055),ylim=(-.012,.034))
ax.text(.002,.029,'459 improved on both',color=teal,weight='bold')
ax.text(.028,-.008,'24 lost AIoU',color=orange,weight='bold')
paired = pd.read_csv(dest/'paired.csv').query("split=='test' and contrast=='C-A'").set_index('metric')
for i,(m,title) in enumerate(zip(g.KEYS,['ImageCharIoU','AIoU','OrdIoU','LDTW (px)'])):
    ax = fig.add_axes([.57,.64-i*.156,.38,.071])
    r = paired.loc[m]
    ax.set_title(f'{title}     {r.delta:+.5f}    [{r.low:+.5f}, {r.high:+.5f}]',loc='left',size=11,weight='bold')
    ax.axvline(0,color=navy,lw=1,ls='--')
    color = [teal,teal,navy,orange][i]
    ax.plot([r.low,r.high],[0,0],lw=4,color=color)
    ax.plot(r.delta,0,'o',ms=9,color=color)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=9)
    ax.margins(x=.12)
fig.text(.57,.063,'Mean change and 95% paired bootstrap CI   ·   2,000 draws',size=10)
fig.text(.08,.063,'Higher IoU and lower LDTW are better.',size=10)
for ext in ['pdf','png']:
    fig.savefig(dest/f'paired.{ext}',dpi=240)
