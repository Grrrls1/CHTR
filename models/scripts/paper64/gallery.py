from common import *
import common as z
from PIL import ImageOps
PILOT=['ccd_u05171_123058','ccd_u073ED_42741','ccd_u065E8_28145','ccd_u04F34_46127']
V=OUT/'V0'
G=V/'gallery'
P=PUB/'V0'
items={d['sample_id']:d for d in csv.DictReader((HAND/'book483.csv').open(encoding='utf-8-sig'))}
pal=[tuple(bytes.fromhex(x)) for x in '086e91 c75222 7751aa 00865e b83776 827017 2354ba a23838 018a97 583b6f 426b21 bd5800'.split()]
def color(masks):
    a=np.full((256,256,3),255,np.uint8)
    for i,m in enumerate(masks):a[m]=pal[i%len(pal)]
    return Image.fromarray(a)
def error(f,m):
    a=np.full((256,256,3),255,np.uint8)
    a[f&m]=(28,39,48);a[f&~m]=(28,108,218);a[m&~f]=(241,114,22)
    return Image.fromarray(a)
def direction(ps):
    im=Image.new('RGB',(768,768),'white')
    d=ImageDraw.Draw(im)
    for i,p in enumerate(ps):
        co=pal[i%len(pal)]
        xy=3*p[:,:2];u,v=xy[0];x,y=xy[-1]
        d.line(list(map(tuple,xy)),co,6)
        d.ellipse((u-9,v-9,u+9,v+9),'white',co,5)
        for j in [-1,1]:d.line((x-9,y-9*j,x+9,y+9*j),co,5)
        if len(p)>2:
            k=len(p)//2
            t=xy[min(k+2,len(p)-1)]-xy[max(k-2,0)]
            t=t/max(1e-6,np.linalg.norm(t))
            v1=xy[k]-20*t
            n=t[::-1]*[-10,10]
            d.polygon([tuple(xy[k]),tuple(v1+n),tuple(v1-n)],co)
        d.text((u+9,v-16),str(i+1),co,font(30),stroke_width=3,stroke_fill='white')
    return im.resize((256,256),Image.Resampling.LANCZOS)
def font(n):return ImageFont.truetype('DejaVuSans.ttf',n)
def panels(sid,dom='BOOK'):
    image,gt,gm=z.exp.assets(dom,sid)
    f=fg(image);pics=[Image.fromarray(image)]
    strokes={'GT':gt};masks={'GT':gm};scores=[];outside={}
    for k,m in MOD.items():
        ps,qs,ms,ref=cached(dom,sid,k)
        assert ref['input_image_sha256']==hashlib.sha256(image.tobytes()).hexdigest()
        masks[k]=ms
        for name,paths in [('A',ps),('R4',qs)]:
            label=k+'/'+name
            strokes[label]=paths
            xy=np.concatenate(paths)[:,:2]
            outside[label]=int(((xy<0)|(xy>255)).any(axis=1).sum())
            pm=union(paths)
            s=c.iou(f,pm)
            row=z.score.loc[(dom,m,sid,name)]
            assert abs(s-row.image_char_iou)<1e-7 and len(paths)==row.predicted_strokes and pm.shape==(256,256)
            pics.append(Image.fromarray(pack(pm)));scores.append(s)
    return pics,strokes,masks,scores,outside
def sheet(sid):
    target=G/sid
    target.mkdir(exist_ok=True,parents=True)
    pics,ps,ms,scores,outside=panels(sid)
    f=fg(np.asarray(pics[0]))
    labels=['Input','C / A','C / R4','B / A','B / R4','T / A','T / R4','Reference masks','Reference XYW','T masks','T / A direction','T / R4 direction','T / A error','T / R4 error']
    pics += [color(ms['GT']),Image.fromarray(pack(union(ps['GT']))),color(ms['T']),direction(ps['T/A']),direction(ps['T/R4']),error(f,union(ps['T/A'])),error(f,union(ps['T/R4']))]
    canvas=Image.new('RGB',(1920,732),'#eff3f6')
    draw=ImageDraw.Draw(canvas)
    draw.text((22,10),sid+'   /   BOOK    •    5 × 100    /    2026-12-14',fill='#163350',font=font(25))
    for i,(p,l) in enumerate(zip(pics,labels)):
        x=22+270*(i%7);y=88+312*(i//7)
        canvas.paste(p,(x,y));text=l
        if 0<i<7:text+=f'   {scores[i-1]:.4f}'
        draw.text((x,y-30),text,fill='#143854',font=font(19))
    draw.text((24,676),'C = CASIA    B = BOOK    T = Transfer       /       A = initial    R4 = refined       /       Circle: start    ×: end    Arrow: direction',font=font(18),fill='#153751')
    draw.text((24,704),'Blue: missing ink     Orange: excess ink     /     Strokes   '+ '     '.join(f'{k}  {len(v)}' for k,v in ms.items()),font=font(17),fill='#153751')
    canvas.save(target/'sheet.png')
    pics[6].resize((124,124),Image.Resampling.LANCZOS).save(target/'thumb.png')
    if sid in PILOT:shutil.copyfile(target/'sheet.png',P/(sid+'.png'))
    payload={k:[p.tolist() for p in v] for k,v in ps.items()}
    c.write_json(target/'check.json',dict(id=sid,outside=outside,ious=scores))
    if sid in PILOT:
        trace(sid,ps,ms)
    if (Path(__file__).parent/'viewer.html').exists():
        export_page(target,sid,payload,ms)
    return sid
def trace(sid,ps,ms):
    ref=ms['GT']
    im=Image.new('RGB',(7*174,169*(max(map(len,ms.values()))+1)),'#f1f4f6')
    draw=ImageDraw.Draw(im)
    rows=[]
    for col,k in enumerate(('GT','C','B','T')):
        x=[0,174,522,870][col]
        for j,mask in enumerate(ms[k]):
            paths=ps[k+'/A'] if k!='GT' else ps[k]
            pm=c.raster(paths[j]);q=c.raster(ps[k+'/R4'][j]) if k!='GT' else pm
            a=np.array([c.iou(mask,m) for m in ref])
            rows.append(dict(sample_id=sid,model=k,stroke=j+1,closest_ref=int(a.argmax()+1),mask_ref=a.max(),mask_px=int(mask.sum()),points=len(paths[j]),A_px=int(pm.sum()),R4_px=int(q.sum()),A_mask=c.iou(pm,mask),R4_mask=c.iou(q,mask)))
            y=44+j*169
            im.paste(Image.fromarray(pack(mask)).resize((145,145)),(x,y))
            if k!='GT':im.paste(error(mask,q).resize((145,145)),(x+174,y))
            draw.text((x,y-17),f'{k} mask {j+1}',font=font(14),fill='black')
            if k!='GT':draw.text((x+174,y-17),f'{k}/R4 vs mask',font=font(14),fill='black')
    im.save(V/(sid+'_trace.png'));savecsv(V/(sid+'_trace.csv'),rows)

import base64
from functools import lru_cache
ids=list(items)
def export_page(target,sid,payload,ms):
    def encode(mask):
        b=np.zeros((256,256,4),np.uint8);b[:,:,3]=mask.astype('uint8')*255
        return base64.b64encode(cv2.imencode('.png',b)[1]).decode()
    i=ids.index(sid)
    html=(Path(__file__).parent/'viewer.html').read_text()
    for k,v in dict(SID=sid,CHAR=items[sid]['char'],PREV=ids[i-1],NEXT=ids[(i+1)%len(ids)],DATA=json.dumps(payload,separators=(',',':')),MASKS=json.dumps({k:list(map(encode,v)) for k,v in ms.items()})).items():
        html=html.replace('__'+k+'__',v)
    c.atomic_bytes(target/'index.html',html.encode())
def work(sid):
    try:
        if not (G/sid/'index.html').exists():sheet(sid)
        return sid,None
    except Exception:return sid,traceback.format_exc()
def contact():
    im=Image.new('RGB',(1550,1400),'#eff3f6');d=ImageDraw.Draw(im)
    for i,sid in enumerate(ids[:20]):
        x=310*(i%5);y=350*(i//5);row=items[sid]
        tile=Image.open(G/sid/'sheet.png').crop((1642,88,1898,344))
        im.paste(tile,(x+25,y+10))
        d.text((x+24,y+270),str(i+1)+'  '+sid,font=font(19),fill='#183449')
        d.text((x+24,y+304),'IoU %.4f   Ord %.4f'%(float(row['T_R4_iou']),float(row['T_R4_ord'])),font=font(17),fill='#007962')
    im.save(P/'top20.png')
def paper(sid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=V/'paper'/sid
    if (dest/'caption.txt').exists():return
    dest.mkdir(exist_ok=True,parents=True)
    data=items[sid]
    fig,axes=plt.subplots(2,7,figsize=(14,4.95))
    fig.subplots_adjust(left=.025,right=.975,top=.89,bottom=.105,hspace=.29,wspace=.06)
    tags=['Input','C_A','C_R4','B_A','B_R4','T_A','T_R4']
    for i,(name,cells,sc) in enumerate([('CASIA',cas,cas_sc),('BOOK',None,[float(data[t+'_iou']) for t in tags[1:]])]):
        if i:
            im=Image.open(G/sid/'sheet.png')
            cells=[im.crop((22+270*k,88,278+270*k,344)) for k in range(7)]
        for j,pic in enumerate(cells):
            pic.save(dest/(name+'_'+tags[j]+'.png'))
            axis=axes[i,j];axis.imshow(pic,cmap='gray',vmin=0,vmax=255,interpolation='nearest');axis.axis('off')
            if not i:axis.set_title(tags[j].replace('_',' / '),fontsize=12,weight='bold')
            axis.text(.5,-.115,name if not j else f'{sc[j-1]:.4f}',transform=axis.transAxes,ha='center',color='#153950',fontsize=11)
    plt.rcParams['pdf.fonttype']=42
    for ext in ('png','pdf'):fig.savefig(dest/('matched_examples.'+ext),dpi=300)
    plt.close(fig)
    c.write_json(dest/'metadata.json',dict(book=data,casia_id=casid,casia_scores=cas_sc,columns=tags,version='5da8c2d / R4-20',split='original test subsets',selection='visual candidate, not random'))
    (dest/'caption.txt').write_text('Qualitative comparisons on CASIA and BOOK. C, B and T denote the CASIA-only, BOOK-only and transfer models. A and R4 denote initial and refined outputs. Values are per-image ImageCharIoU. The CASIA example follows the median-gain rule. The BOOK example is a candidate from the original evaluation lists for visual inspection of stroke boundaries, not a random sample.\n')
def run():
    global cas,cas_sc,casid
    init()
    try:
        if sys.argv[1]=='paper':
            casid='test/1261/002005'
            cas,_,_,cas_sc,_=panels(casid,'CASIA')
            todo=list(dict.fromkeys(ids[:143]+PILOT))
            if len(sys.argv)>2:todo=[x['sample_id'] for x in csv.DictReader(open(sys.argv[2],encoding='utf-8-sig'))]
            assert set(todo)<=set(ids)
            with pool(6) as workers:
                for i,_ in enumerate(workers.imap(paper,todo),1):
                    if i%10==0:print('paper',i,flush=True)
            return
        fails=[]
        with pool(8) as workers:
            for batch in (ids[:20],ids[20:]):
                for i,(sid,err) in enumerate(workers.imap(work,batch),1):
                    if err:fails.append(dict(sample_id=sid,error=err));print(err,flush=True)
                    if i%20==0:print(i,sid,flush=True)
                if not fails and len(batch)==20:contact()
        c.write_json(V/'failures.json',fails)
        if fails:raise RuntimeError('failed exports')
        checks=[c.read_json(G/sid/'check.json') for sid in ids]
        print('points outside',sum(sum(x['outside'].values()) for x in checks))
        (G/'index.html').write_text((Path(__file__).parent/'index.html').read_text().replace('__ITEMS__',json.dumps(list(items.values()),ensure_ascii=False)))
        shutil.copyfile(HAND/'book483.csv',G/'book483.csv')
        shutil.copyfile(P/'top20.png',G/'top20.png')
        print('complete',len(checks))
    finally:z.exp.close()
if __name__=='__main__':run()
