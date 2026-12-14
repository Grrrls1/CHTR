"""Run from CHTR root. Rank old BOOK examples only. No model inference."""
import csv
from pathlib import Path
import sys
src=Path('models/reports/HiWTR_R4双域三模型_20261214_附件/per_image.csv')
dst=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('book483.csv')
rows={}
with src.open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['domain']!='BOOK': continue
        k=(r['model'],r['method'])
        item=rows.setdefault(r['sample_id'],{})
        assert k not in item
        item[k]=r
assert len(rows)==483
out=[]
for sid,g in rows.items():
    assert len(g)==6
    t=g['M_TRANSFER','R4']
    n=int(t['true_strokes'])
    d=dict(sample_id=sid,char=chr(int(sid.split('_')[1][1:],16)),ref_count=n)
    for code,model in [('C','M_CASIA'),('B','M_BOOK'),('T','M_TRANSFER')]:
        a,b=g[model,'A'],g[model,'R4']
        assert a['predicted_strokes']==b['predicted_strokes']
        d[code+'_count']=int(b['predicted_strokes'])
        for suffix,r in [('A',a),('R4',b)]:
            d[code+'_'+suffix+'_iou']=float(r['image_char_iou'])
    d.update(T_R4_ord=float(t['ordered_trajectory_iou']),T_R4_ldtw=float(t['ldtw_px']),
             T_gain=round(d['T_R4_iou']-d['T_A_iou'],9))
    d['shortlist']=int(n>=6 and n==d['T_count'] and d['T_R4_iou']>0.90)
    out.append(d)
out.sort(key=lambda d:(-d['shortlist'],-d['T_R4_ord'],d['sample_id']))
with dst.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(len(out),sum(d['shortlist'] for d in out),[d['sample_id'] for d in out[:3]])
