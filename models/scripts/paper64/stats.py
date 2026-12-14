from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.size':10,'text.color':'#173654','axes.titlecolor':'#173654'})
navy,teal,rust='#173654','#007973','#b14126'
K=g.KEYS
D=K+['count_exact','stroke_count_mae','length','turn_rad','reversals','crossings','truncated','character_truncated','empty_output']
I=K[0]
def figsave(fig,a,name='figure'):
    for ext in ['pdf','png']:fig.savefig(a/(name+'.'+ext),dpi=195,bbox_inches='tight')
    plt.close(fig)
def pair(frame,contrasts,idx='method'):
    result=[]
    for x,y in contrasts:
        a,b=[frame[frame[idx]==k].set_index('sample_id').sort_index() for k in (x,y)]
        assert a.index.equals(b.index) and a.index.is_unique
        for m in D:
            if m not in frame:continue
            v=(a[m]-b[m]).dropna().values
            n=len(v)
            if not n:continue
            rng=np.random.default_rng(seed)
            low,high=np.percentile(v[rng.integers(n,size=(2000,n))].mean(1),[2.5,97.5])
            result.append(dict(contrast=str(x)+' - '+str(y),metric=m,n=n,delta=v.mean(),low=low,high=high,
                         positive=sum(v>1e-9),ties=sum(abs(v)<=1e-9),negative=sum(v< -1e-9)))
    return pd.DataFrame(result)
def agg(d,by):
    tab=d.groupby(by,sort=False)[D].mean()
    tab['n']=d.groupby(by).size()
    tab['unpaired_images']=d.groupby(by).aligned_xy_mae_px.apply(lambda x:x.isna().sum())
    for k in ('truncated','character_truncated','empty_output'):
        tab[k+'_total']=d.groupby(by)[k].sum()
    return tab.reset_index()
def table(a,frame,cols,headers):
    rows=['\\begin{tabular}{l'+'r'*(len(cols)-1)+'}','\\hline',' & '.join(headers)+r' \\','\\hline']
    for _,row in frame.iterrows():
        rows.append(' & '.join(f'{row[col]:.4f}' if isinstance(row[col],float) else str(row[col]).replace('_',r'\_') for col in cols)+r' \\')
    (a/'table.tex').write_text('\n'.join(rows+['\\hline','\\end{tabular}'])+'\n')
def md(frame,keys):
    return '\n'.join('|'+'|'.join(f'{x:.6f}' if isinstance(x,float) else str(x) for x in v)+'|' for v in frame[keys].values)
def ablation(task):
    a=PUB/task
    p2=task=='P2'
    spec=c.read_json(a/'protocol.json')
    f=pd.concat([pd.read_csv(a/(k+'.csv')) for k in ('val','test')])
    assert len(f)==583*(5 if p2 else 3)
    assert not f.duplicated(['sample_id','method']).any()
    if not p2:assert f.groupby('sample_id').xy_hash.nunique().max()==1
    t=f[f.split=='test']
    summary=agg(f,['split','method'])
    savecsv(a/'per_image.csv',f);savecsv(a/'summary.csv',summary)
    contrasts=[('R4','R3'),('R4','W'),('R3','R2'),('R4','R2'),('W','A'),('R4','A'),('R2','A'),('R3','A')] if p2 else [('A','global'),('A','first'),('global','first')]
    pairs=pd.concat([pair(batch,contrasts).assign(split=k) for k,batch in f.groupby('split')])
    savecsv(a/'paired.csv',pairs)
    repeats=[]
    for k,d in t.groupby('method'):
        for s in old.SEEDS:
            ids=c.read_json(BASE/f'manifests/BOOK/seed_{s}.json')['ids']
            repeats.append(dict(method=k,seed=s,**d.set_index('sample_id').loc[ids,D].mean()))
    rep=pd.DataFrame(repeats);savecsv(a/'repeats.csv',rep)
    rep.groupby('method')[D].agg(['mean','std']).to_csv(a/'five_mean_sd.csv')
    sums=f.groupby(['split','method'])[['points','narrower','wider','same','at_limit']].sum(min_count=1)
    assert ((sums.wider+sums.narrower+sums.same)==sums.points).all()
    sums.to_csv(a/'points.csv')
    q=summary[summary.split=='test'];p=pairs[(pairs.split=='test')&(pairs.metric==I)]
    table(a,q,['method']+K,['Method','Image','AIoU','Ord','LDTW','XY','W','End'])
    print(q[['method']+K].to_string(index=False));print(p.to_string(index=False))
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    ax,ay=axes
    if p2:
        ax.bar(q.method,q[I],color=[navy,navy,navy,rust,teal])
        ax.set_ylim(.78,.89);ax.set_ylabel('ImageCharIoU (truncated axis)')
        for i,v in enumerate(q[I]):ax.text(i,v+.002,f'{v:.4f}',ha='center')
        ax.set_title('Joint vs isolated updates',loc='left')
        for i,(_,row) in enumerate(p.iloc[:4].iterrows()):
            ay.plot([row.low,row.high],[i,i],lw=4,color=teal)
            ay.plot(row.delta,i,'o',color=navy)
        ay.axvline(0,ls='--',color=navy);ay.set_yticks(range(4),p.contrast.iloc[:4]);ay.invert_yaxis()
        ay.set_title('Paired difference and 95% CI',loc='left')
    else:
        curve=pd.read_csv(a/'curve.csv');lim=spec['cv_median']
        ax.plot(curve.w,curve[I],color=navy);ax.axvline(spec['diameter'],color=rust,ls='--')
        ax.set(xlabel='Fixed diameter (px)',ylabel='ImageCharIoU',title='Validation search  /  n = 100')
        st=agg(t.assign(band=np.where(t.width_cv<=lim,'low','high')),['method','band'])
        savecsv(a/'strata.csv',st)
        print(st[['method','band','n',I,K[2],K[5]]].to_string(index=False))
        st.pivot(index='method',columns='band',values=I).plot.bar(ax=ay,color=[rust,teal],rot=0)
        ay.set(title='Reference width variation',ylabel='ImageCharIoU',xlabel='Diameter policy')
    fig.suptitle(f'{task}    /    BOOK legacy subset    /    483 unique images    /    exploratory',weight='bold')
    figsave(fig,a)
    report='# '+task+('　中心线和直径的贡献' if p2 else '　固定中心线的笔宽策略')+'\n\n**部分完成。** BOOK 原清单去重 483 字探索复测，独立确认仍待新来源。val100 仅作开发和回归。每字等权，辅助误差先同序笔画等权，归一化采样进度包含首点。无可配对笔画时保留缺失，分母见 summary.csv。旧五清单的均值与样本标准差单列于 five_mean_sd.csv。\n\n'
    report+='|方法|Image|AIoU|Ord|LDTW|XY MAE|W MAE|终点|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'+md(q,['method']+K)
    report+='\n\n|差值|Image 增益|95% 下限|上限|胜|平|负|\n|---|---:|---:|---:|---:|---:|---:|\n'+md(p,['contrast','delta','low','high','positive','ties','negative'])+'\n\n![结果](figure.png)\n\n'
    report+='固定 T/A，校正变量从零开始。A 无优化，R2 仅位移且无 Mask 项，R3 仅位移含 Mask，W 仅直径含 Mask，R4 同时开放两项。四种优化均为 20 步。R4−R3 隔离开放宽度，R4−W 隔离开放位移，R3−R2 隔离 Mask。W 的 XY 每步锁零位移，R3 宽度不变，参数化 R4 对前 10 个验证字与旧版逐点严格相等。见 points.csv 和 paired.csv。' if p2 else f"全局策略在 val100 扫描 1–64 px，最大平均重绘 IoU 并列取较小，冻结 {spec['diameter']} px。first 为各笔预测首点直径，A 为逐点预测。三组全部 XY 哈希、AIoU、LDTW、计数一致。固定直径策略刻意改写宽度（含端点），端点 XY 保持。参考变异系数为整字参考点直径的标准差除以均值，验证中位数 {lim:.6f}，只用于分层。详见 strata.csv。"
    report+='\n\n同图配对重采样 2,000 次，种子 20261214，95% 百分位区间。命令见上级目录。基于 5da8c2d 的冻结模型和评分器。\n'
    (a/'report.md').write_text(report)
    c.write_json(a/'failures.json',[])
if __name__=='__main__':ablation(sys.argv[1])
