"""Read completed checkpoints' validation outputs; never evaluates pending runs as zeros."""
from stats import *
from models.scripts.paper64.train import batches
a=PUB/'P4';folder=OUT/'P4'
spec=c.read_json(a/'protocol.json')
steps=spec['steps']
manifest=pd.read_csv(a/'manifests.csv')
def main():
    runs=[];loss=[];frames=[];pairs=[]
    for row in manifest.itertuples():
        seed,pct=row.seed,row.pct
        ids=c.read_json(folder/f'{seed}_{pct}.json')['ids']
        assert len(ids)==row.samples
        for method in ['B','T']:
            base=folder/f'{seed}_{pct}_{method}'
            # Reconstruct sampler prefix from its private, invocation-independent RNG.
            record=dict(seed=seed,pct=pct,method=method,samples=row.samples,classes=row.classes,missing=row.missing,strokes=row.strokes)
            for b,(name,n) in enumerate([('stroke',row.samples),('point',row.strokes)]):
                bs=spec['batch'][b]
                path=base/(name+'.csv')
                record[name+'_done']=path.exists()
                if path.exists():
                    hist=pd.read_csv(path)
                    assert len(hist)==steps and hist.step.tolist()==list(range(1,steps+1)) and np.isfinite(hist.loss).all()
                    loss.append(hist.assign(seed=seed,pct=pct,method=method,stage=name))
                    record[name+'_epochs']=steps*bs/n
                    seen=np.unique(np.concatenate(list(batches(n,bs,seed,steps))))
                    record[name+'_unique']=len(seen)
                    assert len(seen)==min(n,steps*bs)
            for k in [steps//2,steps]:
                f=base/f'val_{k}.csv'
                record['val_'+str(k)]=f.exists()
                if not f.exists():continue
                d=pd.read_csv(f)
                assert d.sample_id.tolist()==spec['val'] and (d.step==k).all()
                frames.append(d.assign(pct=pct,seed=seed,method=method))
            runs.append(record)
    savecsv(a/'completion.csv',runs)
    if not frames:return
    savecsv(a/'training_loss.csv',pd.concat(loss))
    df=pd.concat(frames);savecsv(a/'per_image.csv',df)
    by=agg(df,['seed','pct','method','step'])
    savecsv(a/'per_seed.csv',by)
    complete=by[by.step==steps]
    if complete.empty:return
    for (s,p,k),batch in df.groupby(['seed','pct','step']):
        if batch.method.nunique()==2:
            pairs.append(pair(batch,[('T','B')]).assign(seed=s,pct=p,step=k))
    if pairs:savecsv(a/'paired.csv',pd.concat(pairs))
    summary=complete.groupby(['pct','method'])[D].agg(['mean','std','count'])
    summary.columns=['_'.join(u) for u in summary.columns];summary=summary.reset_index()
    savecsv(a/'summary.csv',summary)
    pivot=complete.pivot(index=['pct','seed'],columns='method',values=I)
    if 'B' not in pivot or 'T' not in pivot:return
    contrast=pivot.dropna().copy()
    if contrast.empty:return
    contrast['delta']=contrast['T']-contrast.B
    savecsv(a/'paired_seeds.csv',contrast.reset_index())
    tab=contrast.groupby(level=0).agg(B=('B','mean'),T=('T','mean'),gain=('delta','mean'),sd=('delta','std'),n=('delta','size')).reset_index()
    savecsv(a/'effect.csv',tab)
    short=tab.copy();short['sd']=short.sd.fillna('NA')
    table(a,short,['pct','n','B','T','gain','sd'],['Pool (pct)','Seeds','B','T','T minus B','SD'])
    fig,(x,y)=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method,col in [('B',navy),('T',teal)]:
        vv=contrast[method].groupby(level=0)
        x.errorbar(tab.pct,vv.mean(),yerr=vv.std().fillna(0),marker='o',capsize=3,color=col,label=method)
    x.set_xscale('log');x.set_xticks(tab.pct,[str(v) for v in tab.pct]);x.legend()
    x.set(xlabel='Available BOOK training images (%)',ylabel='Validation ImageCharIoU',title='Matched final step   /   mean ± seed SD')
    for (pct,method),m in by.groupby(['pct','method']):
        vals=m.groupby('step')[I].mean()
        y.plot(vals.index,vals,marker='o',ls='-' if method=='T' else '--',color=teal if method=='T' else navy,alpha=.7)
    y.set_xticks([steps//2,steps]);y.set(xlabel='Updates per stage',ylabel='Validation ImageCharIoU',title='Validation curves   /   B dashed, T solid')
    fig.suptitle('P4    ·    BOOK val32    /    short-budget training    /    d = 64',weight='bold')
    figsave(fig,a)
    count=len(complete)
    s='# P4　相同步数的迁移与数据池规模对照\n\n'
    s+=f'**{count}/36 套完成末步验证，{len(contrast)}/18 对可比较。** 在 BOOK 验证集固定 32 字上比较原始串联 A，不做精修。独立确认集缺失。下表仅汇总同种子、同档 B/T 均完成的配对；SD 为同种子差值间的样本标准差。\n\n'
    s+='|可用训练图比例 %|种子数|B|T|T−B|差值 SD|\n|---|---:|---:|---:|---:|---:|\n'+md(short,['pct','n','B','T','gain','sd'])+'\n\n![预算对照](figure.png)\n\n'
    s+='固定 17、29、43 三个种子。以原始去重组为单位在类别内打乱，按分层分位交错排序，再取最接近目标规模的完整前缀。图像、原文件和裁剪路径的已知重复组不拆开。没有可靠书家身份，不宣称书家隔离。先抽整字再展开该图全部笔画。各档实际样本、类别、未覆盖类别、笔数和哈希见 manifests.csv。\n\n'
    s+='B 两阶段从随机初始化开始，T 两阶段分别从冻结 C 载入，扩大位置嵌入时复制前缀，新行保留与 B 相同的默认初始化。C 源训练成本分别为 151,632 和 1,120,224 步，不计入 BOOK 更新预算。两组维度 64，上限 64 笔及每笔 400 点。AdamW、恒定学习率 1e−4/3e−4、梯度裁剪 1、无增强、有效批量 8 字/32 笔，配对共享采样顺序。短跑 10% 档种子 17，每阶段第 2 步恢复、第 4 步结束，B 的早期输出触及生成上限。另行固定正式预算 256 步/阶段，128 与 256 步在同一验证清单评估，取末步。\n\n'
    s+='**限制。** 每套仅消费 2,048 个字实例与 8,192 个单笔实例。100% 表示可用训练池，绝非全量遍历。若池大于更新预算，实际看过的数量受限，不能把差值解释为收敛效果或单纯的数据量因果效应。实际遍历比与不同实例数见 completion.csv。验证集的 4 个短跑字包含在 32 字中。低预算模型可能频繁截断、输出为空或无法配对，见 per_seed.csv 中空输出、未配对、字符与笔画截断分母。几何误差含首点、逐字等权，仅对有效字统计。同种子 32 字配对区间与种子间变异分开，前者按 ID 重采样 2000 次，种子 20261214。\n'
    (a/'report.md').write_text(s)
    print(tab.to_string(index=False),count)
if __name__=='__main__':main()
