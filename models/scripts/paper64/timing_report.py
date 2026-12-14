from stats import *
F=OUT/'P6'
A=PUB/'P6'
def one(sid):
    image,gt,gm=exp.assets('BOOK',sid)
    assert np.array_equal(image,cv2.imread(str(F/'inputs'/(sid+'.png')),0))
    rows=[];init=set()
    for trial in range(1,4):
        for steps in budget+[-1]:
            if steps>=0:
                row=c.read_json(F/'T'/f'{trial}_{sid}_{steps}.json')
                init.add(row.pop('xy'))
                assert hashlib.sha256(image.tobytes()).hexdigest()==row.pop('input_sha256')
                pred=row.pop('pred')
                ps=c.paths_from(dict(prediction=pred));states=pred['point_states']
                ins=dict(terminated=row.pop('terminated'),truncated=row.pop('truncated'),masks=[])
            else:
                target=F/'CR'/f'{trial}_{sid}.json'
                row=c.read_json(target)
                with np.load(target.with_suffix('.npz')) as z:
                    ps=np.split(z['points_xyw_px'],z['stroke_offsets'][1:-1]) if len(z['points_xyw_px']) else []
                    states=[dict(terminated=x!='selected_prefix_end',truncated=x=='selected_prefix_end') for x in z['end_reasons']]
                    row['native_iou']=c.iou(fg(image),z['native_canvas']>.5)
                ins=dict(terminated=False,truncated=False,masks=[])
            m=metrics(image,gt,gm,ps,states,ins)
            if steps<0:m['character_truncated']=None
            else:assert abs(row[I]-m[I])<1e-7
            row.update(m)
            rows.append(row)
    if len(init)!=1:print('initial difference',sid,len(init))
    for row in rows:row['initial_hashes']=len(init)
    return rows
def run():
    global exp,budget
    spec=c.read_json(A/'manifest.json');budget=spec['steps']
    exp=g.Experiment(g.RUN,gpu=False)
    with pool(6) as workers:
        results=workers.map(one,spec['ids'],chunksize=1)
    exp.close()
    df=pd.DataFrame([x for rows in results for x in rows])
    assert len(df)==2400
    savecsv(A/'trials.csv',df)
    by=['sample_id','method','steps']
    grouped=df.groupby(by,as_index=False).mean(numeric_only=True)
    savecsv(A/'per_image.csv',grouped)
    summary=agg(grouped,['method','steps'])
    for name in ['read','stroke','point','init','solve','sampler','render','total','peak_mb','rss_mb','native_iou']:
        for tag,fn in [('mean','mean'),('median','median'),('p95',lambda x:x.quantile(.95)),('max','max')]:
            v=df.groupby('steps')[name].agg(fn)
            summary[name+'_'+tag]=summary.steps.map(v)
    savecsv(A/'summary.csv',summary)
    cmp=pair(grouped,[(j,0) for j in budget[1:]]+[(20,-1),(40,20)],'steps')
    savecsv(A/'paired.csv',cmp)
    tab=summary.copy()
    tab['name']=tab.steps.apply(lambda k:'CR' if k<0 else ('T/A' if not k else 'T/'+str(k)))
    table(A,tab,['name',I,K[1],'total_mean','total_median','total_p95'],['Method','Image','AIoU','Mean (s)','Median','P95'])
    fig,(x,y)=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    t=summary[summary.steps>=0]
    x.plot(t.steps,t[I],'-o',color=teal)
    x.scatter([20],t[t.steps==20][I],color=rust,s=70,zorder=5)
    x.set(xlabel='Refinement steps',ylabel='ImageCharIoU',title='Quality at fixed budgets')
    y.bar(tab.name,tab.total_mean,color=[rust if v==-1 else teal if v==20 else navy for v in tab.steps])
    y.plot(tab.name,tab.total_p95,'o',color='black',label='P95')
    y.set(ylabel='End-to-end seconds',title='Mean latency and P95');y.legend()
    fig.suptitle('P6   /   BOOK validation   ·   100 images × 3 independent runs',weight='bold')
    figsave(fig,A)
    print(tab[['name',I,'total_mean','total_p95','native_iou_mean']].to_string())
    print('unstable initial hashes',df.initial_hashes.max())
    msg='# P6　独立前向与迭代预算\n\n同机 Slurm 4825，BOOK 验证集，10 个互斥预热字后 100 字各三轮。每档从原图重新推理，单并发，batch=1，T 点层每批最多 16 笔。T 在 GPU 做双阶段推理，CPU 精修和离散重绘。CR 使用官方预训练粗序列、按 ID 重新固定种子，原生前缀选择、重放与 1 px 弧长转换。CR 时间止于可用原生画布和 XYW，统一离散重绘的评分另算。T 与 CR 均从同一灰度 PNG 的读取开始，不含加载权重、参考评分或保存。\n\n'
    msg+='|组|Image|AIoU|Ord|LDTW|XY MAE|W MAE|终点|均值秒|中位秒|P95 秒|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'+md(tab,['name']+K+['total_mean','total_median','total_p95'])
    msg+='\n\n![时间曲线](figure.png)\n\nsummary.csv 含分项计时、分配器显存峰值及进程 RSS 历史高水位（MiB），计时统计使用 300 次调用，质量先在同图三轮取均值再逐图等权。paired.csv 对 100 个 ID 进行 2,000 次配对 bootstrap，种子 20261214。T 通过 CUDA 同步划分阶段，CR 以同步 Session.run 结果返回为界，原生截断的整字状态未单独记录，留空。不同框架的显存统计不可直接等同。保持 20 步为主配置。\n'
    (A/'report.md').write_text(msg)
    c.write_json(A/'failures.json',[])
if __name__=='__main__':run()
