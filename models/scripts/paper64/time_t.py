from common import *
import resource,subprocess
def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()
def run():
    gpu()
    folder=OUT/'P6'
    spec=c.read_json(PUB/'P6/manifest.json')
    sm,pm=loadpair('M_TRANSFER')
    print('R4 CPU, torch threads',torch.get_num_threads(),flush=True)
    original=r.STEPS
    calls=[(0,x,20) for x in spec['warm']]
    for trial in range(1,4):
        for j,sid in enumerate(spec['ids']):
            for budget in np.roll(spec['steps'],(j+trial)%7):
                calls.append((trial,sid,int(budget)))
    for i,(trial,sid,budget) in enumerate(calls):
        target=folder/'T'/f'{trial}_{sid}_{budget}.json'
        if trial and target.exists():continue
        torch.cuda.reset_peak_memory_stats()
        t0=stamp()
        im=cv2.imread(str(folder/'inputs'/(sid+'.png')),0)
        x=torch.from_numpy(im.astype(np.float32)[None,None]/255).cuda()
        t1=stamp()
        with torch.inference_mode():
            inst=sm.generate(x,max_strokes=64,threshold=.5)
            t2=stamp()
            ps,states,masks=decode(pm,x,inst)
        t3=stamp()
        if budget and ps:
            ink=r.SoftInk(ps,masks['masks'],fg(im))
            r.STEPS=budget
            t4=stamp()
            q=ink.solve('R4',ps)
        else:t4=t3;q=ps
        t5=stamp()
        rendered=union(q)
        t6=stamp()
        r.STEPS=original
        verify(ps,q,'R4')
        d=dict(sample_id=sid,method='T',trial=trial,steps=budget,read=t1-t0,stroke=t2-t1,point=t3-t2,
               init=t4-t3,solve=t5-t4,render=t6-t5,total=t6-t0,peak_mb=torch.cuda.max_memory_allocated()/2**20,
               rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,xy=datahash(ps),
               input_sha256=hashlib.sha256(im.tobytes()).hexdigest(),image_char_iou=c.iou(fg(im),rendered),
               pred=c.pack_prediction(q,states),truncated=masks['truncated'],terminated=masks['terminated'])
        c.write_json(target,d)
        if i<12 or i%20==0:print(i,trial,sid,budget,round(d['total'],4),flush=True)
if __name__=='__main__':run()
