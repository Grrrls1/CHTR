"""Official image-only CR sampler, timed through native replay in the TF environment."""
import os,time,sys,random,hashlib,json,resource
from pathlib import Path
import numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
import hyper_parameters
from utils import update_hyperparams,load_checkpoint,draw,image_pasting_v3_testing
from model_common_test import VirtualSketchingModel,DiffPastingV3
from dataset_utils import GeneralRawDataLoader
import test_vectorization as native
from bezier_adapter import replay,save_export

def run():
    assert os.getenv('SLURM_JOB_ID')
    root=Path(os.environ['CALLIREWRITE_ROOT'])
    folder=Path(sys.argv[1])
    spec=json.loads(Path(sys.argv[2]).read_text())
    plan=json.loads((root/'runs/pretrained_sampled_20261123/plan.json').read_text())
    for w in plan['weights']:
        assert hashlib.sha256((root/'seq_extract/outputs/snapshot'/w['path']).read_bytes()).hexdigest()==w['sha256']
    for rel,hsh in plan['source_sha256'].items():assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==hsh,rel
    h=update_hyperparams(hyper_parameters.get_default_hparams_phase_2(),str(root/'seq_extract/outputs/snapshot'),'new_train_phase_2','')
    h.update(model_mode='sample',batch_size=1,max_seq_len=1,use_input_dropout=False,use_output_dropout=False,use_recurrent_dropout=False)
    model=VirtualSketchingModel(h)
    pasting=DiffPastingV3(h['raster_size'])
    conf=tf.compat.v1.ConfigProto(intra_op_parallelism_threads=1,inter_op_parallelism_threads=1)
    conf.gpu_options.allow_growth=True
    print('TensorFlow',tf.__version__,tf.config.list_physical_devices('GPU'))
    assert tf.config.list_physical_devices('GPU')
    p=plan['inference']
    with tf.compat.v1.Session(config=conf) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        load_checkpoint(sess,str(root/'seq_extract/outputs/snapshot/new_train_phase_2'),gen_model_pretrain=True)
        load_checkpoint(sess,str(root/'seq_extract/outputs/snapshot/pretrain_perceptual_model'),perceptual_only=True)
        for rep in range(spec['rounds']+1):
            for i,sid in enumerate(spec['ids'] if rep else spec['warm']):
                token=f'{rep}_{sid}'
                target=folder/'CR'/(token+'.json')
                if rep and target.exists():continue
                seed=int.from_bytes(hashlib.sha256(('CalliRewrite-v1:BOOK:'+sid).encode()).digest()[:4],'little')
                random.seed(seed);np.random.seed(seed)
                tf.config.experimental.reset_memory_stats('GPU:0')
                t0=time.perf_counter()
                loader=GeneralRawDataLoader(str(folder/'inputs'/(sid+'.png')),128,'')
                images,cursor,size=loader.get_test_image()
                assert size==256
                cursor=np.expand_dims(cursor,0)
                t1=time.perf_counter()
                curves,_,_,_,_,new_cursors,lengths=native.sample(sess,model,images,cursor,size,p['state_reset_steps'],p['round_lengths'],False,pasting,p['consecutive_pen_up_stop'],p['coverage_threshold'])
                t2=time.perf_counter()
                raw=np.asarray(curves[0],np.float32).reshape(-1,7)
                cursors=np.array([cursor[0,0,0]]+[x[0,0] for x in new_cursors],np.float32)
                def paste(patch,position,window):
                    return image_pasting_v3_testing(patch,position,size,window,pasting,sess)
                result=replay(raw,cursors,lengths,size,h['min_width'],draw,paste)
                t3=time.perf_counter()
                row=dict(sample_id=sid,trial=rep,method='CR',steps=-1,read=t1-t0,sampler=t2-t1,render=t3-t2,total=t3-t0,
                         peak_mb=tf.config.experimental.get_memory_info('GPU:0')['peak']/2**20,
                         rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,seed=seed)
                target.parent.mkdir(parents=True,exist_ok=True)
                save_export(target.with_suffix('.npz'),result,sample_id=sid)
                tmp=target.with_suffix('.tmp')
                tmp.write_text(json.dumps(row));tmp.replace(target)
                if i%5==0:print(token,row['total'],flush=True)
if __name__=='__main__':run()
