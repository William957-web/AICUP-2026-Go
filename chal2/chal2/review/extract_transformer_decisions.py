#!/usr/bin/env python3
"""Resume-safe frozen Transformer feature extraction."""
import argparse,hashlib,json,mmap,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,Subset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import transformer_decision_features as tf
from neural_data import sha256

def save_json(p,d):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)

def hash_and_release(path):
    h=hashlib.sha256();offset=0
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block);os.posix_fadvise(f.fileno(),offset,len(block),os.POSIX_FADV_DONTNEED);offset+=len(block)
    return h.hexdigest()

class Games(Dataset):
    def __init__(self,path,config,source):self.path,self.config,self.source=path,config,source;self.moves=self.offsets=self.meta=None
    def __len__(self):return json.loads((self.path/'manifest.json').read_text())['games']
    def __getitem__(self,i):
        if self.moves is None:
            self.moves=np.load(self.path/'tokens.npy',mmap_mode='r');self.offsets=np.load(self.path/'offsets.npy',mmap_mode='r')
            with np.load(self.path/'metadata.npz') as z:self.meta={k:z[k] for k in z.files}
        return (i,*tf.game_inputs(self.moves[self.offsets[i]:self.offsets[i+1]],int(self.meta['color'][i]),int(self.meta['hd'][i]),self.config,self.source))

def worker_init(_):torch.set_num_threads(1)

@torch.inference_mode()
def run(a):
    os.umask(0o077);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.2,0)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    r=a.root.resolve();profile=json.loads((r/'profile/results.json').read_text());assert profile['status']=='complete' and profile['engine_policy_parity_passed']
    plan=json.loads((r/'plan.json').read_text());model,config=tf.load_teacher(r/'teacher.ckpt',r/'official/python',torch.device('cuda'))
    a.output.mkdir(parents=True,exist_ok=True);started=time.monotonic();reports=[]
    precision=profile['selected_precision'];dtype={'float16':torch.float16,'bfloat16':torch.bfloat16,'float32':torch.float32}[precision]
    for name in a.names:
        path=r/'prepared'/name;manifest=json.loads((path/'manifest.json').read_text())
        for file,info in manifest['files'].items():assert sha256(path/file)==info['sha256']
        with np.load(path/'metadata.npz') as z:rows=z['rows']
        if a.limit_games:rows=rows[:a.limit_games]
        count=len(rows);contract={'plan_sha256':sha256(r/'plan.json'),'checkpoint_sha256':tf.CHECKPOINT_SHA256,
              'metadata_sha256':tf.METADATA_SHA256,'source_commit':tf.SOURCE_COMMIT,'use_swa':True,'input_sha256':manifest['input_sha256'],
              'prepared_manifest_sha256':sha256(path/'manifest.json'),'rows_sha256':hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest(),
              'feature_code_sha256':sha256(Path(tf.__file__)),'extractor_sha256':sha256(Path(__file__)),'samples':16,'feature_dimension':1155,
              'precision':precision,'full_histories':True,'source_ID_or_rank_in_teacher':False,'batch_games':a.batch_games,'lossless_input_cache':True}
        progress=a.output/(name+'_progress.json')
        if progress.exists():
            prior=json.loads(progress.read_text());assert prior['contract']==contract;done=prior['completed']
            values=np.load(a.output/(name+'_values.npy'),mmap_mode='r+')
            with np.load(a.output/(name+'_meta.npz')) as z:meta={k:z[k] for k in z.files}
        else:
            done=0;values=np.lib.format.open_memmap(a.output/(name+'_values.npy'),mode='w+',dtype=np.float16,shape=(count,16,1155))
            meta={'rows':rows,'loc':np.zeros((count,16),np.int16),'idx':np.zeros((count,16),np.int16),'n':np.zeros(count,np.int16)}
        assert values.shape==(count,16,1155) and np.array_equal(meta['rows'],rows)
        input_dir=r/'nn_inputs'/name;input_dir.mkdir(parents=True,exist_ok=True)
        raw_arrays={}
        for key,shape,dtype_in in [('spatial_bits',(count,16,993),np.uint8),('global',(count,16,19),np.float32),('legal_bits',(count,16,46),np.uint8)]:
            file=input_dir/(key+'.npy')
            raw_arrays[key]=np.load(file,mmap_mode='r+') if file.exists() else np.lib.format.open_memmap(file,mode='w+',dtype=dtype_in,shape=shape)
            assert raw_arrays[key].shape==shape
        def checkpoint():
            values.flush()
            for value in raw_arrays.values():value.flush()
            mp=a.output/(name+'_meta.npz');tmp=mp.with_suffix('.partial')
            with tmp.open('wb') as f:np.savez(f,**meta)
            tmp.replace(mp);save_json(progress,{'contract':contract,'completed':done,'games':count})
            # Release only our flushed feature-cache pages, keeping the on-disk data.
            values._mmap.madvise(mmap.MADV_DONTNEED)
            fd=os.open(a.output/(name+'_values.npy'),os.O_RDONLY)
            try:os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
            finally:os.close(fd)
            for key,value in raw_arrays.items():
                value._mmap.madvise(mmap.MADV_DONTNEED);fd=os.open(input_dir/(key+'.npy'),os.O_RDONLY)
                try:os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
                finally:os.close(fd)
        checkpoint();initial=done;tick=time.monotonic()
        loader=DataLoader(Subset(Games(path,config,r/'official/python'),range(done,count)),batch_size=a.batch_games,num_workers=a.workers,
                          shuffle=False,pin_memory=True,worker_init_fn=worker_init,multiprocessing_context='spawn' if a.workers else None)
        for ids,sp,gl,ac,legal,idx,n in loader:
            ids=ids.numpy();assert np.array_equal(ids,np.arange(done,done+len(ids)))
            binary=sp.numpy();assert np.all((binary==0)|(binary==1)), 'Input packing must be lossless'
            raw_arrays['spatial_bits'][ids]=np.packbits(binary.reshape(len(ids),16,-1).astype(np.uint8),axis=2)
            raw_arrays['global'][ids]=gl.numpy();raw_arrays['legal_bits'][ids]=np.packbits(legal.numpy(),axis=2)
            valid=torch.arange(16)[None]<n[:,None];inputs=[v[valid].cuda(non_blocking=True) for v in [sp,gl,ac,legal]];used=len(inputs[0])
            if used<a.batch_games*16:inputs=[torch.cat([v,v[:1].expand(a.batch_games*16-used,*v.shape[1:])]) for v in inputs]
            with torch.autocast('cuda',dtype=dtype,enabled=precision!='float32'):out=tf.decision_features(model,*inputs,r/'official/python')[:used].cpu().numpy().astype(np.float16)
            assert np.isfinite(out).all();block=np.zeros((len(ids),16,1155),np.float16);block[valid.numpy()]=out
            values[ids]=block;meta['loc'][ids],meta['idx'][ids],meta['n'][ids]=ac.numpy(),idx.numpy(),n.numpy();done+=len(ids)
            if done%512==0 or done==count:
                checkpoint();print('TRANSFORMER_FEATURES',json.dumps({'split':name,'done':done,'games':count,'games_per_second':(done-initial)/max(time.monotonic()-tick,.001),'seconds':time.monotonic()-started}),flush=True)
        checkpoint();assert done==count;del loader,values,raw_arrays
        save_json(input_dir/'complete.json',{'status':'complete','rows_sha256':contract['rows_sha256'],'prepared_manifest_sha256':contract['prepared_manifest_sha256'],
                  'input_config_version':config['version'],'source_commit':tf.SOURCE_COMMIT,'packing':'np.packbits, big bit order; first 7942 bits reshape22x19x19; global FP32; first362 legality bits.',
                  'metadata_file':str((a.output/(name+'_meta.npz')).relative_to(r)),'files':{p.name:{'bytes':p.stat().st_size,'sha256':hash_and_release(p)} for p in input_dir.glob('*.npy')}})
        reports.append({'name':name,'games':count,'contract':contract,'values_sha256':hash_and_release(a.output/(name+'_values.npy')),'meta_sha256':sha256(a.output/(name+'_meta.npz'))})
        fd=os.open(a.output/(name+'_values.npy'),os.O_RDONLY)
        try:os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally:os.close(fd)
    result={'status':'complete','splits':reports,'feature_dim':1155,'teacher':'KataGo b10c384 Transformer, SWA','seconds':time.monotonic()-started,'paid_compute_used':False}
    save_json(a.output/'extraction.json',result);print('TRANSFORMER_EXTRACTION_COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--names',nargs='+',default=['train','dev']);p.add_argument('--batch-games',type=int,default=16);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit-games',type=int)
    run(p.parse_args())
