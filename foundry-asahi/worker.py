"""Single-worker deterministic CUDA pilot."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from core import *
import math,shutil,traceback
import numpy as np
from filelock import FileLock,Timeout

DEVICE='cuda'
def device():
    import torch
    choice=os.environ.get('FOUNDRY_DEVICE','auto')
    check(choice in ('auto','cpu','cuda'),'Choose auto, cpu or cuda')
    if choice=='auto':return 'cuda' if torch.cuda.is_available() else 'cpu'
    check(choice!='cuda' or torch.cuda.is_available(),'CUDA unavailable. Select CPU or install the NVIDIA build.')
    return choice
def sync():
    if DEVICE=='cuda':torch.cuda.synchronize()
def peak():
    return torch.cuda.max_memory_allocated()//1048576 if DEVICE=='cuda' else 0
def gpu_rng():
    return torch.cuda.get_rng_state() if DEVICE=='cuda' else None
def boot():
    global torch,rt,Network,DEVICE
    import torch
    import reggie as rt
    from network import ReggieV4Torch as Network
    DEVICE=device()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    if DEVICE=='cpu':
        import platform
        return dict(gpu='CPU '+platform.machine(),torch=str(torch.__version__),cuda=None,free_mib=None)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    return dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                free_mib=torch.cuda.mem_get_info()[0]//1048576)
def load(path):
    r=rt.open_model(path)
    cfg=rt.contract(r.metadata)
    check(cfg['architecture']=='FG3' and r.tokenizer==read(VOCAB),'incompatible model')
    rt.check_fg3(cfg,r.index)
    with torch.device('meta'):
        m=Network(2048,cfg['width'],16,cfg['heads'],cfg['ff'],cfg['context'],.05)
    m.to_empty(device=DEVICE)
    with torch.no_grad():
        for k,v in m.named_parameters():v.copy_(torch.from_numpy(r[k].copy()))
    return m,r
def batch(rows):
    n=max(len(row['ids'])-1 for row in rows)
    x=[];y=[]
    for row in rows:
        ids=row['ids'];a=row['start'];z=n-len(ids)+1
        x.append(ids[:-1]+[0]*z)
        y.append([-100]*(a-1)+ids[a:]+[-100]*z)
    return torch.tensor(x,device=DEVICE),torch.tensor(y,device=DEVICE)
def score(m,rows):
    x,y=batch(rows)
    logits=m(x)
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
    return loss,int((y!=-100).sum()),sum(len(row['ids'])-1 for row in rows)
def evaluation(m,rows):
    if not rows:return None
    m.eval();total=scored=0;gen=[]
    with torch.inference_mode():
        for i in range(0,min(128,len(rows)),4):
            loss,n,_=score(m,rows[i:i+4])
            total+=loss.item()*n;scored+=n
        samples=[r for r in rows[:24] if r['target']]
        if samples:
            starts=[r['start'] for r in samples]
            ids=torch.zeros((len(samples),max(starts)+12),dtype=torch.long,device=DEVICE)
            for i,r in enumerate(samples):ids[i,:starts[i]]=torch.tensor(r['ids'][:starts[i]],device=DEVICE)
            for pos in range(min(starts),max(starts)+12):
                active=[j for j,l in enumerate(starts) if l<=pos<l+12]
                if active:
                    z=m(ids[active,:pos])[:,-1,:]
                    ids[active,pos]=z[:,2:].argmax(-1)+2
            for r,row,a in zip(samples,ids.tolist(),starts):
                answer=TOK.decode(row[a:a+12])[0].strip()
                gen.append(dict(prompt=r['prompt'],expected=r['target'],reply=answer,correct=answer==r['target']))
    return dict(nll=total/scored,scored=scored,correct=sum(x['correct'] for x in gen),samples=gen)
def numpy_state():
    name,keys,pos,flag,value=np.random.get_state()
    return name,keys.tolist(),pos,flag,value
def restore_rng(s):
    random.setstate(s['python'])
    name,keys,pos,flag,value=s['numpy']
    np.random.set_state((name,np.array(keys,dtype=np.uint32),pos,flag,value))
    torch.set_rng_state(s['cpu'])
    if s['gpu'] is not None:torch.cuda.set_rng_state(s['gpu'])
def save_state(path,state):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(state,f);f.flush();os.fsync(f.fileno())
    chk=torch.load(tmp,map_location='cpu',weights_only=True)
    check(chk['step']==state['step'] and chk['signature']==state['signature'],'invalid snapshot')
    h=digest(tmp);replace(tmp,path)
    atomic(path.parent/'active.json',dict(file=path.name,sha256=h,step=state['step']))
def snapshot(folder):
    p=read(folder/'active.json')
    check(p['file'] in ['state0.pt','state1.pt'],'invalid state path')
    path=folder/p['file']
    check(digest(path)==p['sha256'],'snapshot checksum mismatch')
    return torch.load(path,map_location='cpu',weights_only=True)
def run(key,until=None,export=True):
    folder=runpath(key);cfg=read(folder/'recipe.json')
    signature=digest(folder/'recipe.json')
    import jobs
    path=jobs.pinned_parent(cfg)
    check(digest(path)==cfg['parent_hash'] and digest(VOCAB)==cfg['tokenizer'] and digest(folder/'data.json')==cfg['dataset'],'recipe inputs changed')
    check(not (folder/'candidate.reggie').exists(),'Completed run already exported')
    data=read(folder/'data.json')['rows']
    train=[r for r in data if r['split']=='train']
    dev=[r for r in data if r['split']=='dev']
    step=0;history=[];start=time.monotonic()
    def status(name,**kw):
        atomic(folder/'status.json',dict(state=name,step=step,pid=os.getpid(),history=history,**kw))
    status('loading')
    env=boot()
    check(env['free_mib']>2600,'Insufficient GPU headroom')
    check(shutil.disk_usage(folder).free>(7500 if cfg['scope']=='full' else 1800)*1048576,'Insufficient disk')
    seed=cfg['seed'];torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    m,r=load(path)
    params={}
    for k,p in m.named_parameters():
        enable=cfg['scope']=='full' or k.startswith('lnf.') or k.startswith('blocks.15.' if cfg['scope']=='block' else 'blocks.15.w2.')
        p.requires_grad_(enable)
        if enable:params[k]=p
    opt=torch.optim.AdamW(params.values(),lr=cfg['lr'],foreach=False)
    env['trainable']=sum(v.numel() for v in params.values())
    active=folder/'active.json'
    if active.exists():
        s=snapshot(folder)
        check(s['signature']==signature and all(s['env'][k]==env[k] for k in ('gpu','torch','cuda','trainable')),'resume configuration changed')
        with torch.no_grad():
            for k,p in params.items():p.copy_(s['weights'][k])
        opt.load_state_dict(s['optimizer'])
        step=s['step'];history=s['history'];restore_rng(s)
        del s
    else:atomic(folder/'before.json',evaluation(m,dev))
    stop=until or cfg['steps']
    check(step<=stop<=cfg['steps'],'invalid stop')
    m.train()
    status('running',env=env)
    while step<stop:
        tick=time.monotonic()
        rows=random.sample(train,min(cfg['batch'],len(train)))
        opt.zero_grad(set_to_none=True)
        loss,n,tokens=score(m,rows)
        check(torch.isfinite(loss).item(),'nonfinite loss')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.0,error_if_nonfinite=True)
        opt.step();sync()
        step+=1
        history.append(dict(step=step,ids=[a['id'] for a in rows],loss=loss.item(),grad=grad.item(),scored=n,tokens=tokens,seconds=time.monotonic()-tick))
        pause=(folder/'PAUSE').exists()
        if step%8==0 or step==stop or pause:
            check(all(torch.isfinite(v).all().item() for v in params.values()),'bad parameters')
            dest='state1.pt' if active.exists() and read(active)['file']=='state0.pt' else 'state0.pt'
            save_state(folder/dest,dict(signature=signature,step=step,weights={k:v.detach().cpu() for k,v in params.items()},
                 optimizer=opt.state_dict(),history=history,env=env,python=random.getstate(),numpy=numpy_state(),cpu=torch.get_rng_state(),gpu=gpu_rng()))
        status('running',env=env)
        if pause:
            (folder/'PAUSE').unlink(missing_ok=True)
            if step<cfg['steps']:status('paused',env=env);return
    if step<cfg['steps']:status('paused',env=env);return
    status('evaluating',env=env)
    after=evaluation(m,dev)
    atomic(folder/'after.json',after)
    if export:
        metadata=dict(model='FG3',context=r.metadata['context'],depth=16,factor=r.metadata['factor'],step=step,
                      parent_sha256=cfg['parent_hash'],parent_step=r.metadata['step'],foundry_recipe=signature)
        dst=folder/'candidate.reggie'
        rt.save(dst,{k:p.detach().cpu().numpy() for k,p in m.named_parameters()},metadata,r.tokenizer)
        reloaded,_=load(dst)
        again=evaluation(reloaded,dev)
        check(again==after,'export changed dev output')
        atomic(folder/'export.json',dict(sha256=digest(dst),bytes=dst.stat().st_size,verified=True))
    env['peak_mib']=peak()
    status('complete',env=env,elapsed=time.monotonic()-start)
def compare(a,b):
    def eq(x,y,path):
        if isinstance(x,torch.Tensor):check(torch.equal(x,y),path)
        elif isinstance(x,dict):
            check(x.keys()==y.keys(),path)
            for k in x:eq(x[k],y[k],path+'/'+str(k))
        elif isinstance(x,(tuple,list)):
            check(len(x)==len(y),path)
            for i,(p,q) in enumerate(zip(x,y)):eq(p,q,path+'/'+str(i))
        else:check(x==y,path)
    for k in ('weights','optimizer','cpu','gpu','python','numpy','step'):eq(a[k],b[k],k)
    for rows in [a['history'],b['history']]:
        for row in rows:row.pop('seconds',None)
    eq(a['history'],b['history'],'metrics')
    return dict(exact=True,steps=a['step'],metrics=True,trainable=a['env']['trainable'],rng=['python','numpy','cpu']+(['cuda'] if a['gpu'] is not None else []))
if __name__=='__main__':
    init()
    key=sys.argv[1]
    if key=='compare':
        import torch
        print(json.dumps(compare(snapshot(runpath(sys.argv[2])),snapshot(runpath(sys.argv[3])))))
    else:
        try:
            with __import__('jobs').global_lock(1):
                try:run(key,int(sys.argv[2]) if len(sys.argv)>2 else None,'--no-export' not in sys.argv)
                except BaseException as exc:
                    folder=runpath(key)
                    if folder.exists():
                        old=read(folder/'status.json');old.update(state='error',error=str(exc))
                        atomic(folder/'status.json',old)
                    raise
        except Timeout:raise SystemExit('GPU slot busy')
