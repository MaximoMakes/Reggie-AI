"""Foundry v2 jobs. Use jobs.submit to create data-pinned recipes."""
import worker as w
from core import *
import torch, math,copy,shutil,hashlib,traceback
import numpy as np
import jobs,streams,measure,sigma,reggie
from collections import Counter,defaultdict

def rng_state():
    return dict(python=random.getstate(),numpy=w.numpy_state(),cpu=torch.get_rng_state(),gpu=w.gpu_rng())
def validate_free():
    if w.device()=='cpu':return
    import subprocess
    try:
        proc=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],timeout=6,capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        util,free=map(int,proc.stdout.splitlines()[0].split(','))
        check(free>3000 and util<60,'GPU busy. Wait before retrying.')
    except (OSError,IndexError):raise ValueError('Cannot verify NVIDIA availability')
def forward(m,rows,params,recipe,do_train=True):
    n=sum(len(r['ids'])-r['start'] for r in rows)
    pieces=recipe['micro'];m.recompute=recipe.get('recompute',False)
    total=0.;per=Counter();counts=Counter()
    for i in range(0,len(rows),pieces):
        part=rows[i:i+pieces]
        x,y=w.batch(part)
        with torch.autocast(w.DEVICE,enabled=recipe['dtype']=='bf16',dtype=torch.bfloat16):
            logits=m(x)
            # Token-weighted accumulation. Never average unequal microbatch means.
            losses=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction='none').view_as(y)
            obj=losses.sum()/n
        if do_train:obj.backward()
        total+=obj.detach().item()
        for item,l in zip(part,losses.detach().sum(1).tolist()):
            skill=item.get('skill','answer')
            per[skill]+=l;counts[skill]+=len(item['ids'])-item['start']
    check(math.isfinite(total),'Nonfinite loss')
    return total,n,{k:v/counts[k] for k,v in per.items()}

def calibrate(m,rows,params,cfg):
    trace=[];state=rng_state()
    m.eval()
    types=['fp32']+(['bf16'] if w.DEVICE=='cuda' and torch.cuda.is_bf16_supported() and cfg['precision']!='fp32' else [])
    try:
        for dtype in types:
            for micro in (1,2,4,8,16,32):
                if micro>len(rows):continue
                for rc in ([False,True] if cfg['scope']=='full' else [False]):
                    rec=dict(micro=micro,dtype=dtype,recompute=rc)
                    try:
                        if w.DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
                        for j in range(3):
                            m.zero_grad(set_to_none=True)
                            if rc:
                                m.train()
                                for mod in m.modules():
                                    if not hasattr(mod,'blocks'):mod.eval()
                            else:m.eval()
                            w.sync();t=time.perf_counter()
                            loss,_,_=forward(m,rows,params,rec)
                            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),float('inf'),error_if_nonfinite=True)
                            w.sync();duration=time.perf_counter()-t
                            if j==1:dur=duration
                        if not trace:ref=loss
                        trace.append(dict(**rec,seconds=(dur+duration)/2,nll=loss,grad=norm.item(),
                            peak_mib=w.peak(),
                            ok=abs(loss-ref)<=max(.01,.025*ref) and (w.DEVICE=='cpu' or torch.cuda.mem_get_info()[0]>1024**3)))
                    except torch.cuda.OutOfMemoryError:
                        m.zero_grad(set_to_none=True);torch.cuda.empty_cache();continue
        good=[r for r in trace if r['ok'] and (cfg['precision']=='auto' or cfg['precision']==r['dtype'])]
        check(good,'No stable microbatch fits')
        best=min(good,key=lambda z:z['seconds'])
        return dict(chosen={k:best[k] for k in ('micro','dtype','recompute')},trials=trace)
    finally:
        m.zero_grad(set_to_none=True);m.train();w.restore_rng(state)

def trainer(m,scope):
    params={}
    for k,p in m.named_parameters():
        train=scope=='full' or k.startswith('lnf.') or k.startswith('blocks.15.' if scope=='block' else 'blocks.15.w2.')
        p.requires_grad_(train)
        if train:params[k]=p
    return params

def data_sources(data,cfg):
    mix=streams.Mixer(data['mix'],cfg['length'],True) if data.get('mix') else None
    if mix:check(mix.pins==data['pins'],'New corpus or rule version')
    replay=streams.Mixer({'legacy/english':1,'legacy/stories':1},cfg['length'],True) if cfg['replay'] else None
    if replay:check(replay.pins==cfg['replay_pins'],'Changed retention streams')
    return mix,replay
def sample(train,mix,replay,step,cfg,errors):
    n=cfg['batch'];seed=cfg['seed']*1000003+step
    rng=random.Random(seed)
    if mix:return mix.sample(rng,n)
    if cfg['arm']:
        keep=2 if replay else 0
        items=sigma.sample(train,rng,n-keep,cfg['arm'],errors)
        return items+(replay.sample(random.Random(seed+37),keep) if keep else [])
    return rng.choices(train,k=n)

def export(d,m,r,cfg,report,dev,retention):
    meta=dict(model='FG3',context=r.metadata['context'],depth=16,factor=r.metadata['factor'],step=cfg['steps'],
              parent_sha256=cfg['parent_hash'],parent_step=cfg['parent_step'],foundry_recipe=digest(d/'recipe.json'))
    dst=d/'candidate.reggie'
    # Preserve original precision of frozen parameters. Never downcast updated tensors.
    arrays={k:p.detach().cpu().numpy().astype('<f2' if not p.requires_grad and r.index[k]['codec']=='f16' else '<f4',copy=False)
            for k,p in m.named_parameters()}
    reggie.save(dst,arrays,meta,r.tokenizer)
    rr=reggie.Reader(dst)
    for k,v in arrays.items():check(np.array_equal(rr[k],v),'Export mismatch '+k)
    loaded,_=w.load(dst)
    again=measure.evaluate(loaded,dev,retention,bool(cfg['arm']))
    check(again==report,'Reopened export changed results')
    atomic(d/'export.json',dict(sha256=digest(dst),bytes=dst.stat().st_size,verified=True,changed_tensors=sum(not np.array_equal(rr[k],r[k]) for k in arrays)))
def save(d,state):
    active=d/'active.json'
    if active.exists():
        pointer=read(active)
        atomic(d/'previous.json',pointer)
    else:pointer={}
    dest='state1.pt' if pointer.get('file')=='state0.pt' else 'state0.pt'
    w.save_state(d/dest,state)
    check(digest(d/dest)==read(active)['sha256'],'Commit checksum failed')
def fallback(d):
    prev=read(d/'previous.json')
    check(prev['file'] in ('state0.pt','state1.pt') and digest(d/prev['file'])==prev['sha256'],'No valid previous snapshot')
    atomic(d/'active.json',prev)

def run(key,stop=None,bench=False):
    d=runpath(key)
    history=[];step=0;env={};cal={};lastsave=0.;safe=0;events=[]
    start=time.time()
    def update(state,**more):
        elapsed=sum(r['seconds'] for r in history)
        processed=sum(r['tokens'] for r in history);scored=sum(r['scored'] for r in history)
        unique=len({i for r in history for i in r['ids']})
        speed=processed/max(elapsed,1e-7)
        remaining=(cfg['steps']-step) if history else 0
        eta=remaining*elapsed/max(1,step)+math.ceil(remaining/cfg['interval'])*lastsave if history else None
        atomic(d/'status.json',dict(state=state,step=step,history=history[-300:],processed=processed,scored=scored,
            unique=unique,throughput=speed,eta=eta,last_save=lastsave,safe_step=safe,env=env,
            calibration=cal,elapsed=time.time()-start,events=events[-10:],pid=os.getpid(),**more))
    try:
        cfg,path,data=jobs.verify_inputs(d)
        if (d/'export.json').exists():
            # Crash after committing the export but before the final UI status.
            receipt=read(d/'export.json')
            check(receipt['verified'] and digest(d/'candidate.reggie')==receipt['sha256'],'Changed export')
            reader=reggie.Reader(d/'candidate.reggie');reader.verify()
            check(reader.metadata['foundry_recipe']==digest(d/'recipe.json'),'Wrong export recipe')
            info=read(d/'status.json')
            info.update(state='complete',step=cfg['steps'],decision=read(d/'decision.json'))
            atomic(d/'status.json',info);return
        signature=digest(d/'recipe.json')
        update('loading')
        mix,replay=data_sources(data,cfg)
        train,feedback,dev=([r for r in data['rows'] if r['split']==split] for split in ('train','feedback','dev'))
        paired=bool(cfg['arm']);ret=streams.retention()
        check(shutil.disk_usage(d).free>cfg['estimate']['required']*.65,'Insufficient free space')
        validate_free();env=w.boot()
        seed=cfg['seed'];torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        m,parent_reader=w.load(path)
        params=trainer(m,cfg['scope'])
        env['trainable']=sum(p.numel() for p in params.values())
        opt=torch.optim.AdamW(params.values(),lr=cfg['lr'],foreach=False)
        errors={};active=d/'active.json'
        if active.exists() or (d/'previous.json').exists():
            from recovery import load as load_recovery
            s,issues=load_recovery(d,signature,env,lambda p:torch.load(p,map_location='cpu',weights_only=True))
            if issues:events.append('Restored previous verified snapshot. '+issues[0])
            with torch.no_grad():
                for k,p in params.items():p.copy_(s['weights'][k])
            opt.load_state_dict(s['optimizer']);w.restore_rng(s)
            step=safe=s['step'];cal=s['calibration'];history=s['history'];errors=s['errors']
            del s
        else:
            if paired:errors=measure.errors(m,feedback)
            example=sample(train,mix,replay,0,cfg,errors)
            update('calibrating')
            cal=calibrate(m,example,params,cfg) if cfg['calibrate'] else dict(chosen=dict(micro=min(2,cfg['batch']),dtype='fp32',recompute=False),trials=[])
            atomic(d/'calibration.json',cal)
            if bench:
                update('benchmarked');return
            atomic(d/'before.json',measure.evaluate(m,dev,ret,paired))
        before=read(d/'before.json')
        chosen=cal['chosen']
        until=stop or cfg['steps'];check(step<=until<=cfg['steps'],'Bad stop')
        update('running')
        while step<until:
            if paired and step%8==0:
                errors=measure.errors(m,feedback)
                if cfg['arm']!='uniform' and len(set(errors.values()))==1 and step==0:
                    events.append('Feedback weights coincide. Reuse uniform run.')
                    update('coincident');return
            rows=sample(train,mix,replay,step,cfg,errors)
            m.train()
            while True:
                checkpoint=rng_state()
                try:
                    opt.zero_grad(set_to_none=True);tick=time.perf_counter()
                    loss,n,by=forward(m,rows,params,chosen)
                    grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True).item()
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True);torch.cuda.empty_cache();w.restore_rng(checkpoint)
                    if chosen['micro']<=1:raise
                    chosen['micro']//=2;events.append('OOM. Retrying before update with microbatch '+str(chosen['micro']))
            opt.step();w.sync();step+=1
            entry=dict(step=step,loss=loss,grad=grad,scored=n,tokens=sum(len(r['ids'])-1 for r in rows),
                       ids=[r['id'] for r in rows],by_task=by,seconds=time.perf_counter()-tick,lr=cfg['lr'],
                       feedback=errors if paired and (step-1)%8==0 else {})
            history.append(entry)
            pause=(d/'PAUSE').exists()
            if step%cfg['interval']==0 or pause or step==until:
                t=time.monotonic()
                check(all(torch.isfinite(v).all().item() for v in params.values()),'Nonfinite weights')
                check(shutil.disk_usage(d).free>env['trainable']*13+200000000,'Insufficient disk at checkpoint')
                save(d,dict(signature=signature,step=step,weights={k:v.detach().cpu() for k,v in params.items()},
                    optimizer=opt.state_dict(),history=history,env=env,calibration=cal,errors=errors,**rng_state()))
                atomic(d/'metrics.json',history)
                lastsave=time.monotonic()-t;safe=step
            env.update(peak_mib=w.peak(),reserved_mib=torch.cuda.max_memory_reserved()//1048576 if w.DEVICE=='cuda' else 0)
            if step%max(1,min(50,cfg['steps']//50))==0:update('running')
            if pause:
                (d/'PAUSE').unlink(missing_ok=True)
                if step<cfg['steps']:update('paused');return
        if step<cfg['steps']:update('paused');return
        update('evaluating')
        after=measure.evaluate(m,dev,ret,paired)
        atomic(d/'after.json',after)
        verdict=measure.decision(before,after)
        atomic(d/'decision.json',verdict)
        if cfg['export']:
            update('exporting')
            export(d,m,parent_reader,cfg,after,dev,ret)
        update('complete',decision=verdict)
    except BaseException as exc:
        info=read(d/'status.json')
        info.update(state='error',error=str(exc) or type(exc).__name__)
        atomic(d/'status.json',info)
        raise
if __name__=='__main__':
    init()
    with jobs.global_lock(1):
        run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2].isdigit() else None,'--bench' in sys.argv)

