"""Train compact readers under matched example draws. Save public evaluation receipts separately."""
from pathlib import Path
import time,math,random,sys,torch,json,argparse
import core as c,reader,reader_trial,reader_batch,reader_report as old,reggie,writer,binding_data,practice_data,intake,jobs
def sets():
    return {**c.read(c.ROOT/'evidence/reader-raw.json')['inputs'],
        'field':c.read(c.ROOT/'evidence/reader-field.json')['inputs'],'binding':binding_data.cases(True)}
def data(extra=False):
    return reader_trial.trainset(True)+binding_data.cases()+(binding_data.missing() if extra else [])
def assess(net,sets):
    results={};raw={}
    for k,items in sets.items():
        answers=reader.generate(net,items)
        results[k]=practice_data.describe(items,answers)
        raw[k]=[[v['reply'],v['stop'],v['copied_lines']] for v in answers]
    return results,raw
def run(out,device='cuda',seeds=(631,632,633),widths=(48,64,96),steps=1600,extra=False,subject=False):
    torch.set_num_threads(2);out.mkdir(exist_ok=False,parents=True)
    if device=='cuda':
        from train2 import validate_free
        validate_free()
    start=time.perf_counter()
    rows=data(extra);tests=sets()
    tests['missing']=binding_data.missing(True)
    reader_trial.check_data(rows,tests)
    mode='subject' if subject else 'clauses'
    items=[reader.encode(r,True,mode) for r in rows]
    batch=reader_batch.Batches(items,device)
    info=dict(mode=mode,extra=extra,data_sha256=intake.stable(rows),cases={k:intake.stable(v) for k,v in tests.items()},rows=len(items),cache=batch.cache_bytes,
        prep=round(time.perf_counter()-start,3),device=device,steps=steps,seeds=seeds,widths=widths,batch=64,arms={})
    c.atomic(out/'plan.json',info)
    print('Prepared',info['rows'],info['cache'],info['prep'],flush=True)
    def score(key,net,meta):
        score,raw=assess(net,tests)
        c.atomic(out/(key+'.json'),raw)
        info['arms'][key]=dict(meta,scores=score)
        c.atomic(out/'report.json',info)
        print(key,meta.get('seconds'),[(k,v['pairs']) for k,v in score.items()],flush=True)
    score('reader-631',writer.load_model(c.ROOT/'writers/reader-631.reggie'),dict())
    for seed in seeds:
        rng=random.Random(seed)
        draws=[[2*i+j for i in rng.sample(range(len(rows)//2),32) for j in [0,1]] for _ in range(steps)]
        for width in widths:
            key='w%d-%d'%(width,seed)
            torch.manual_seed(seed)
            m=reader.Reader(True,mode,width).to(device).train()
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=device=='cuda')
            start=time.perf_counter();trace=[]
            for i,idx in enumerate(draws):
                scale=min(1,(i+4)/30)*(.1+.9*(1+math.cos(math.pi*i/steps))/2)
                for g in opt.param_groups:g['lr']=.002*scale
                x,l,f,b,p,y=batch.select(idx)
                opt.zero_grad(set_to_none=True)
                prob=m(x,l,f,b,p).softmax(-1)
                loss=-(((prob*y).sum(-1).clamp_min(1e-20).log())*p.ne(0)).sum()/p.ne(0).sum()
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if i==0 or (i+1)%200==0 or i+1==steps:
                    trace.append([i+1,float(loss.detach()),float(grad)])
                    if i==0:print(key,'training',flush=True)
            duration=round(time.perf_counter()-start,3)
            file=out/(key+'.reggie')
            meta=dict(model='FoundryWriter7',compact=mode,linked=True,width=width,seed=seed,step=steps,
                source_only=True,compound=True,lesson_sha256=info['data_sha256'],examples=len(items),context=160)
            reggie.save(file,{name:x.detach().cpu().half().numpy() for name,x in m.state_dict().items()},meta,reader.V7)
            restored=writer.load_model(file)
            assert all(torch.equal(t.detach().cpu().half().float(),restored.state_dict()[n]) for n,t in m.state_dict().items())
            score(key,restored,dict(trace=trace,seconds=duration,draws=intake.stable(draws),sha256=c.digest(file),bytes=file.stat().st_size,parameters=sum(t.numel() for t in m.parameters())))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    ap.add_argument('--subject',action='store_true')
    ap.add_argument('--extra',action='store_true')
    ap.add_argument('--steps',default=1600,type=int);ap.add_argument('--seeds',type=int,nargs='+',default=[631,632,633])
    ap.add_argument('--widths',type=int,nargs='+',default=[48,64,96],choices=[48,64,96]);args=ap.parse_args()
    c.DATA.mkdir(parents=True,exist_ok=True)
    with jobs.global_lock(1):run(**vars(args))
