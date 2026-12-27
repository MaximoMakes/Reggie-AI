"""Matched training budgets and public audits for the evidence-line writer."""
from pathlib import Path
import argparse,random,time,math,collections
import core as c,reader,reader_data,writer,reggie,intake,jobs,practice_data,practice
import torch
from torch.nn import functional as F
def train(data,source,seed,steps,device,linked,dest,progress=None,compact=False):
    torch.manual_seed(seed);rng=random.Random(seed)
    net=reader.Reader(linked,compact)
    if source:
        old=reggie.Reader(source)
        assert old.metadata['linked']==linked
        net=reader.load(old)
    net.to(device).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.01)
    samples=[reader.encode(r,True,net.compact) for r in data]
    sizes=[len(r['ids']) for r in samples]
    trace=[];draws=[];processed=scored=0;start=time.perf_counter()
    for i in range(steps):
        ids=rng.sample(range(len(data)//2),32)
        ids=[j*2+k for j in ids for k in (0,1)]
        draws.append(ids)
        selected=[samples[k] for k in ids]
        processed+=sum(sizes[k] for k in ids);scored+=sum(len(r['prev']) for r in selected)
        x,loc,feat,links,p,labels=reader.pack(selected,device)
        scale=min(1,(i+4)/25)*(.12+.88*(1+math.cos(math.pi*(i/steps)))/2)
        for g in opt.param_groups:g['lr']=.0018*scale
        prob=F.softmax(net(x,loc,feat,links,p),dim=-1)
        loss=-(((prob*labels).sum(-1).clamp_min(1e-20).log())*p.ne(0)).sum()/p.ne(0).sum()
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%100==0 or i+1==steps:
            trace.append([i+1,loss.item(),norm.item()])
            if progress:progress(i+1,trace)
    meta=dict(model='FoundryWriter6',linked=linked,compact=net.compact,seed=seed,step=steps,examples=len(data),lesson_sha256=intake.stable(data),
              source_only=True,context=160,compound=True)
    if source:meta['parent_sha256']=c.digest(source)
    reggie.save(dest,{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()},meta,reader.SPEC)
    reload=reader.load(reggie.Reader(dest))
    assert all(torch.equal(t.cpu(),reload.state_dict()[k]) for k,t in net.state_dict().items())
    return dict(sha256=c.digest(dest),metadata=meta,seconds=time.perf_counter()-start,draws=intake.stable(draws),
                trace=trace,processed=processed,scored=scored,parameters=sum(v.numel() for v in net.parameters()))
def sets():
    prior=c.read(c.ROOT/'evidence/curriculum-raw.json')['cases']
    return {'fresh':reader_data.build(True),**prior}
def trainset(varied=False):
    import curriculum
    data=reader_data.build()+practice_data.cases()+curriculum.create()+writer.build_examples('train',320)
    if varied:data+=reader_data.varied()
    seen={};unique=[]
    for i in range(0,len(data),2):
        pair=data[i:i+2];known=False
        for r in pair:
            k=practice.prompt(r)
            if k in seen:known=True
            c.check(seen.setdefault(k,r['target'])==r['target'],'contradictory prompt')
        if not known:unique.extend(pair)
    data=unique
    return data
def check_data(rows,tests):
    all_tests=sum(tests.values(),[])
    for key in (practice.prompt,practice.notes_key):
        c.check(not set(map(key,rows))&set(map(key,all_tests)),'Held out example reached practice')
def run(dest,device,steps,seeds,compact=False,varied=False):
    dest.mkdir(exist_ok=False,parents=True);c.DATA.mkdir(parents=True,exist_ok=True)
    trainrows=trainset(varied);tests=sets()
    check_data(trainrows,tests)
    info=dict(inputs=intake.stable(trainrows),tests={k:intake.stable(v) for k,v in tests.items()},
         steps=steps,seeds=seeds,compact=compact,varied=varied,examples=len(trainrows),device=device,batch=64,arms={})
    c.atomic(dest/'plan.json',info)
    c.atomic(dest/'cases.json',tests)
    for seed in seeds:
        for arm in ['linked','independent']:
            key=arm+'-'+str(seed);path=dest/(key+'.reggie')
            def progress(n,t):
                if n%300==0 or n==1:print(key,n,round(t[-1][1],4),flush=True)
            result=train(trainrows,None,seed,steps,device,arm=='linked',path,progress,compact)
            model=reader.load(reggie.Reader(path))
            answers={k:reader.generate(model,rows) for k,rows in tests.items()}
            result['scores']={k:practice_data.describe(rows,answers[k]) for k,rows in tests.items()}
            c.atomic(dest/(key+'.json'),answers)
            info['arms'][key]=result;c.atomic(dest/'report.json',info)
            print(key,round(result['seconds'],2),[(k,r['pairs'],r['total'],r['withheld'],r['holds']) for k,r in result['scores'].items()],flush=True)
    print('Done',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--seeds',type=int,nargs='+',default=[631,632,633]);ap.add_argument('--compact',action='store_true');ap.add_argument('--focus',action='store_true');ap.add_argument('--varied',action='store_true');a=ap.parse_args()
    torch.set_num_threads(3);c.DATA.mkdir(exist_ok=True,parents=True)
    c.check(len(set(a.seeds))==len(a.seeds) and 1<=len(a.seeds)<=8 and 1<=a.steps<=5000,'Check seeds and budget')
    with jobs.global_lock(1):
        if a.device=='cuda':
            from train2 import validate_free
            validate_free()
        run(a.out,a.device,a.steps,a.seeds,'focus' if a.focus else a.compact,a.varied)

