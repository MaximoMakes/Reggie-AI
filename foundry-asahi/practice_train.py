"""Bounded writer fine tuning and A/B scoring. Does not select a winner."""
import time,random,math
import core as c
import writer as w,reggie,torch
import practice_data as course
from pathlib import Path

def starter(source,expanded):
    old=w.load_model(source)
    if not expanded:return old
    net=w.Writer(old.matched,True,True)
    state=old.state_dict()
    base=state['emb.weight']
    extra=torch.randn(len(w.VERBS),base.shape[1])*0.15+base[3]
    state['emb.weight']=torch.cat((base,extra))
    net.load_state_dict(state,strict=True)
    return net

def optimize(plan,source,rows,dest,update):
    torch.set_num_threads(2)
    torch.manual_seed(plan['seed']);rng=random.Random(plan['seed'])
    device=plan['device']; n=plan['steps']
    expanded=plan['expanded']
    mixed=plan['source'].startswith('reader-')
    m=(w.load_model(source) if mixed else starter(source,expanded)).to(device).train()
    m.broadcast=plan.get('broadcast',False) and expanded
    m.phrases=plan.get('phrases',False)
    if mixed:
        import reader
    def pack(r):return reader.encode(r,True,m.compact) if mixed else w.encode(r,True,expanded,m.phrases)
    practice=[pack(r) for r in rows];replay=[pack(r) for r in w.build_examples('train',1200)]
    if mixed:
        from reader_batch import Batches
        cache=Batches(practice+replay,device,96*1024**2)
    opt=torch.optim.AdamW(m.parameters(),lr=plan.get('lr',.0015))
    trace=[];draws=[];total=0;scored=0
    start=time.monotonic()
    for i in range(n):
        ids=rng.sample(range(len(practice)),16) if len(practice)>=16 else rng.choices(range(len(practice)),k=16)
        back=rng.sample(range(len(replay)),16)
        draws.append((ids,back))
        selected=[practice[j] for j in ids]+[replay[j] for j in back]
        if mixed:
            total+=sum(len(v['ids'])+len(v['prev']) for v in selected)
            scored+=sum(len(v['prev']) for v in selected)
            x,loc,f,links,p,y=cache.select(ids+[len(practice)+j for j in back])
            probs=torch.softmax(m(x,loc,f,links,p),-1)
        else:
            total+=sum(len(v[0])+len(v[3]) for v in selected)
            scored+=sum(len(v[3]) for v in selected)
            x,f,p,y=w.batch(selected,device)
            probs=m(x,f,p)
        loss=-(probs*y).sum(-1)[p.ne(0)].clamp_min(1e-12).log().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%5==0 or i+1==n:
            trace.append(dict(step=i+1,loss=loss.item(),grad=norm.item()))
            update('training',i+1,trace)
    import intake
    if plan.get('protect'):m.original=w.load_model(source)
    if mixed:m.matched=True
    metadata=dict(broadcast=m.broadcast,phrases=m.phrases,protect=bool(plan.get('protect')),model='FoundryWriter4' if expanded else 'FoundryWriter3',match=m.matched,source_only=True,
                  seed=plan['seed'],step=n,examples=len(rows),lesson_sha256=intake.stable(rows),
                  parent_sha256=c.digest(source),compound=True)
    if mixed:metadata.update(model='FoundryWriter6',linked=m.linked,compact=m.compact,context=160)
    modern=mixed and m.revised==7
    if modern:metadata.update(model='FoundryWriter7',width=m.width)
    def exported(t):
        x=t.detach().cpu()
        return x.half() if modern else x
    reggie.save(dest,{k:exported(v).numpy() for k,v in m.state_dict().items()},metadata,reader.V7 if modern else reader.SPEC if mixed else w.REVISED if expanded else w.SPEC)
    reloaded=w.load_model(dest)
    c.check(all(torch.equal(exported(t).float(),reloaded.state_dict()[k]) for k,t in m.state_dict().items()),'Tensor mismatch after export')
    return dict(plan=plan,metadata=metadata,sha256=c.digest(dest),trace=trace,parameters=sum(t.numel() for t in m.parameters()),
                trained_parameters=sum(t.numel() for g in opt.param_groups for t in g['params']),
                batch_cache_bytes=cache.cache_bytes if mixed else 0,train_seconds=time.monotonic()-start,processed=total,supervised=scored,draws=intake.stable(draws),
                replay_sha256=intake.stable(w.build_examples('train',1200)),torch=str(torch.__version__),
                device_name=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU')

def evaluate(source,dest,suites):
    torch.set_num_threads(2)
    a,b=w.load_model(source),w.load_model(dest)
    tests={}
    for key,rows in suites.items():
        if not rows:continue
        arms={}
        for label,net in (('parent',a),('candidate',b)):
            replies=w.generate(net,rows,True)
            arms[label]=dict(score=course.describe(rows,replies),replies=replies)
        tests[key]=dict(cases=rows,**arms)
    return tests

def run(plan,source,train,dev,dest,update):
    result=optimize(plan,source,train,dest,update)
    update('evaluating',plan['steps'],result['trace'])
    result['tests']=evaluate(source,dest,dev)
    return result

