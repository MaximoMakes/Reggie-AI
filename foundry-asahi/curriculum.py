"""Controlled public experiment. No Study data, sealed material or FG3 weights."""
import random,time,collections,argparse
from pathlib import Path
import core as c,intake,practice_data,practice_probe,jobs
import torch,writer as w,reggie
from practice_train import evaluate
from practice import LAB,prompt
SKILLS=('polarity','negation','time','unrelated')
SEEDS=(631,632,633)
ARMS=('shuffle','paired','balanced')
def create(test=False):
    rng=random.Random(10033 if test else 72465)
    people=('Esme Aliyah Royden Beau Agnes Lynne Leo Percy' if test else 'Hanna Teo Svetlana Lucien Garth Hollis Ronny Paolo Nathalie Hazel Enzo Augustus').split()
    units=('m/s² g/L hPa nF N·m' if test else 'dB V mm W kPa kJ/mol').split()
    original=(['What did {} enter before the change?', 'Give the earliest submission from {}.'] if test else
        ['Give the original value for {}.','What was the initial reading for {}?','What did {} record first?', 'Before any changes what did {} report?', 'What is the earliest reading under {}?'])
    current=(['What is the final number on file for {}?', 'Please return the latest value under {}.'] if test else
        ['Give the current value for {}.','What was the updated reading for {}?', 'What did {} record?', 'What is the latest reading for {}?', 'Give me the final entry for {}.'])
    bases=(['The old sheet puts {a} at {x}.','{x} appears beside {a} on the first sheet.'] if test else
        ['{a} recorded {x}.','The first measurement for {a} was {x}.','Entry from {a}: {x}.','{x} was the reading for {a}.'])
    edits=(['Revised figure for {a} of {v} was {verb} in the afternoon.', 'For {a}, a panel {verb} the replacement of {v} yesterday.'] if test else
        ['For {a}, the change to {v} was {verb}.','The committee {verb} {v} for {a}.',
         '{a} requested {v}. It was {verb}.','Revised entry for {a}: {v} ({verb}).'])
    out=[]
    for pair in range(96 if test else 640):
        skill=SKILLS[pair%4] if test else ['polarity']*5+['negation']*2+['time']*2+['unrelated']
        if not test:skill=skill[pair%10]
        a,b=rng.sample(people,2);unit=rng.choice(units)
        def number():
            return rng.choice(['+','-',''])+str(rng.randrange(1,4500))+'.'+str(rng.randrange(100,1000))+' '+unit
        x,y,v=number(),number(),number()
        while len({x,y,v})!=3:x,y,v=number(),number(),number()
        pos,neg=rng.choice([('accepted','declined'),('approved','rejected'),('authorized','denied'),('confirmed','refused')])
        notword=rng.choice(['never','not'])
        order=rng.sample([0,1,2],3); base,edit=rng.choice(bases),rng.choice(edits)
        prev,now=rng.choice(original),rng.choice(current)
        reverse=rng.choice([0,1])
        for j in (0,1):
            positive=j!=reverse
            who=b if skill=='unrelated' else a
            verb=pos if positive or skill=='time' else (notword+' '+pos if skill=='negation' else neg)
            lines=[base.format(a=a,x=x),base.format(a=b,x=y),edit.format(a=who,v=v,verb=verb)]
            ask=(prev if skill=='time' and not positive else now).format(a)
            val=v if positive and who==a else x
            out.append(dict(pair=pair,question=ask,evidence=[lines[n] for n in order],skill=skill,target=f'{a} recorded {val}.'))
    return out

def draw(mode,rows,rng,step,groups):
    if mode=='shuffle':return rng.sample(range(len(rows)),24)
    if mode=='paired':pairs=rng.sample(range(len(rows)//2),12)
    else:pairs=[pair for skill in SKILLS for pair in rng.sample(groups[skill],3)]
    indices=[p*2+k for p in pairs for k in [0,1]]
    rng.shuffle(indices)
    return indices

def fit(source,dev,rows,seed,mode,device,steps,dest):
    orig=w.load_model(source)
    torch.manual_seed(seed)
    m=w.Writer(True,True,5);m.phrases=True;m.broadcast=True
    state={k:v for k,v in orig.state_dict().items() if not k.startswith('original.')}
    emb=state['emb.weight']
    state['emb.weight']=torch.cat((emb,emb[3]+torch.randn(len(w.CUES),32)*.13))
    m.load_state_dict(state);m.to(device).train()
    train=[w.encode(r,True,5,True) for r in rows]
    replay=[w.encode(r,True,5,True) for r in practice_data.cases()]
    rng=random.Random(seed);back=random.Random(seed+1100)
    groups={k:[r['pair'] for r in rows[::2] if r['skill']==k] for k in SKILLS}
    opt=torch.optim.AdamW(m.parameters(),lr=.0015)
    trace=[];hist=[];processed=0;scored=0;counts=collections.Counter();start=time.perf_counter()
    for i in range(steps):
        ids=draw(mode,rows,rng,i,groups);old=back.sample(range(len(replay)),8)
        counts.update(rows[j]['skill'] for j in ids)
        hist.append([ids,old]);selected=[train[j] for j in ids]+[replay[j] for j in old]
        scored+=sum(len(r[3]) for r in selected);processed+=sum(len(r[0])+len(r[3]) for r in selected)
        x,f,p,y=w.batch(selected,device)
        loss=-(m(x,f,p)*y).sum(-1)[p.ne(0)].clamp_min(1e-12).log().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if not i or (i+1)%40==0:trace.append([i+1,loss.item()])
    if device=='cuda':torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    m.original=orig.original
    metadata=dict(model='FoundryWriter5',match=True,phrases=True,protect=True,broadcast=True,compound=True,
        source_only=True,seed=seed,step=steps,mode=mode,lesson_sha256=intake.stable(rows),parent_sha256=c.digest(source))
    reggie.save(dest,{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()},metadata,w.TIME)
    tests=evaluate(source,dest,dev)
    return dict(metadata=metadata,trace=trace,draws=intake.stable(hist),sha256=c.digest(dest),seconds=seconds,
        processed=processed,scored=scored,counts=counts,tests=tests)
def main(out,device,steps):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False,parents=True);rows=create()
    tests=dict(new=create(True),transfer=practice_probe.rows(),revisions=practice_data.cases(True),previous=w.final_set())
    assert len(set(map(prompt,rows)))==len(rows)
    assert not set(map(prompt,rows+practice_data.cases()))&set(map(prompt,sum(tests.values(),[])))
    summary=dict(primary='complete pairs on 96 public scenarios',seeds=SEEDS,steps=steps,batch=32,
        mixture='24 new draws, 8 earlier course draws',device=device,train_sha=intake.stable(rows),
        evaluation={k:intake.stable(v) for k,v in tests.items()},arms={})
    c.atomic(out/'report.json',summary)
    for seed in SEEDS:
        src=LAB/f'revision-{seed}.reggie'
        assert c.digest(src)==next(r['sha256'] for r in c.read(LAB/'editions.json') if r['id']==src.stem)
        for mode in ARMS:
            key=f'{mode}-{seed}'
            r=fit(src,tests,rows,seed,mode,device,steps,out/(key+'.reggie'))
            c.atomic(out/(key+'.json'),r)
            z=r.pop('tests');r['scores']={k:{side:t[side]['score'] for side in ('parent','candidate')} for k,t in z.items()}
            summary['arms'][key]=r;c.atomic(out/'report.json',summary)
            print(key,round(r['seconds'],2),[(k,v['parent']['pairs'],v['candidate']['pairs']) for k,v in r['scores'].items()],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    ap.add_argument('--steps',type=int,default=240)
    a=ap.parse_args();c.check(1<=a.steps<=600,'Choose 1 to 600 steps')
    c.DATA.mkdir(exist_ok=True,parents=True)
    with jobs.global_lock(1):
        if a.device=='cuda':
            from train2 import validate_free
            validate_free()
        main(a.output,a.device,a.steps)

