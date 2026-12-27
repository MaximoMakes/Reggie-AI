"""Public probes, separate forced choice feedback, free replies and retention."""
import math,collections,json,time,random
import torch
import torch.nn.functional as F
import worker as w, core as c, streams, sigma

@torch.inference_mode()
def reply(m,examples,limit=24):
    m.eval();result=[]
    for n in range(0,len(examples),8):
        chunk=examples[n:n+8]
        ids=[r['ids'][:r['start']] for r in chunk]
        starts=list(map(len,ids)); longest=max(starts)
        stop=min(limit,m.wpe.num_embeddings-longest+1)
        c.check(stop>0,'Prompt exceeds model context')
        x=torch.zeros((len(chunk),longest+stop),device=w.DEVICE,dtype=torch.long)
        for i,t in enumerate(ids):x[i,:len(t)]=torch.tensor(t,device=w.DEVICE)
        at=torch.tensor(starts,device=w.DEVICE)
        done=torch.zeros(len(chunk),dtype=torch.bool,device=w.DEVICE)
        idx=torch.arange(len(chunk),device=w.DEVICE)
        for j in range(stop):
            logits=m(x[:,:longest+j])[idx,at-1+j,2:]
            tokens=torch.where(done,2,logits.argmax(-1)+2)
            x[idx,at+j]=tokens;done|=tokens==2
            if done.all().item():break
        for r,line,start in zip(chunk,x.tolist(),starts):
            seq=line[start:start+j+1]
            raw=c.TOK.decode(seq)[0]
            clean=raw[1:] if raw.startswith(' ') else raw
            reason='eos' if 2 in seq else 'token_cap'
            result.append(dict(prompt=r.get('prompt',''),expected=r.get('target',''),reply=clean,raw=raw,
                correct=clean==r.get('target') and reason=='eos',stop=reason,skill=r.get('skill','answer'),
                answerable=r.get('answerable',True),pair=r.get('pair') or r['id'],change=r.get('change','single'),
                support_lines=r.get('support_lines',[]),evidence=r.get('evidence',[]),channel='free'))
    return result

@torch.inference_mode()
def errors(m,feedback):
    """Teacher-forced token error, measured only on the feedback split."""
    m.eval()
    wrong=collections.Counter();counts=collections.Counter()
    for i in range(0,len(feedback),8):
        part=feedback[i:i+8]
        x,y=w.batch(part);z=m(x).argmax(-1)
        for r,n,d in zip(part,((z!=y)&(y!=-100)).sum(1).tolist(),(y!=-100).sum(1).tolist()):
            counts[r['skill']]+=d;wrong[r['skill']]+=n
    return {k:wrong[k]/n for k,n in counts.items()}

@torch.inference_mode()
def evaluate(m,rows,retention,paired=False):
    m.eval()
    bpb={}
    for lane,items in retention.items():
        total=b=0
        for i in range(0,len(items),4):
            piece=items[i:i+4];loss,n,_=w.score(m,piece)
            total+=loss.item()*n
            b+=sum(sum(len(c.TOK.token_bytes(x)) for x in r['ids'][1:]) for r in piece)
        bpb[lane]=total/(math.log(2)*b)
    loss_sum=0;scored=0
    for i in range(0,min(128,len(rows)),2):
        loss,n,_=w.score(m,rows[i:i+2])
        loss_sum+=loss.item()*n;scored+=n
    examples=[r for r in rows if r.get('target') and r.get('skill')!='prose']
    answers=reply(m,examples if paired else examples[:24]) if examples else []
    report=dict(nll=loss_sum/scored if scored else None,scored=scored,bpb=bpb,
        correct=sum(v['correct'] for v in answers),samples=answers)
    if paired:
        report['sigma']=sigma.metrics(answers)
        report['shortcuts']={str(i):sigma.baseline(examples,i) for i in (True,False)}
    return report

def decision(before,after):
    if 'sigma' in after:return sigma.compare(before,after)
    hints=[]
    samples=after['samples']
    if not samples:hints.append('No answer-quality evidence')
    elif len(set(r['reply'] for r in samples))==1 and len(set(r['expected'] for r in samples))>1:hints.append('Constant guess')
    if samples and after['correct']<=before['correct']:hints.append('No exact-answer improvement')
    if not before['bpb']:hints.append('No prose probes')
    for k,v in before['bpb'].items():
        if after['bpb'][k]>v*1.05:hints.append(k+' regression')
    return dict(flags=hints,decision='keep parent' if hints else 'needs independent review')

def blind(folder):
    before=c.read(folder/'before.json');after=c.read(folder/'after.json')
    c.check(before and after and before['samples'],'No samples to review')
    rows=[];key={}
    rng=random.SystemRandom()
    for i,(a,b) in enumerate(zip(before['samples'],after['samples'])):
        flip=rng.randrange(2)
        key[i]='B' if flip else 'A'
        rows.append(dict(id=i,prompt=a['prompt'],A=[a,b][flip].get('raw',[a,b][flip]['reply']),
                         B=[b,a][flip].get('raw',[b,a][flip]['reply']),verdict='',notes=''))
    stamp=c.uuid.uuid4().hex[:10]
    c.atomic(folder/('answer-key-'+stamp+'.json'),key)
    p=folder/('blind-'+stamp+'.jsonl')
    p.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf8')
    return str(p)

