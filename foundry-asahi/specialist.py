"""Independent span-reader experiment. No generated prose or changes to FG3."""
from pathlib import Path
import sys,re,math,random,statistics
import core as c,sigma
import torch
from torch import nn
VALUE=re.compile(r'[+-]\d+\.\d+ (?:mm|mV|kPa)')
def features(prompt,interact):
    lines=prompt.splitlines()
    # Only the unannotated prompt is visible. Separate records by measurement span.
    evidence=[s for s in lines if VALUE.search(s)]
    query=' '.join(s for s in lines if not VALUE.search(s))
    candidates=[]
    for i,s in enumerate(evidence):
        match=VALUE.search(s)
        words=set(re.findall(r'[a-z]+',s.casefold()))
        ask=set(re.findall(r'[a-z]+',query.casefold()))
        # Lexical overlap over names unseen in training. Do not use the target or support labels.
        shared=words&ask-{'a','the','for','at','mm','mv','kpa','to','what','me','in','of','was','reading','value','by','recorded'}
        overlap=len(shared) if interact else 0
        other=sum(1 for j,v in enumerate(evidence) if j!=i and (words&set(re.findall(r'[a-z]+',v.casefold()))-{'a','the','mm','mv','kpa'}))
        candidates.append((match[0],[1.,i,float(len(evidence)),float('revision' in words),float('approved' in words),
                                         float('proposed' in words),float('unknown' in ask),overlap,float(other),float('started' in words)]))
    while len(candidates)<2:candidates.append(('',[0.]*10))
    candidates.append(('Unknown',[1.,-1.,float(len(evidence)),0.,0.,0.,float('unknown' in query.lower()),0.,0.,0.]))
    return candidates
def dataset(rows,interact):
    data=[features(r['prompt'],interact) for r in rows]
    options=[[v for v,f in cs] for cs in data]
    X=torch.tensor([[f for _,f in cs] for cs in data])
    y=torch.tensor([opt.index(r['target']) for opt,r in zip(options,rows)])
    return X,y,options
def train(rows,dev,seed,interact):
    torch.manual_seed(seed);rng=random.Random(seed)
    X,y,_=dataset(rows,interact)
    clf=nn.Sequential(nn.Linear(30,48),nn.Tanh(),nn.Linear(48,3))
    opt=torch.optim.AdamW(clf.parameters(),lr=.015)
    for step in range(240):
        ids=rng.sample(range(len(rows)),32)
        logits=clf(X[ids].flatten(1))
        loss=torch.nn.functional.cross_entropy(logits,y[ids])
        opt.zero_grad();loss.backward();opt.step()
    xx,_,options=dataset(dev,interact)
    with torch.no_grad():ids=clf(xx.flatten(1)).argmax(-1).tolist()
    replies=[dict(r,reply=o[i],expected=r['target'],channel='span reader') for r,o,i in zip(dev,options,ids)]
    return dict(metrics=sigma.metrics(replies),raw=replies,weights={k:t.tolist() for k,t in clf.state_dict().items()})
def experiment():
    torch.set_num_threads(1)
    rows=[r for r in sigma.bank()['rows'] if r['skill']!='write']
    training=[r for r in rows if r['split']=='train']
    dev=[r for r in rows if r['split']=='dev']
    results={};out=c.DATA/'specialists';out.mkdir(exist_ok=True)
    for seed in (631,632,633):
        for interaction in (False,True):
            name=('interaction-' if interaction else 'control-')+str(seed)
            rec=train(training,dev,seed,interaction)
            c.atomic(out/(name+'.json'),rec)
            results[name]=rec['metrics']
    result=dict(channel='closed candidate span selection',train=len(training),dev=len(dev),seeds=[631,632,633],
        excludes='sentence generation',source='procedural Sigma v2',results=results,
        first=sigma.baseline(dev,True),last=sigma.baseline(dev,False))
    c.atomic(out/'report.json',result)
    return result
if __name__=='__main__':
    c.init()
    for k,v in experiment()['results'].items():print(k,v['exact'],v['pairs'],v['withhold'])

