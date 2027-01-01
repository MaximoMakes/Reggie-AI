"""A narrow, trainable measurement writer with learned generation and source copying.
The encoder sees raw evidence and the question. The test generator owns labels.
"""
import os,sys,math,json,re,random,hashlib,argparse,time
from pathlib import Path
import core as c
import torch
from torch import nn
import torch.nn.functional as F
import reggie, jobs

from writer_text import PATTERN,WORDS,LEX,SPEC,VERBS,REVISED,CUES,TIME,NUM,UNIT_WORD,COMPOUND,tokens,pieces,unpack
def index(t,revised=False):
    if revised==5 and t.lower() in CUES:return len(REVISED['lex'])+CUES.index(t.lower())
    if revised and t.lower() in VERBS:return len(LEX)+VERBS.index(t.lower())
    if t in LEX:return LEX.index(t)
    if t.lower() in LEX:return LEX.index(t.lower())
    return 4 if NUM.match(t) else 3
def build_examples(split,n,seed=179):
    """Paired changes in only the asked person, value, order or availability."""
    lane={'train':0,'dev':1,'challenge':2}[split]
    rng=random.Random(seed+lane*50000)
    people=[['Rui','Jo','Ina','Ted','Ola','Sal','Eve','Kai','Neve','Roy'],
            ['Miro','Thea','Fritz','Dena','Ari','Zuri'],
            ['Riva','Hector','Nell','Shan','Cleo','Euan']][lane]
    units=[['mm','kPa','mV','cm'],['dB','mL','kW','Hz'],['Torr','mol','nA','V']][lane]
    templates=[['{a}: {v}.','{a} recorded {v}.','The reading for {a} is {v}.','{v} was filed by {a}.','Entry from {a}: {v}.'],
               ['{a} logged {v}.','The sample attributed to {a} came to {v}.','{v} belongs to {a}.'],
               ['Under {a}, the register shows {v}.','Put {v} down against {a}.','{a} returned a figure of {v}.']][lane]
    prompts=[['What did {} record?','Give me the reading for {}.','Which value was filed by {}?'],
             ['Can you tell me the figure beside {}?','How did {} measure up?'],
             ['Pull up the result associated with {}.','I need the measurement that belongs to {}.']][lane]
    rows=[]
    for i in range(n):
        a,b,d,e=rng.sample(people,4)
        skill=['person','value','order','missing','conflict'][i%5]
        def number():
            places=rng.choice([[1,2],[3,4],[2,5]][lane])
            val=rng.randint(10,99) if lane==0 else rng.randint(101,9999)
            return rng.choice(['-','+',''])+str(val)+'.'+str(rng.randrange(10**places)).zfill(places)+' '+rng.choice(units)
        x,y,z,w=number(),number(),number(),number()
        fmt=rng.choice(templates);ask=rng.choice(prompts)
        data=[(a,x),(b,y)]+([(d,z)] if lane==2 or (lane==0 and rng.randrange(3)==1) else [])
        rng.shuffle(data)
        for side in (0,1):
            person=a
            records=list(data)
            if side:
                if skill=='person':person=b
                elif skill=='value':records=[(p,w if p==a else v) for p,v in records]
                elif skill=='order':records.reverse()
                elif skill=='missing':person=e
                elif skill=='conflict':records=[(a if p==b else p,v) for p,v in records]
            lines=[fmt.format(a=p,v=v) for p,v in records]
            if lane==2:lines.insert(1,'A second check was requested at 12:15.')
            values=[v for p,v in records if p==person]
            target=f'{person} recorded {values[0]}.' if len(set(values))==1 else 'Unknown.'
            rows.append(dict(evidence=lines,question=ask.format(person),target=target,pair=i,skill=skill))
    return rows

def transfer_set(n=100):
    """Frozen external wording probe, distinct names, units, magnitudes and record layouts."""
    rnd=random.Random(194176)
    cases=[]
    frames=['For {p}, the gauge indicated {v}.','{v} / technician {p}.','Report signed by {p} gave {v}.','{p} submitted {v} at noon.']
    inquiries=['Pull the instrument result under {}.',"Could I get the reading on {}'s sheet?",'What figure is listed next to {} in this register?']
    for i in range(n):
        a,b,g,d=rnd.sample(['Brett','Asma','Idris','Lydia','Jagdeep','Cyrus','Helena','Fenn'],4)
        def value():
            return rnd.choice(['+','-',''])+str(rnd.randrange(10000,99999))+'.'+str(rnd.randrange(100,1000))+' '+rnd.choice(['MPa','nF','yd','mg'])
        x,y,z,w=value(),value(),value(),value()
        records=[(a,x),(b,y),(g,z)]
        rnd.shuffle(records)
        forms=rnd.sample(frames,len(records))
        q=rnd.choice(inquiries)
        skill=['person','value','order','missing','conflict'][i%5]
        for side in (0,1):
            ask=a;data=list(records)
            if side:
                if skill=='person':ask=b
                if skill=='missing':ask=d
                if skill=='conflict':data=[(a if p==b else p,v) for p,v in data]
                if skill=='value':data=[(p,w if p==a else v) for p,v in data]
            lines=[f.format(p=p,v=v) for f,(p,v) in zip(forms,data)]
            if side and skill=='order':lines.reverse()
            found={v for p,v in data if p==ask}
            target=f'{ask} recorded {next(iter(found))}.' if len(found)==1 else 'Unknown.'
            cases.append(dict(evidence=lines,question=q.format(ask),target=target,pair=i,skill=skill))
    return cases
def final_set():
    """100 new bundles for the final comparison. Freeze before running both arms."""
    rng=random.Random(77101)
    out=[]
    roster=['Louise','Osman','Alba','Sujit','Bianca','Marwan','Farah','Omar','Rachel','Vu']
    for i in range(100):
        a,b,c_,d=rng.sample(roster,4)
        def val():
            return rng.choice(['-','+',''])+str(rng.randint(1,990))+'.'+str(rng.randint(100000,999999))+' '+rng.choice(['km','W','Pa','g','L','psi'])
        x,y,z,w=[val() for _ in range(4)]
        columns=[(a,x),(b,y),(c_,z)];rng.shuffle(columns)
        task=['person','value','order','missing','conflict'][i%5]
        frames=rng.sample(['{v} according to {p}.','A memo from {p} reports {v}.','{p} sent in {v} after lunch.','In the logbook, {p} entered {v}.','Result ({p}) = {v}.'],3)
        q=rng.choice(['Find the entry that {} sent in.','Whose entry? I meant {}. What did it say?', 'Tell me how much {} measured.', 'Look up {} for me, including the units.'])
        for side in (False,True):
            rows=list(columns)
            ask=b if side and task=='person' else d if side and task=='missing' else a
            if side and task=='conflict':rows=[(a if p==c_ else p,v) for p,v in rows]
            if side and task=='value':rows=[(p,w if p==a else v) for p,v in rows]
            facts=[f.format(p=p,v=v) for f,(p,v) in zip(frames,rows)]
            if i%2:facts.append('The last instrument check was at 5 pm.')
            if side and task=='order':facts.reverse()
            hits=[v for p,v in rows if p==ask]
            target=f'{ask} recorded {hits[0]}.' if len(hits)==1 else 'Unknown.'
            out.append(dict(evidence=facts,question=q.format(ask),target=target,skill=task,pair=i))
    return out
def encode(r,compound=False,revised=False,phrases=False):
    lines=r['evidence'];q=r['question']
    c.check(isinstance(lines,list) and 1<=len(lines)<=8 and all(isinstance(x,str) and x.strip() for x in lines),'Enter one to eight evidence lines')
    c.check(isinstance(q,str) and q.strip() and sum(map(len,lines))+len(q)<=2048,'Enter a short question')
    def split(s):return pieces(s,compound,phrases)
    source=[t for line in lines for t in ['<line>',*split(line)]]
    qs=split(q);text=source+['<ask>']+qs
    c.check(len(text)<=160,'At most 160 input tokens')
    def alpha(t):return t.replace(' ','').isalpha()
    qset={t.casefold() for t in qs if alpha(t)}
    # Input features only. No labels, support indices, target text or generated metadata.
    groups=[['<line>',*split(s)] for s in lines]
    groups.append(['<ask>',*qs])
    shared=[set(t.casefold() for t in row if alpha(t) and t[0].isupper() and t.casefold() in qset) for row in groups[:-1]]
    # Ignore incidental initial capitals on common words.
    shared=[s-{'the','in','what','for','entry','a','from','by','which','reading','at','give','is'} for s in shared]
    common=sum(bool(s) for s in shared)
    match=[]
    for k,row in enumerate(groups):
        evidence=k<len(lines)
        for j,t in enumerate(row):
            local=bool(evidence and t.casefold() in shared[k])
            match.append([float(evidence),float(t[0].isupper()),float(bool(NUM.match(t))),
                          float(j>0 and bool(NUM.match(row[j-1]))),float(local),
                          float(evidence and bool(shared[k])),float(common==0),float(common==1),float(common>1)])
    options=WORDS+text
    target=split(r.get('target',''))+['<end>']
    indices=[index(t,revised) for t in text]
    truth=[[j for j,name in enumerate(options) if name==t] for t in target]
    c.check(all(truth),'Target outside source vocabulary')
    prev=[1]+[index(t,revised) for t in target[:-1]]
    return indices,match,options,prev,truth
def batch(rows,device):
    n=len(rows);t=max(len(r[0]) for r in rows);u=max(len(r[3]) for r in rows)
    def pad(j,w):return torch.tensor([r[j]+[0]*(w-len(r[j])) for r in rows],device=device)
    x=pad(0,t);feat=torch.tensor([r[1]+[[0.]*9]*(t-len(r[1])) for r in rows],device=device);prev=pad(3,u)
    dest=torch.zeros(n,u,t+len(WORDS),dtype=torch.bool)
    for i,r in enumerate(rows):
        for j,ids in enumerate(r[4]):dest[i,j,ids]=True
    return x,feat,prev,dest.to(device)
class Writer(nn.Module):
    def __init__(self,matched,source_only=True,revised=False):
        super().__init__();self.matched=matched;self.source_only=source_only
        self.revised=revised;self.phrases=False;self.original=None;self.broadcast=False
        self.emb=nn.Embedding(len(TIME['lex'] if revised==5 else REVISED['lex'] if revised else LEX),32,padding_idx=0)
        self.enc=nn.GRU(41,48,bidirectional=True,batch_first=True)
        self.dec=nn.GRU(32,96,batch_first=True)
        self.q=nn.Linear(96,96)
        self.k=nn.Linear(96,96)
        self.out=nn.Linear(192,len(WORDS))
        self.gate=nn.Linear(192,1)
    def forward(self,x,match,prev):
        mask=x.ne(0)
        if not self.matched:match=torch.cat([match[:,:,:5],torch.zeros_like(match[:,:,5:])],-1)
        # Exclude right-padding in both encoder directions.
        z=self.emb(x)
        if self.broadcast:
            # Spread learned verb embeddings only within an evidence line.
            # There is no feature saying which verbs authorize an update.
            ids=(x.eq(5)|x.eq(6)).long().cumsum(1)
            markers=x.ge(len(LEX)) & match[:,:,0].bool()
            buckets=torch.zeros_like(z)
            loc=ids.unsqueeze(-1).expand_as(z)
            buckets.scatter_add_(1,loc,z*markers.unsqueeze(-1))
            z=z+buckets.gather(1,loc)
            if self.revised==5:
                # Lexical context of the query is shared with each line, without polarity labels.
                question=(x.ge(len(REVISED['lex']))|x.eq(LEX.index('current'))) & ~match[:,:,0].bool()
                z=z+(self.emb(x)*question.unsqueeze(-1)).sum(1,keepdim=True)
        zs=nn.utils.rnn.pack_padded_sequence(torch.cat([z,match],-1),mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        seq,_=self.enc(zs)
        h,_=nn.utils.rnn.pad_packed_sequence(seq,batch_first=True,total_length=x.shape[1])
        seed=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        y,_=self.dec(self.emb(prev),seed.unsqueeze(0).contiguous())
        score=self.q(y)@self.k(h).transpose(-1,-2)/math.sqrt(h.shape[-1])
        score=score.masked_fill(~mask.unsqueeze(1),-1e6)
        # Keep the question visible to the encoder, but never copy question words.
        if self.source_only:
            copyable=mask & match[:,:,0].bool() & x.ne(5)
            score=score.masked_fill(~copyable.unsqueeze(1),-1e6)
        attention=F.softmax(score,-1)
        both=torch.cat([y,attention@h],-1)
        gate=self.gate(both).sigmoid()
        vocab=self.out(both)
        vocab[:,:,:7]=vocab[:,:,:7].masked_fill(torch.tensor([1,1,0,1,1,1,1],device=x.device,dtype=torch.bool),-1e6)
        return torch.cat([gate*F.softmax(vocab,-1),(1-gate)*attention],-1)
@torch.inference_mode()
def generate(m,rows,compound=False):
    if m.revised in (6,7):
        import reader
        return reader.generate(m,rows)
    if m.original is not None:
        # A lexical switch preserves the original writer on ordinary inputs.
        # The adapted network alone decides how each revision affects an answer.
        route=[any(t.lower() in VERBS for line in r['evidence'] for t in tokens(line,compound)) for r in rows]
        out=[None]*len(rows)
        for use,new in ((False,m.original),(True,m)):
            indices=[i for i,v in enumerate(route) if v==use]
            answers=_generate(new,[rows[i] for i in indices],compound)
            for i,raw in zip(indices,answers):out[i]=dict(raw,route='revision' if use else 'original')
        return out
    return _generate(m,rows,compound)
def _generate(m,rows,compound):
    out=[];dev=next(m.parameters()).device
    m.eval()
    for start in range(0,len(rows),48):
        chunk=rows[start:start+48];inp=[encode(dict(evidence=r['evidence'],question=r['question']),compound,m.revised,m.phrases) for r in chunk]
        x,feat,prev,_=batch(inp,dev);words=[[] for _ in inp];ended=[False]*len(inp)
        for _ in range(12):
            nxt=m(x,feat,prev)[:,-1].argmax(-1).tolist()
            step=[]
            for i,j in enumerate(nxt):
                token=inp[i][2][j]
                if token=='<end>':ended[i]=True
                if not ended[i]:words[i].append(token)
                step.append(2 if ended[i] else index(token,m.revised))
            if all(ended):break
            prev=torch.cat([prev,torch.tensor(step,device=dev).unsqueeze(1)],1)
        for r,w,eos in zip(chunk,words,ended):
            out.append(dict(reply=unpack(w),stop='eos' if eos else 'limit',tokens=w))
    return out
def score(rows,out):
    c.check(len(rows)==len(out),'Missing output')
    correct=[s['reply']==r['target'] and s['stop']=='eos' for r,s in zip(rows,out)]
    pairs=[correct[j] and correct[j+1] for j in range(0,len(rows),2)]
    holds=[ok for ok,row in zip(correct,rows) if row['target']=='Unknown.']
    return dict(exact=sum(correct),all=len(rows),pairs=sum(pairs),total=len(pairs),withheld=sum(holds),holds=len(holds),
                by_skill={k:sum(ok for ok,r in zip(pairs,rows[::2]) if r['skill']==k) for k in sorted({r['skill'] for r in rows})})
def load_model(file,device='cpu'):
    reader=reggie.Reader(file);reader.verify()
    if reader.metadata.get("model") in ("FoundryWriter6","FoundryWriter7"):
        from reader import load
        return load(reader,device)
    revised=5 if reader.metadata.get('model')=='FoundryWriter5' else reader.metadata.get('model')=='FoundryWriter4'
    c.check(reader.metadata.get('model') in ('FoundryWriter3','FoundryWriter4','FoundryWriter5') and reader.tokenizer==(TIME if revised==5 else REVISED if revised else SPEC),'Wrong writer format')
    m=Writer(reader.metadata['match'],reader.metadata.get('source_only',True),revised)
    m.broadcast=bool(reader.metadata.get('broadcast',False))
    m.phrases=bool(reader.metadata.get('phrases',False))
    if reader.metadata.get('protect',False):
        m.original=Writer(reader.metadata['match'],True)
        m.original.phrases=m.phrases
    m.load_state_dict({k:torch.from_numpy(reader[k].copy()) for k in reader.index},strict=True)
    return m.to(device).eval()
def fit(seed,match,steps,train,tests,device,folder,source_only=True):
    rng=random.Random(seed);torch.manual_seed(seed);m=Writer(match,source_only).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    t0=time.monotonic();tag=('context' if match else 'token')+'-'+str(seed)
    trace=[]
    for i in range(steps):
        x,f,p,y=batch(rng.sample(train,32),device)
        probs=m(x,f,p)
        loss=-(probs*y).sum(-1)[p.ne(0)].clamp_min(1e-12).log().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i in (0,steps-1) or (i+1)%100==0:trace.append([i+1,loss.item()])
        if (i+1)%100==0:print(tag,i+1,trace[-1][1],flush=True)
    filename=folder/(tag+'.reggie')
    reggie.save(filename,{k:t.detach().cpu().numpy() for k,t in m.state_dict().items()},
                dict(model='FoundryWriter3',match=match,step=steps,seed=seed,source_only=source_only),SPEC)
    loaded=load_model(filename,device)
    receipt=dict(parameters=sum(p.numel() for p in m.parameters()),seconds=time.monotonic()-t0,loss=trace,sha256=c.digest(filename),scores={})
    for name,rows in tests.items():
        out=generate(m,rows)
        c.check(out==generate(loaded,rows),'Reload mismatch')
        receipt['scores'][name]=score(rows,out)
        c.atomic(folder/(tag+'-'+name+'.json'),out)
    print(tag,receipt['scores'],flush=True)
    return receipt
def experiment(folder,device,seeds,steps,source_only=True):
    folder.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    train=build_examples('train',1200)
    sets={s:build_examples(s,100) for s in ('dev','challenge')};sets['transfer']=transfer_set();sets['final']=final_set()
    def prompts(rows):return {(tuple(r['evidence']),r['question']) for r in rows}
    c.check(not prompts(train)&(prompts(sets['dev'])|prompts(sets['challenge'])|prompts(sets['transfer'])|prompts(sets['final'])),'Overlap')
    report=dict(source_only=source_only,device=device,seed_list=seeds,steps=steps,batch=32,training_rows=len(train),training_sha=hashlib.sha256(json.dumps(train).encode()).hexdigest(),results={})
    c.atomic(folder/'cases.json',sets)
    data=[encode(row) for row in train]
    for seed in seeds:
        for match in (False,True):
            tag=('context' if match else 'token')+'-'+str(seed)
            report['results'][tag]=fit(seed,match,steps,data,sets,device,folder,source_only)
            c.atomic(folder/'results.json',report)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path);parser.add_argument('--steps',type=int,default=450)
    parser.add_argument('--seeds',type=int,nargs='+',default=[631,632,633]);parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--predict',type=Path)
    parser.add_argument('--unrestricted',action='store_true',help='Ablation allowing the decoder to copy question words')
    args=parser.parse_args()
    if args.predict:
        torch.set_num_threads(2)
        compound=bool(reggie.Reader(args.predict).metadata.get('compound'))
        print(json.dumps(generate(load_model(args.predict),json.load(sys.stdin),compound)));return
    c.check(1<=args.steps<=5000 and 1<=len(args.seeds)<=5,'Choose a bounded run')
    with jobs.global_lock(1):
        if args.device=='cuda':
            from train2 import validate_free
            validate_free()
        experiment(args.output or c.DATA/'writers'/('run-'+c.uuid.uuid4().hex[:10]),args.device,args.seeds,args.steps,not args.unrestricted)
if __name__=='__main__':main()
