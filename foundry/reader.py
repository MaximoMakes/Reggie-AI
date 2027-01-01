"""Reggie Writer 6. A neural pointer generator with independent evidence lines and optional lexical links."""
import re,math,collections
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import core as c, writer as w, reggie
from reader_text import VOCAB,IDS,SPEC,V7,SIZE,G,split,token_id,encode

def pack(rows,device):
    b=len(rows);n=max(len(r['ids']) for r in rows);s=max(len(r['prev']) for r in rows)
    ids=np.zeros((b,n),np.int64);loc=np.zeros_like(ids)
    f=np.zeros((b,n,14),np.float32);links=np.zeros((b,n,SIZE),np.float32)
    p=np.zeros((b,s),np.int64);y=np.zeros((b,s,n+G),bool)
    for i,r in enumerate(rows):
        t=len(r['ids'])
        ids[i,:t]=r['ids'];loc[i,:t]=r['lines'];f[i,:t]=r['features'];links[i,:t]=r['links']
        p[i,:len(r['prev'])]=r['prev']
        for j,choices in enumerate(r['labels']):y[i,j,choices]=True
    return tuple(torch.from_numpy(a).to(device) for a in (ids,loc,f,links,p,y))

class Reader(nn.Module):
    revised=6
    original=None
    phrases=True
    def __init__(self,linked=True,compact=False,width=96):
        super().__init__()
        self.linked=linked;self.compact=compact
        self.width=width;self.revised=7 if compact in ('clauses','subject') else 6
        h=width;inner=h+h//3
        self.emb=nn.Embedding(len(VOCAB),48,padding_idx=0)
        self.local=nn.Sequential(nn.Linear(62*3,h),nn.GELU(),nn.Linear(h,h),nn.LayerNorm(h))
        self.fuse=nn.Sequential(nn.Linear(h*4,inner),nn.GELU(),nn.Linear(inner,h),nn.LayerNorm(h))
        self.question=nn.Linear(h,h)
        self.lines=nn.Sequential(nn.Linear(h*3,inner),nn.GELU(),nn.Linear(inner,h),nn.LayerNorm(h))
        self.seed=nn.Linear(h*2,h)
        self.query=nn.Linear(h,h)
        self.key=nn.Linear(h*2,h)
        self.dec=nn.GRU(48,h,batch_first=True)
        self.vocab=nn.Linear(h*2,G)
    def context(self,ids,loc,feat,links):
        mask=ids.ne(0)
        bucket=torch.arange(SIZE,device=ids.device)
        ownership=(loc.unsqueeze(-1)==bucket)&mask.unsqueeze(-1)
        own=ownership.float()
        def pool(x):
            # No row order, no access to labels. Each source token belongs to one row.
            return own.transpose(1,2)@x/(own.sum(1).unsqueeze(-1).clamp_min(1).sqrt())
        z=torch.cat((self.emb(ids),feat),-1)
        prev=F.pad(z[:,:-1],(0,0,1,0))*(loc==F.pad(loc[:,:-1],(1,0),value=-1)).unsqueeze(-1)
        nxt=F.pad(z[:,1:],(0,0,0,1))*(loc==F.pad(loc[:,1:],(0,1),value=-1)).unsqueeze(-1)
        h=self.local(torch.cat((prev,z,nxt),-1))
        line=pool(h)
        # Exact word links carry learned context across evidence lines, including user definitions.
        linked=links@line if self.linked else torch.zeros_like(h)
        q=self.question(line[:,:1])
        h=self.fuse(torch.cat((h,own@line,q.expand_as(h),linked),-1))
        summary=pool(h)
        qa=summary[:,:1]
        total=summary[:,1:].sum(1,keepdim=True)
        lines=self.lines(torch.cat((summary,qa.expand_as(summary),total.expand_as(summary)),-1))
        keep=ownership.any(1).unsqueeze(-1)
        global_state=(lines[:,1:]*keep[:,1:]).sum(1)
        hidden=self.seed(torch.cat((global_state,qa[:,0]),-1)).tanh()[None].contiguous()
        key=self.key(torch.cat((h,own@lines),-1))
        return key,hidden,loc.ne(0)&ids.ne(5)
    def decode(self,context,p):
        key,hidden,mask=context
        y,h=self.dec(self.emb(p),hidden)
        score=(self.query(y)@key.transpose(1,2))/math.sqrt(key.shape[2])
        score=score.masked_fill(~mask[:,None],-1e5)
        attn=F.softmax(score,dim=-1)@key
        v=self.vocab(torch.cat((y,attn),-1))
        allowed=torch.arange(G,device=y.device)
        v=v.masked_fill((allowed<7)&(allowed!=2),-1e5)
        return torch.cat((v,score),-1), (key,h,mask)
    def forward(self,ids,loc,feat,links,p):return self.decode(self.context(ids,loc,feat,links),p)[0]

def generate(m,rows,limit=12):
    with torch.inference_mode():
        out=[]
        for start in range(0,len(rows),64):
            batch=[encode(r,compact=m.compact) for r in rows[start:start+64]]
            x,l,f,b,p,_=pack(batch,next(m.parameters()).device)
            context=m.context(x,l,f,b)
            words=[[] for _ in batch];stopped=[False]*len(batch);sources=[[] for _ in batch]
            for _ in range(min(limit,12)):
                logits,context=m.decode(context,p)
                ix=logits[:,0].argmax(-1).tolist();prev=[]
                for j,k in enumerate(ix):
                    t=w.WORDS[k] if k<G else batch[j]['words'][k-G]
                    if t=='<end>':stopped[j]=True
                    if not stopped[j]:
                        words[j].append(t)
                        if k>=G:sources[j].append(batch[j]['origin'][batch[j]['lines'][k-G]])
                    prev.append(2 if stopped[j] else token_id(t))
                if all(stopped):break
                p=torch.tensor(prev,device=x.device)[:,None]
            for r,t,e,s in zip(batch,words,stopped,sources):
                out.append(dict(reply=w.unpack(t),tokens=t,stop='eos' if e else 'limit',copied_lines=sorted(set(s)),prompt_tokens=len(r['ids'])))
        return out

def load(reader,device='cpu'):
    ver=reader.metadata.get('model')
    modern=ver=='FoundryWriter7'
    c.check((modern and reader.tokenizer==V7) or (ver=='FoundryWriter6' and reader.tokenizer==SPEC),'Unsupported reader vocabulary')
    c.check(type(reader.metadata.get('linked'))==bool,'Missing link setting')
    compact=reader.metadata.get('compact',False)
    width=reader.metadata.get('width',96)
    c.check(type(width)==int and ((modern and compact in ('clauses','subject') and width in (48,64,96)) or (not modern and compact in (False,True,'focus') and width==96)),'Unrecognized reader settings')
    m=Reader(reader.metadata['linked'],compact,width)
    tensors=m.state_dict()
    c.check(set(tensors)==set(reader.index),'Invalid parameter names')
    for name,t in tensors.items():
        row=reader.index[name]
        c.check(row['shape']==list(t.shape) and row['codec'] in (('f16','f32') if modern else ('f32',)),'Unsupported reader tensor')
    m.load_state_dict({k:torch.from_numpy(reader[k].copy()) for k in tensors})
    return m.to(device).eval()

