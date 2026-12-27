"""Single-request CPU inference for ReggieTensor Readers 6 and 7. No training runtime."""
import math
import numpy as np
from core import check
import reader_text as rt
import writer_text as wt

ARCH=('FoundryWriter6','FoundryWriter7')
def shapes(h):
    mid=h+h//3
    sizes={'emb.weight':(len(rt.VOCAB),48),'dec.weight_ih_l0':(3*h,48),'dec.weight_hh_l0':(3*h,h),
           'dec.bias_ih_l0':(3*h,),'dec.bias_hh_l0':(3*h,)}
    def linear(k,i,o):
        sizes[k+'.weight']=(o,i);sizes[k+'.bias']=(o,)
    for block,i,j in (('local',186,h),('fuse',4*h,mid),('lines',3*h,mid)):
        linear(block+'.0',i,j);linear(block+'.2',j,h)
        sizes[block+'.3.weight']=sizes[block+'.3.bias']=(h,)
    for k,i,o in [('question',h,h),('query',h,h),('seed',2*h,h),('key',2*h,h),('vocab',2*h,rt.G)]:linear(k,i,o)
    return sizes
def gelu(x):
    # Approximate erf(x/sqrt(2)), maximum absolute error of the erf polynomial under 2e-7.
    z=np.abs(x)*.7071067811865476
    t=1/(1+.3275911*z)
    p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t
    return .5*x*(1+np.copysign(1-p*np.exp(-z*z),x))
def sigmoid(x):
    return .5*(np.tanh(x*.5)+1)
class Engine:
    def __init__(self,file):
        meta=file.metadata
        modern=meta.get('model')=='FoundryWriter7'
        self.compact=meta.get('compact',False)
        self.linked=meta.get('linked')
        self.revised=7 if modern else 6
        h=meta.get('width',96)
        check(meta.get('model') in ARCH and file.tokenizer==(rt.V7 if modern else rt.SPEC),'Reader vocabulary mismatch')
        check(type(self.linked)==bool and type(h)==int,'Invalid reader metadata')
        check((modern and self.compact in ('clauses','subject') and h in (48,64,96)) or
              (not modern and h==96 and self.compact in (False,True,'focus')),'Unexpected reader settings')
        expected=shapes(h)
        check(set(file.index)==set(expected),'Reader parameters mismatch')
        for name,size in expected.items():
            entry=file.index[name]
            check(entry['shape']==list(size) and entry['codec'] in (('f16','f32') if modern else ('f32',)),'Invalid reader tensor '+name)
        self.h=h
        # Tensor access verifies every checksum before the model is made available.
        self.w=w={k:np.array(file[k],dtype='f4',copy=True,order='C') for k in expected}
        from reader_kernel import bind
        self.kernel=bind(w,h)
        self.input_gate=w['emb.weight']@w['dec.weight_ih_l0'].T+w['dec.bias_ih_l0']
        self.scale=np.float32(h**-.5)
        self.eye=np.eye(rt.SIZE,dtype=np.float32)
    def linear(self,x,key):
        w=self.w[key+'.weight']
        # Avoid multi-threaded BLAS dispatch for single-vector projections.
        return (np.einsum('ij,j->i',w,x) if x.ndim==1 else x@w.T)+self.w[key+'.bias']
    def block(self,x,key):
        a=self.linear(gelu(self.linear(x,key+'.0')),key+'.2')
        centered=a-a.mean(axis=1,keepdims=True)
        inv=1/np.sqrt((centered*centered).mean(axis=1,keepdims=True)+1.e-5)
        return centered*inv*self.w[key+'.3.weight']+self.w[key+'.3.bias']
    def context(self,r):
        ids=np.asarray(r['ids']);loc=np.asarray(r['lines']);rows=int(loc.max()+1)
        own=self.eye[loc,:rows]
        pool=own.T/np.sqrt(np.maximum(1,own.sum(axis=0)))[:,None]
        z=np.column_stack((self.w['emb.weight'][ids],np.asarray(r['features'],dtype='f4')))
        neighbors=np.zeros((len(ids),186),'f4')
        neighbors[:,62:124]=z
        same=(loc[1:]==loc[:-1])[:,None]
        neighbors[1:,:62]=z[:-1]*same;neighbors[:-1,124:]=z[1:]*same
        h=self.block(neighbors,'local')
        line=pool@h
        linked=np.asarray(r['links'],dtype='f4')[:,:rows]@line if self.linked else np.zeros_like(h)
        q=self.linear(line[0],'question')
        h=self.block(np.column_stack((h,line[loc],np.broadcast_to(q,h.shape),linked)),'fuse')
        summary=pool@h
        qa=summary[0]
        total=summary[1:].sum(axis=0)
        lines=self.block(np.column_stack((summary,np.broadcast_to(qa,summary.shape),np.broadcast_to(total,summary.shape))),'lines')
        state=np.tanh(self.linear(np.concatenate((lines[1:].sum(axis=0),qa)),'seed'))
        keys=self.linear(np.column_stack((h,lines[loc])),'key')
        return state,keys,(loc==0)|(ids==5)
    def decode(self,ctx,token):
        prev,key,invalid=ctx
        u=self.input_gate[token]
        v=np.einsum('ij,j->i',self.w['dec.weight_hh_l0'],prev)+self.w['dec.bias_hh_l0']
        h=self.h
        gates=sigmoid(u[:2*h]+v[:2*h])
        n=np.tanh(u[2*h:]+gates[:h]*v[2*h:])
        y=n+gates[h:]*(prev-n)
        score=np.einsum('ij,j->i',key,self.linear(y,'query'))*self.scale
        score[invalid]=-1e5
        prob=np.exp(score-score.max())
        vec=(prob/prob.sum())@key
        logits=self.linear(np.concatenate((y,vec)),'vocab')
        logits[:2]=-1e5;logits[3:7]=-1e5
        return np.concatenate((logits,score)),(y,key,invalid)
    def stream(self,lines,q,limit,meta,stop):
        r=rt.encode(dict(evidence=lines,question=q),compact=self.compact)
        meta.update(prompt_tokens=len(r['ids']),network='reader',evidence_lines=len(lines),copied_lines=[],linked=self.linked,
                    engine='numpy',revision=self.revised)
        words=[];last='';token=1;copied=set()
        if self.kernel:
            import native_cpu
            meta['engine']=native_cpu.kind()
            indices=self.kernel(r,limit,self.linked)
        else:
            ctx=self.context(r)
            indices=[None]*min(12,limit)
        for k in indices:
            if stop.is_set():meta['stop']='cancelled';break
            if k is None:
                logits,ctx=self.decode(ctx,token)
                check(np.isfinite(logits).all(),'Reader produced a nonfinite score')
                k=int(logits.argmax())
            t=wt.WORDS[k] if k<rt.G else r['words'][k-rt.G]
            meta['completion_tokens']+=1
            if t=='<end>':meta['stop']='eos';break
            if k>=rt.G:copied.add(r['origin'][r['lines'][k-rt.G]])
            words.append(t);now=wt.unpack(words);token=rt.token_id(t)
            yield now[len(last):];last=now
        meta['copied_lines']=sorted(copied)
        if not words or words[0]=='Unknown':meta['warning']='No single answer selected. Check missing information, conflicting records or undefined terms.'
