"""Compare logits on shared prompt positions and free-running greedy replies."""
import sys,json,collections,gc
from pathlib import Path
import numpy as np
from tokenizer import ByteBPETokenizer
from fg3_numpy import continuation
import reggie as rt

PROMPTS=['User: Hello!\nReggie:', 'Notes: Mia has 37 skis.\nHow many?', 'Water freezes at', 'User: 8 + 5?\nReggie:', 'Once upon a time', 'User: What changed?\nReggie:']
def run(path,prompts= PROMPTS,limit=12):
    r=rt.open_model(path)
    cfg=rt.contract(r.metadata)
    rt.require(cfg['architecture']=='FG3','FG3 required')
    rt.check_fg3(cfg,r.index)
    t=r.tokenizer
    tok=ByteBPETokenizer(merges=[tuple(m) for m in t['merges']],isolate_digits=t['isolate_digits'],target_vocab_size=t['target_vocab_size'])
    rt.require(t['type']=='byte_bpe' and tok.vocab_size==t['vocab_size']==2048,'tokenizer')
    p={k:r[k].astype(np.float32,copy=True) for k in r.index}
    trace=[]
    results=list(continuation(p,tok,prompts,limit,trace))
    return np.concatenate(trace),results
def report(paths):
    baseline=rt.open_model(paths[0])
    ref,replies=run(paths[0])
    assert np.isfinite(ref).all()
    info=dict(source=Path(paths[0]).name,sha256=rt.sha(baseline._map),bytes=len(baseline._map),
              params=sum(rt.math.prod(r['shape']) for r in baseline.index.values()),
              prompts=PROMPTS,positions=len(ref),logits=ref.size,replies=replies,models=[])
    for path in paths[1:]:
        r=rt.Reader(path)
        assert r.tokenizer==baseline.tokenizer and r.metadata==baseline.metadata and r.index.keys()==baseline.index.keys()
        unchanged=sum(r.index[k]['sha256']==baseline.index[k]['sha256'] for k in r.index)
        z,out=run(path)
        assert np.isfinite(z).all()
        diff=np.abs(z-ref)
        if r.origin['mode']=='native':assert unchanged==len(r.index) and np.array_equal(z,ref) and replies==out
        info['models'].append(dict(name=Path(path).name,sha256=rt.sha(r._map),root=r.root,bytes=len(r._map),
            codecs=dict(collections.Counter(e['codec'] for e in r.index.values())),identical_tensors=unchanged,
            max_logit_error=float(diff.max()),mean_logit_error=float(diff.mean()),
            same_top1=int((ref.argmax(-1)==z.argmax(-1)).sum()),matching_generations=sum(a==b for a,b in zip(replies,out)),replies=out))
    print(json.dumps(info,indent=2))
if __name__=='__main__':report(sys.argv[1:])

