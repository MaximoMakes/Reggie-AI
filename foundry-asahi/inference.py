"""Bounded local comparison with identical evidence and no answer injection."""
import sys
import core as c, jobs
def predict(parent,other,prompt,limit=48):
    import worker as w,measure,torch
    from train2 import validate_free
    with jobs.global_lock(1):
        validate_free()
        env=w.boot()
        prefix='User: '+prompt+'\nReggie:'
        tokens=c.TOK.encode(prefix,True,False)
        c.check(len(tokens)<=960 and 1<=limit<=64,'Prompt or limit exceeds capacity')
        out=[]
        for key in (parent,other):
            src=jobs.resolve_model(key)
            m,r=w.load(src)
            rec=dict(prompt=prompt,id='live',ids=tokens,start=len(tokens))
            answer=measure.reply(m,[rec],limit)[0]
            out.append(dict(model=key,sha256=c.digest(src),reply=answer['raw'],stop=answer['stop']))
            del m,r
        return out
if __name__=='__main__':
    import json
    print(json.dumps(predict(**json.load(sys.stdin))))

