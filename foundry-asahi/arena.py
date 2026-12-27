"""Identical prompts and decode budgets for any two local FG3 checkpoints."""
from collections import Counter,defaultdict
import json,time,sys
import core as c, jobs, intake

SAMPLE=[
    dict(prompt='Mira brewed Cedar at 92 C. She corrected it to 94 C. What temperature applies? Reply with the temperature only.',expected='94 C',pair='change'),
    dict(prompt='Mira brewed Cedar at 92 C. She corrected it to 87 C. What temperature applies? Reply with the temperature only.',expected='87 C',pair='change'),
    dict(prompt='Nora counted 37 cups. Sam counted 26 cups. How many cups did Nora count? Give the number only.',expected='37',pair='question'),
    dict(prompt='Nora counted 37 cups. Sam counted 26 cups. How many cups did Sam count? Give the number only.',expected='26',pair='question'),
    dict(prompt='Dev has a red bag. Oli has a blue bag. Whose bag is blue? Reply with a name.',expected='Oli',pair='order'),
    dict(prompt='Oli has a blue bag. Dev has a red bag. Whose bag is blue? Reply with a name.',expected='Oli',pair='order'),
    dict(prompt='The club meets on Thursday. On which day does it meet? If absent say Unknown. One word.',expected='Thursday',pair='missing'),
    dict(prompt='The club meets in a library. On which day does it meet? If absent say Unknown. One word.',expected='Unknown',pair='missing')]
def prepare(data):
    rows=data if isinstance(data,list) else [json.loads(s) for s in data.splitlines() if s.strip()]
    c.check(1<=len(rows)<=32,'Enter 1 to 32 JSONL cases')
    seen=set();pairs=Counter();out=[]
    for i,r in enumerate(rows):
        c.check(isinstance(r,dict),'Each case must be an object')
        prompt=r.get('prompt');answer=r.get('expected',r.get('answer'));pair=r.get('pair')
        c.check(isinstance(prompt,str) and 0<len(prompt.strip())<=4000,'Missing or oversized prompt')
        c.check(answer is None or isinstance(answer,str) and 0<len(answer.strip())<=400,'Expected answers must be short text')
        c.check(prompt not in seen,'Duplicate prompt in batch');seen.add(prompt)
        if pair is not None:
            c.check(isinstance(pair,str) and 0<len(pair)<=80 and answer is not None,'Pairs need short IDs and expected answers')
            pairs[pair]+=1
        out.append(dict(prompt=prompt,expected=answer,pair=pair))
    c.check(all(n==2 for n in pairs.values()),'Each pair needs exactly two rows')
    return out

def grade(cases,raw):
    c.check(len(cases)==len(raw),'Incomplete reply batch')
    replies=[];correct=[];pairs=defaultdict(list);outputs=Counter()
    for case,r in zip(cases,raw):
        text=r['raw'];expected=case['expected'];answer=text[1:] if text.startswith(' ') else text
        ok=None if expected is None else (answer==expected and r['stop']=='eos')
        if ok is not None:correct.append(ok)
        if case['pair']:pairs[case['pair']].append(ok)
        words=text.split();counts=Counter(zip(words,words[1:],words[2:],words[3:]))
        outputs[text]+=1
        replies.append(dict(raw=text,stop=r['stop'],correct=ok,repeat=sum(n-1 for n in counts.values())))
    return dict(replies=replies,correct=sum(correct),total=len(correct),both=sum(all(g) for g in pairs.values()),pairs=len(pairs),
                distinct=len(outputs),caps=sum(r['stop']!='eos' for r in raw),repeated=sum(v['repeat']>0 for v in replies),
                constant=len(outputs)==1 and len(cases)>1)
def run(a):
    import worker as w,measure,torch
    from train2 import validate_free
    cases=prepare(a.get('cases',SAMPLE))
    keys=[a.get('left','parent'),a['right']];limit=int(a.get('limit',32))
    c.check(1<=limit<=64,'Choose 1 to 64 tokens')
    if a.get('save'):c.check(not intake.secret.search(json.dumps(cases)),'Remove possible private information before saving')
    rows=[]
    for i,case in enumerate(cases):
        ids=c.TOK.encode('User: '+case['prompt']+'\nReggie:',True,False)
        rows.append(dict(prompt=case['prompt'],id=str(i),ids=ids,start=len(ids)))
    with jobs.global_lock(1):
        paths=[jobs.resolve_model(key) for key in keys]
        hashes=[c.digest(p) for p in paths]
        c.check(hashes[0]!=hashes[1],'Select two different checkpoints')
        validate_free();env=w.boot()
        arms=[]
        for key,p,h in zip(keys,paths,hashes):
            model,reader=w.load(p)
            c.check(max(r['start'] for r in rows)+limit-1<=model.wpe.num_embeddings,'Reduce the prompt length or token budget')
            answers=measure.reply(model,rows,limit)
            arms.append(dict(id=key,sha256=h,**grade(cases,answers)))
            del model,reader
        outcomes=[]
        for ra,rb in zip(*[b['replies'] for b in arms]):
            state='unscored' if ra['correct'] is None else ('both' if rb['correct'] else 'lost') if ra['correct'] else ('gained' if rb['correct'] else 'neither')
            outcomes.append(state)
        result=dict(cases=cases,arms=arms,limit=limit,prompt_hash=intake.stable([x['prompt'] for x in cases]),
           outcomes=outcomes,device=env['gpu'],decoding='greedy',created=time.time())
        if a.get('save'):
            folder=c.DATA/'comparisons';folder.mkdir(exist_ok=True);key=time.strftime('%Y%m%d-%H%M%S-')+c.uuid.uuid4().hex[:6]
            result['saved']=key
            c.atomic(folder/(key+'.json'),result)
        return result
def archive(key=None):
    folder=c.DATA/'comparisons'
    if key is not None:
        c.check(c.re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{6}',key),'Invalid comparison')
        return c.read(folder/(key+'.json'))
    return [p.stem for p in sorted(folder.glob('*.json'),reverse=True)][:100]
if __name__=='__main__':
    try:print(json.dumps(run(json.load(sys.stdin))))
    except Exception as e:print(json.dumps(dict(error=str(e) or type(e).__name__)));sys.exit(1)

