"""Public synthetic Sigma lessons and predeclared paired evaluation. No sealed inputs."""
from collections import Counter,defaultdict
import random,statistics,math,json
from core import check
from intake import pair_record

SKILLS=['copy','associate','revise','resolve','write','converse']
POLICY=dict(primary='unfamiliar complete pairs',delta_points=5,max_drop_points=3,max_bpb_increase=.05,seeds=3,minimum_families=30)
def lesson(skill,split,i):
    lane={'train':0,'feedback':1,'dev':2}[split]
    rng=random.Random(lane*1000000+SKILLS.index(skill)*10000+i)
    names=[['Una','Max','Rey','Sam','Lou','Yas','Kim','Ali'],['Xi','Liam','Maya','Jan'],['Nia','Tom','Zoe','Gus','Ravi','Aya']][lane]
    a,b=rng.sample(names,2)
    x,y=rng.sample(range(10+lane*30,40+lane*30),2)
    unit=['mm','kPa','mV'][lane]
    x,y=f'+{x}.{i%10}0 {unit}',f'-{y}.{i%10}0 {unit}'
    pair=f'{split}/{skill}/{i}'
    result=[]
    for side in (0,1):
        t=x if side==0 else y
        order=i%2
        facts=[f'{a}: {x}.',f'{b}: {y}.']
        prompts=[f'What did {a} record?',f'Give the reading beside {a}.',f'Whose reading? I only need the value attributed to {a}.']
        entity=a;target=t;kind='flip';missing=False;support=0
        if skill=='copy':
            facts=[[f'{a} recorded {t}.',f'{t} was reported by {a}.',f'The figure filed under {a} came to {t}.'][lane]]
        elif skill=='associate':
            if lane==2:facts=[f'{x} belongs to {a}.',f'{y} belongs to {b}.']
            entity=[a,b][side]
            support=side
            prompts=[f'What did {entity} record?',f'Give the reading for {entity}.',f'Which value belongs with {entity}?']
            kind='question'
        elif skill=='revise':
            reject=['was only proposed','was put on hold','never got the go-ahead'][lane]
            accept=['was approved','took effect','got the green light'][lane]
            facts=[f'{a} started at {x}.',f'The revision to {y} '+[reject,accept][side]+'.']
            prompts=['Which value is current?','Report the effective value.','What figure stands after the decision?']
            support=side
        elif skill=='resolve':
            if i%2:facts=[f'{a}: {x}.',f'{a}: {y}.' if side else f'{b}: {y}.']
            else:facts=[f'{a}: {x}.' if not side else f'{a} attended.',f'{b}: {y}.']
            if side:target='Unknown';missing=True
            prompts=[p+' If missing or disputed, answer Unknown.' for p in prompts]
            kind='hold'
        elif skill=='write':
            facts=[f'{a} logged {x}.',f'{b} logged {y}.']
            if lane==2:facts=[f'{a} put down {x}.',f'{b} put down {y}.']
            order=side
            target=f'{a} recorded {x}.'
            prompts=['Write the result for '+a+' as a sentence.','Tell me in one sentence what '+a+' recorded.',f'Put {a}’s measurement into a full sentence.']
            kind='order'
        else:
            facts=[f'{a}: {x}.',f'{b}: {y}.']
            order=0
            prompts=['Remember both values.', 'Keep these readings.', 'Hold those figures for my next question.']
            prompts=[p+f'\nReggie: OK.\nUser: '+[f'What about {name}?',f'Remind me of {name}.',f'How much for {name}, again?'][lane] for p,name in zip(prompts,[[a,b][side]]*3)]
            kind='followup';support=side
        if order:facts.reverse();support=len(facts)-1-support
        if not missing:
            expected=x if kind=='order' else t
            check(expected in facts[support] and expected in target,'invalid lesson')
        p='\n'.join(facts+[prompts[lane]])
        r=pair_record(pair+'/'+str(side),p,target,pair,split,skill,256,pair=pair,change=kind,
                      evidence=facts,support_lines=[] if missing else [support+1],answerable=not missing,review='generated-rule-v2')
        check(r is not None,'oversized Sigma lesson')
        result.append(r)
    check((result[0]['target']==result[1]['target'])==(kind=='order'),'broken counterfactual')
    return result

def bank(groups=48,dev=6):
    rows=[];seen={}
    for split,n in [('train',groups),('feedback',3),('dev',dev)]:
        for skill in SKILLS:
            for i in range(n):
                for r in lesson(skill,split,i):
                    check(r['prompt'] not in seen,'prompt duplicate')
                    seen[r['prompt']]=r['target']
                    rows.append(r)
    return dict(kind='sigma',rows=rows,dropped={},policy=POLICY,version=2)
def rate(items):
    return dict(pass_count=sum(bool(x) for x in items),total=len(items),rate=sum(bool(x) for x in items)/len(items) if items else None)
def metrics(replies):
    groups=defaultdict(list);pred=Counter();correct=[];supported=[];hold=[];by=defaultdict(list);ordered=[]
    for r in replies:
        pred[r['reply']]+=1
        ok=r['reply']==r['expected'] and r.get('stop','eos')=='eos'
        correct.append(ok);by[r['skill']].append(ok)
        (supported if r['answerable'] else hold).append(ok)
        groups[r['pair']].append(ok)
        if r['change']=='order':ordered.append(r)
    pair={k:all(v) for k,v in groups.items() if len(v)==2}
    order=defaultdict(set)
    for r in ordered:order[r['pair']].add(r['reply'])
    return dict(exact=rate(correct),pairs=rate(list(pair.values())),family=pair,supported=rate(supported),withhold=rate(hold),
                by_skill={k:rate(v) for k,v in by.items()},unique=len(pred),most_common=pred.most_common(1),
                order_sensitive=sum(len(v)>1 for v in order.values()),false_abstentions=sum(r['reply']=='Unknown' and r['answerable'] for r in replies),
                constant=len(pred)==1,always_decline=rate([not r['answerable'] for r in replies]))
def baseline(rows,first):
    out=[]
    import re
    for r in rows:
        matches=re.findall(r'[+-]\d+\.\d+ (?:mm|kPa|mV)', ' '.join(r['evidence']))
        value=matches[0 if first else -1] if matches else 'Unknown'
        out.append(dict(r,reply=value,expected=r['target']))
    return metrics(out)
def interval(values):
    if not values:return [None,None]
    gen=random.Random(984)
    v=sorted(statistics.mean(gen.choices(values,k=len(values))) for _ in range(1000))
    return [v[24],v[974]]
def compare(before,after):
    b=before['sigma'];a=after['sigma']
    base=max([b]+list(before['shortcuts'].values()),key=lambda s:s['pairs']['rate'])
    check(a['family'].keys()==base['family'].keys(),'Unmatched scenarios')
    diffs=[int(a['family'][k])-int(base['family'][k]) for k in a['family']]
    delta=statistics.mean(diffs)
    ci=interval(diffs)
    fails=[]
    if a['constant']:fails.append('constant reply')
    if len(diffs)<POLICY['minimum_families']:fails.append('too few families')
    if delta<.05:fails.append('pair gain under 5 points')
    if ci[0]<=0:fails.append('uncertain gain')
    for metric in ['supported','withhold']:
        if a[metric]['rate']<b[metric]['rate']-.03:fails.append(metric+' regression')
    if len(before['bpb'])!=2:fails.append('prose retention missing')
    for lane,prev in before['bpb'].items():
        if after['bpb'][lane]>prev*1.05:fails.append(lane+' regression')
    if a['by_skill']['copy']['rate']<b['by_skill']['copy']['rate']-.03:fails.append('copy regression')
    return dict(delta=delta,ci=ci,flags=fails,direction='inconclusive' if fails else 'replicate across seeds',decision='keep parent')
def weights(errors,arm):
    check(arm in ('uniform','adaptive','mixed'),'Unknown schedule')
    if arm=='uniform':return [1.]*len(SKILLS)
    w=[.25+errors[s] for s in SKILLS]
    if max(w)==min(w):return [1.]*len(w)
    return w if arm=='adaptive' else [(v*len(w)/sum(w)+1)/2 for v in w]

def sample(rows,rng,batch,arm,errors):
    skills=defaultdict(list)
    for r in rows:skills[r['skill']].append(r)
    keys=rng.choices(SKILLS,weights(errors,arm),k=batch//2)
    out=[]
    for k in keys:
        i=rng.randrange(len(skills[k])//2)*2
        out.extend(skills[k][i:i+2])
    return out

