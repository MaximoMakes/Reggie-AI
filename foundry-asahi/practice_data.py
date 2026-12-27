"""Procedural practice for exact readings, revisions and two-word names.
The only path from a label to the model is through the training loss.
"""
import random
from collections import Counter

def cases(dev=False,pairs=None):
    rng=random.Random(27913 if dev else 39145)
    people=('Kiran Tomas Bettina Roman Inez Mira Yann Brent Joelle Asha Amira Vance' if dev else
            'Pia Jade Milo Otto Ian Wen Saul Haya Bea Drew Hana Hugo Ruth Kris Liam Yuki').split()
    last=('Sato Green Soto Qin Deen March Patel Kerr' if dev else 'West Park Vega Wu Moon Quinn James Day Cole').split()
    units=('N·m W/m² kg/m³ km/h µg/L °F m^2 A/m' if dev else 'kPa mV Hz g m/s² °C mm kJ/mol').split()
    frames=(['{x} was reported by {a}.','On file for {a} we found {x}.','{a} submitted {x}.'] if dev else
            ['{a} recorded {x}.','Entry from {a}: {x}.','The reading for {a} is {x}.','{x} was filed by {a}.'])
    queries=(['Please check the file for {}. What value stands?', 'Find the valid measurement associated with {}.'] if dev else
             ['What did {} record?','Give me the current reading for {}.','Which value stands for {}?','What is the final result for {}?'])
    edits=(['A change for {a} to {x} was {v} by the panel.', 'Review for {a} ended with {x} being {v}.'] if dev else
           ['For {a}, the change to {x} was {v}.','The board {v} the new reading of {x} for {a}.',
            '{a} requested {x}. Decision was {v}.','Change for {a}: {x} ({v}).'])
    pairs=pairs if pairs is not None else (80 if dev else 512)
    out=[]
    for pair in range(pairs):
        label=['revision','name','revision','conflict','revision','missing','revision','order'][pair%8]
        people3=rng.sample(people,3)
        if label=='name' or (label!='revision' and rng.random()<.5):
            people3=[f'{p} {s}' for p,s in zip(people3,rng.sample(last,3))]
        a,b,c=people3
        unit=rng.choice(units)
        def val():
            places=rng.choice([3,5] if dev else [1,2,4])
            return rng.choice(['','+','-'])+str(rng.randrange(1,1000))+'.'+str(rng.randrange(10**places)).zfill(places)+' '+unit
        x,y,z=val(),val(),val()
        while len({x,y,z})<3:x,y,z=val(),val(),val()
        ix=rng.randrange(4)
        verbs=[('approved','rejected'),('accepted','declined'),('authorized','denied'),('confirmed','refused')][ix]
        f=rng.choice(frames);alt=rng.choice(frames);edit=rng.choice(edits);ask=rng.choice(queries)
        changed=rng.randrange(2)
        perm=list(range(3 if label=='revision' else 2));rng.shuffle(perm)
        for side in (0,1):
            rows=[f.format(a=a,x=x),alt.format(a=b,x=y)]
            who=a;reading=x
            if label=='revision':
                positive=side==changed
                rows.append(edit.format(a=a,x=z,v=verbs[0 if positive else 1]))
                if positive:reading=z
            if label=='name' and side:who=b;reading=y
            if label=='conflict' and side:rows[1]=alt.format(a=a,x=y);reading=None
            if label=='missing' and side:who=c;reading=None
            source=[rows[j] for j in perm]
            if label=='order' and side:source.reverse()
            target=f'{who} recorded {reading}.' if reading else 'Unknown.'
            out.append(dict(evidence=source,question=ask.format(who),target=target,pair=pair,skill=label))
    return out

def answerable(rows):
    return dict(Counter(r['skill'] for r in rows if r['target']!='Unknown.'))

def describe(rows,out):
    correct=[p['reply']==r['target'] and p['stop']=='eos' for p,r in zip(out,rows)]
    assert len(rows)==len(out)
    no=[j for j,r in enumerate(rows) if r['target']=='Unknown.']
    yes=[j for j,r in enumerate(rows) if r['target']!='Unknown.']
    pairs={}
    for j,row in enumerate(rows):
        if 'pair' in row:pairs.setdefault(str(row['pair']),[]).append(j)
    assert all(len(v)==2 for v in pairs.values())
    skills={}
    for i,j in pairs.values():
        rec=skills.setdefault(rows[i]['skill'],dict(both=0,total=0))
        rec['both']+=int(correct[i] and correct[j]);rec['total']+=1
    return dict(exact=sum(correct),n=len(rows),pairs=sum(v['both'] for v in skills.values()),total=len(pairs),
                supported=sum(correct[i] for i in yes),answers=len(yes),withheld=sum(correct[i] for i in no),holds=len(no),skills=skills)

