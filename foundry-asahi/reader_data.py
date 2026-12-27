"""Writer 6. Independently generated lessons and public transfer checks."""
import random

# Evaluation-only terms do not appear in the training vocabulary or training prompts.
DECISIONS=[('approved','rejected'),('authorized','denied'),('accepted','declined'),('confirmed','refused'),
           ('adopted','blocked'),('allowed','dismissed'),('enacted','cancelled'),('cleared','disallowed')]
FIELDS=['locker','town','color','station','team','route','code','project','desk','animal']
HISTORY=['original','earliest','initial','first','prior','previous','before','starting','originally']
LATEST=['final','latest','current','now','updated','today','valid','newest']
def build(test=False,pairs=None):
    rng=random.Random(307199 if test else 192131)
    names=('Tessa Wyatt Jonas Lionel Suki Malin Rhea Caitlin Jorge Ivan Noura' if test else
        'Neil Toni Rory Mason Dan Dahlia Liv Margo Yasmin Felix April Janet Uri Erica Matt Isaac Kenji Fran Timo Vadim').split()
    surnames=('Choi Wood Fraser Patel Ito Lowe' if test else 'Lynn Quinn Singh Kim Yu Day Shaw Mann Xu Knox').split()
    labels=('bunk venue badge sponsor district permit' if test else ' '.join(FIELDS)).split()
    places=('Coppervale Ashgrove Westpine Firbay Larchmere Rosebank Winnock Sundale' if test else
            'Holt Quill Hazel Lark Rain Pine Marsh Bay Glen Maple Juniper Falcon Rust Grove Owl Oak Violet Teal Boulder Orchid Laurel').split()
    units=('mN m/s² kJ/kg µL mbar J/mol cm³ kWh' if test else 'mm kPa °C dB km/h mL g V kg/s N·m W/m² A').split()
    base=(['{x} is the amount the clerk put under {a}.','Looking up {a} yields {x}.','By noon {a} had entered {x}.'] if test else
          ['{a} recorded {x}.','Entry for {a}: {x}.','{x} was filed by {a}.','Record from {a} was {x}.',
           'At inspection {a} gave {x}.','{x} according to {a}.','The log puts {a} at {x}.','Initial value for {a} was {x}.'])
    changes=(['Upon review, {a} had a change of {x} marked {d}.','It was {d} that {a} could amend it to {x}.',
              'Status of the {x} replacement from {a} is {d}.'] if test else
            ['The updated reading of {x} for {a} was {d}.','The board {d} {x} for {a}.',
             'For {a}, correction to {x}: {d}.','{d} change for {a} to {x}.',
             'Proposed by {a}: {x}. It was {d}.','{a} requested {x} and the desk {d} it.'])
    definitions=(['The term {k} stands for {v}.','In our office, {k} signifies {v}.'] if test else
                 ['{k} means {v}.','The word {k} means {v}.','Here {k} is the code for {v}.','{k} = {v}.'])
    desc=(["{a} reports a {f} of {v}.","They gave {a} the {f} {v}.","{v} appears next to {a} under {f}."] if test else
          ["{a}'s {f} is {v}.","For {a}, {f}: {v}.","{v} is the {f} for {a}.",
           "Under {f}, {a} has {v}.","{a} chose {v} as the {f}.","{a} listed {f} {v}."])
    q_field=(['Which {f} did {a} get?','I need the {f} that goes with {a}.'] if test else
             ["What is {a}'s {f}?","Give the {f} for {a}.","What {f} is listed under {a}?","Which {f} belongs to {a}?"])
    old=(['What was on the initial slip for {}?','Find the earliest number submitted by {}.','What did {} have before the revision?'] if test else
         ['Show the original reading for {}.','Give the first entry for {}.','Give me the previous value for {}.',
          'What was the initial result for {}?','Before it changed, what did {} record?', 'What was filed originally by {}?',
          'What was the earliest measurement for {}?','What was the starting figure for {}?','Find the prior entry from {}.'])
    now=(['Check the register and tell me the current amount for {}.','Which figure belongs with {} now?'] if test else
         ['What did {} record?','What is the current value for {}?','Give the latest for {}.','What result stands for {}?',
          'Which reading is valid for {}?','What was the updated number from {}?', 'What is the final reading for {}?',
          'What is on file for {} today?','Give the newest entry by {}.'])
    kinds='decision negation earlier glossary reversal missing duplicate distraction lookup field person free_missing pending plain'.split()
    out=[]
    for i in range(pairs or (168 if test else 2240)):
        kind=kinds[i%len(kinds)]
        a,b,c=rng.sample(names,3)
        if rng.random()<.35:
            sa,sb,sc=rng.sample(surnames,3);a+=' '+sa;b+=' '+sb;c+=' '+sc
        u=rng.choice(units)
        def reading():
            return rng.choice(['','+','-'])+str(rng.randint(1,8900))+'.'+str(rng.randrange(1000)).zfill(3)+rng.choice(['0',''])+' '+u
        x,y,z=reading(),reading(),reading()
        while len({x,y,z})<3:x,y,z=reading(),reading(),reading()
        facts=[rng.choice(base).format(a=w,x=v) for w,v in [(a,x),(b,y)]]
        first,latest=rng.choice(old).format(a),rng.choice(now).format(a)
        pos,neg=rng.choice(DECISIONS)
        edit=rng.choice(changes)
        if kind in ('earlier','reversal'):facts.append(edit.format(a=a,d=pos,x=z))
        if kind in ('missing','plain') and rng.random()<.35:facts.append('Another meeting was scheduled at 11 pm.')
        if kind in ('lookup','field','person','free_missing'):
            f,g=rng.sample(labels,2)
            values=rng.sample(places,6)
            if rng.random()<.42:values=[values[0]+' '+values[3],values[1]+' '+values[4],values[2]+' '+values[5]]
            facts=[rng.choice(desc).format(a=e,f=h,v=v) for (e,h),v in zip([(a,f),(b,f),(a,g)],values)]
            question=rng.choice(q_field)
        term=('syn' if test else 'bit')+''.join(rng.choices('abcdefghijklmnop',k=6))
        define=rng.choice(definitions)
        rows=[]
        for j in (0,1):
            ls=facts.copy();q=latest;who=a;value=x
            if kind=='decision':
                ls.append(edit.format(a=a,d=pos if j else neg,x=z))
                if j:value=z
            if kind=='negation':
                ls.append(edit.format(a=a,d=pos if j else (rng.choice(['not ','never '])+pos),x=z))
                if j:value=z
            if kind in ('earlier','reversal'):
                q=first if j else latest
                value=x if j else z
            if kind=='glossary':
                ls.extend([edit.format(a=a,d=term,x=z),define.format(k=term,v=pos if j else neg),
                           define.format(k=term+'a',v=neg if j else pos)])
                if j:value=z
            if kind=='pending':
                ls.append(edit.format(a=a,d=rng.choice(['pending','undecided','unresolved']),x=z))
                q=first if j else latest
                if not j:value=None
            if kind=='missing' and j:q=rng.choice(now).format(c);value=None
            if kind=='duplicate' and j:ls.append(rng.choice(base).format(a=a,x=z));value=None
            if kind=='distraction':ls.append(edit.format(a=b,d=pos if j else neg,x=z))
            if kind=='plain' and j:q=rng.choice(now).format(b);value=y;who=b
            ans=f'{who} recorded {value}.' if value else 'Unknown.'
            if kind in ('lookup','field','person','free_missing'):
                subject,field,idx=a,f,0
                if j:
                    if kind=='free_missing':subject=c;idx=None
                    elif kind in ('person','lookup'):subject=b;idx=1
                    else:field=g;idx=2
                q=question.format(a=subject,f=field)
                ans=values[idx]+'.' if idx is not None else 'Unknown.'
            rows.append(dict(evidence=ls,question=q,target=ans,pair=i,skill=kind))
        order=rng.sample(range(len(rows[0]['evidence'])),len(rows[0]['evidence']))
        for j,row in enumerate(rows):
            if len(row['evidence'])==len(order):row['evidence']=[row['evidence'][n] for n in order]
            else:rng.shuffle(row['evidence'])
            if kind=='reversal' and j:row['evidence'].reverse()
        rng.shuffle(rows);out.extend(rows)
    return out

def varied():
    """Vary the number of competing records independently of the update and the question."""
    rng=random.Random(50192);rows=[]
    for i in range(1200):
        a,b,d,e,g=rng.sample('Eldon Ayra Mila Xander Jasper Mina Liam Nia Dima Bruno Sven Cai Ted Val Brit Bree Vincent'.split(),5)
        unit=rng.choice(['mg','Hz','L','m/s','kg','mV','mm','V','°C'])
        x,y,z,j,k=[str(v/100)+' '+unit for v in rng.sample(range(10,99999),5)]
        others=[f'{n} submitted {v}.' for n,v in [(b,z),(d,j),(e,k)]][:rng.choice([0,0,1,2,3])]
        pos,neg=rng.choice(DECISIONS)
        h,l=rng.sample(FIELDS,2);items=rng.sample('Delta Iris Glade Zephyr Basin Petal Hills Violet Vine River Sound Lake Orchid Snow Basin'.split()[:-1],4)
        skill=['edit','original','conflict','pending','negative','word','glossary','word','absent','word','glossary','simple'][i%12]
        coin=rng.randint(0,1)
        for side in (0,1):
            current=(coin==side)
            prompt=f'What is the current measurement for {a}?';val=x
            ls=others+[f'{a} entered {x}.']
            if skill in ('edit','original','negative','pending','glossary'):
                term=pos if current else neg
                if skill=='original':
                    term=pos
                    if not current:prompt=f'What was the {rng.choice(HISTORY)} reading for {a}?'
                if skill=='negative' and not current:term=rng.choice(['not ','never '])+pos
                if skill=='pending' and not current:term='undecided'
                if skill=='glossary':
                    gloss='tab'+''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=5))
                    ls.append(f'{gloss} means {term}.');term=gloss
                ls.append(f'{a} asked to use {y}. It was {term}.')
                if current:val=y
                elif skill=='pending':val=None
            if skill=='conflict' and not current:ls.append(f'{a} submitted {y}.');val=None
            if skill=='absent' and not current:prompt=f'What did {g} record?';val=None
            if skill=='simple' and current:ls[-1]=f'{a} gave {y}.';val=y
            target=f'{a} recorded {val}.' if val else 'Unknown.'
            if skill=='word':
                ls=[f"{a}'s {h} is {items[0]}."]
                if rng.randrange(2):ls.append(f"{b}'s {h} is {items[1]}.")
                if rng.randrange(2):ls.append(f"{d}'s {l} is {items[2]}.")
                prompt=f'What {h if current else l} did {a} choose?';target=items[0]+'.' if current else 'Unknown.'
            rng.shuffle(ls)
            rows.append(dict(evidence=ls,question=prompt,target=target,skill=skill,pair=i))
    return rows
