"""Synthetic teaching and independently worded public pairs. Split by names, labels, fields and templates."""
import random
def cases(test=False,count=None):
    rng=random.Random(27135 if test else 53874)
    names=('Anika Bora Clover Drew Esme Hugo Ivana Khalil Mikael Omar Petra Rubin Serafina Theo Vance' if test else
           'Addie Kai Penny Ilan Nora Yuri Finn Brie Wes Yoko Lex Juan Nadia Calvin Erin Iris Remy Bram Jamal').split()
    attrs=('jacket chalet scarf marker canoe folder guitar mug trailer pennant' if test else
           'hat card bag ticket team scarfbox gate badge pass station route cabin booth plate colors flag tool pencil helmet map').split()
    values=('Graphite Tangerine Cherry Hazelnut Pistachio Bronze Emerald Cerise Onyx Jade Beige Lavender' if test else
            'Fern Pearl Mint Russet Lime Violet Cream Orange Purple Red Blue Pink White Cyan Black Brown').split()
    values+=['Silver Peak','Wood Lake','Rose Meadow','Juniper Ridge'] if test else ['Amber Hill','Cedar Run','Snow Line','Copper Cove']
    kinds=['two fields','changed owner','distracting owner','missing field','numbers','definition','three fields','reversed','changed value','conflict']
    out=[]
    def describe(a,f,x):
        return rng.choice([f'For {a}, mark {x} as the {f}',f'The {f} belonging to {a} looks {x}',f'{a} was issued the {x} {f}'] if test else
              [f"{a}'s {f} is {x}", f'{a} has a {x} {f}',f'{a} kept the {x} {f}',f'{a} picked {x} as the {f}',f'The {f} for {a} is {x}'])
    def ask(a,f):
        return rng.choice([f'Tell me which {f} ended up with {a}.', f'When you look at {a}, which {f} do you see?',f'Identify the {f} belonging to {a}.'] if test else
              [f'What is the {f} for {a}?',f"Which {f} is {a}'s?",f'What {f} does {a} have?',f"Name {a}'s {f}.",f'What color is the {f} for {a}?'])
    for i in range(count or (300 if test else 3000)):
        kind=kinds[i%len(kinds)]
        a,b,c=rng.sample(names,3)
        f,g,h=rng.sample(attrs,3)
        x,y,z,w=rng.sample(values,4)
        join=rng.choice([' and also ', ' alongside ', ' plus '] if test else [' and ', ' with ', ' plus ', '; '])
        def shared(records):
            pairs=[rng.choice([f'the {v} {k}',f'the {k} in {v}'] if test else [f'a {v} {k}',f'a {k} of {v}',f'the {v} {k}']) for k,v in records]
            return a+rng.choice([' left carrying ',' was allocated '] if test else [' has ',' was given ',' chose ',' received '])+join.join(pairs)+'.'
        def one(lines,q,t):
            out.append(dict(pair=i,evidence=lines,question=q,target=t,skill=kind))
        if kind=='numbers':
            unit=rng.choice(['mW','s','V','mm'] if test else ['mV','kg','kPa','cm'])
            n,m=[f'{j:+.3f} {unit}' for j in rng.sample(range(-249,249),2)]
            line=f'{a} finished on {n} whereas {b} came in at {m}.' if test else rng.choice([f'{a} filed {n} and {b} logged {m}.',f'{a} recorded {n} while {b} reported {m}.',f'{a} at {n}; {b} at {m}.'])
            for p,v in [(a,n),(b,m)]:one([line],f'Which result fell to {p}?' if test else f'What did {p} record?',f'{p} recorded {v}.')
        elif kind=='definition':
            nonce=('unk' if test else 'wx')+''.join(rng.choices('fghijklmno',k=6))
            term1,term2=rng.choice([('approved','rejected'),('accepted','declined'),('allowed','denied')])
            n,m=[f'{j:+.2f} kPa' for j in rng.sample(range(-150,150),2)]
            for flag,term in enumerate([term1,term2]):
                lines=[f'{a} logged {n}.',f'The replacement for {a} of {m} was {nonce}.',
                    f'In this department {nonce} signifies {term}.' if test else f'{nonce} means {term}.']
                if i%3:lines.insert(i%4,f'{b} submitted {rng.randint(7,99)}.40 kPa.')
                one(lines,f'Which value now applies to {a}?' if test else f'What is the current result for {a}?',f'{a} recorded {n if flag else m}.')
        elif kind=='changed owner':
            line=describe(a,f,x)+(' whilst ' if test else ' while ')+describe(b,f,y)+'.'
            for p,v in [(a,x),(b,y)]:one([line],ask(p,f),v+'.')
        elif kind=='conflict':
            lines=[describe(a,f,x)+'.',describe(a,f,y)+'.',describe(b,f,w)+'.']
            rng.shuffle(lines)
            one(lines,ask(a,f),'Unknown.');one(lines,ask(b,f),w+'.')
        elif kind=='changed value':
            question=ask(a,g)
            for v in (y,w):one([shared([(f,x),(g,v)]),describe(b,g,z)+'.'],question,v+'.')
        else:
            records=[(f,x),(g,y)]
            if kind=='three fields':records.insert(1,(h,z))
            if rng.getrandbits(1):records.reverse()
            if kind=='missing field':records=[(f,x)]
            main=shared(records)
            rows=[main]
            if kind in ('missing field','distracting owner','reversed') or i%3==1:
                rows.append(describe(b,g,w)+'.');rng.shuffle(rows)
            q=ask(a,f)
            one(rows,q,x+'.')
            if kind=='reversed':
                one([shared(records[::-1]) if l==main else l for l in rows],q,x+'.')
            else:one(rows,ask(a,g),'Unknown.' if kind=='missing field' else y+'.')
    return out

def missing(test=False):
    """Vary what is missing independently of the number of fields and distractors."""
    rng=random.Random(98173 if test else 4921)
    rows=[];limit=120 if test else 1200
    for i in range(limit):
        a,b,c,d,e,f=rng.sample(('Kellan Sasha Oliver Cyrus Leonie Matthias Edith Rajan Aziza Lynette Zoe Micha' if test else 'Keeley Nora Lillian Reza Trevor Frankie Usha Tracy Andy Dia Lenny George Ruby Saul Kate').split(),6)
        field,extra,absent=rng.sample(('patrol band skiff shawl boat trail sticker helmet' if test else 'ball group ribbon badge permit item uniform coat hall town spot name flag').split(),3)
        x,y,z,m,n,k=rng.sample(('Quartz Hollow Granite Sherwood Azure Olive Salt Flake Silver Teal' if test else 'Mango Maple Lake Coral Anchor Glacier Bumble Sage Fir Larch Cotton Lily Echo').split(),6)
        skill=['missing owner','missing property','conflicting','irrelevant record','swap owner'][i%5]
        def phrase(who,what,v):
            return rng.choice([f'{who} went for the {v} {what}.',f'The {what} shown beside {who} reads {v}.'] if test else
                [f'{who} has the {v} {what}.',f'{v} is the {what} of {who}.',f"{who}'s {what} is {v}.",f'{who} picked {v} for the {what}.'])
        lines=[phrase(a,field,x),phrase(b,field,y)]
        if skill=='conflicting':lines.append(phrase(a,field,z))
        else:lines.append(phrase(a,extra,z))
        lines+=[phrase(d,field,m),phrase(e,extra,n),phrase(f,field,k)][:rng.randrange(4)]
        rng.shuffle(lines)
        options={'missing owner':[(a,field,x),(c,field,None)],'missing property':[(a,absent,None),(a,extra,z)],
                 'conflicting':[(a,field,None),(b,field,y)],'irrelevant record':[(c,field,None),(c,field,None)],
                 'swap owner':[(a,field,x),(b,field,y)]}[skill]
        if rng.getrandbits(1):options.reverse()
        for j,(person,item,answer) in enumerate(options):
            notes=lines[:]
            if skill=='irrelevant record' and j:notes=notes[::-1]+[phrase(d,extra,y)]
            q=f'I was hoping to learn which {item} {person} went for.' if test else rng.choice([f"Name {person}'s {item}.",f'What {item} goes with {person}?',f'Which {item} was chosen for {person}?'])
            rows.append(dict(evidence=notes,question=q,target=(answer or 'Unknown')+'.',pair=i,skill=skill))
    return rows
