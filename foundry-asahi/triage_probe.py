"""Diagnostic queue test. Labels stay outside selection. No training."""
import random,json
def cases():
    rng=random.Random(84715)
    people='Saskia Isabel Jonah Renata Lenora Devon Calvin Felipe Daria Mei Abel Gaia'.split()
    out=[]
    for i in range(120):
        a,b,h=rng.sample(people,3)
        unit=rng.choice(['kg','Pa','Hz','dL','kW','mm/s','kJ'])
        x,y,z=[f'{v/100:.2f} {unit}' for v in rng.sample(range(100,80000),3)]
        lines=[f'The lab notebook lists {a} at {x}.', f'{b} logged {z} on Monday.']
        def ask(q,v=None,who=a):
            out.append(dict(evidence=lines.copy(),question=q,target=f'{who} recorded {v}.' if v else 'Unknown.',group=i))
        mode=i%5
        if mode in (0,1):
            lines.insert(rng.randint(0,2),f'A replacement of {y} for {a} was approved after lunch.')
            ask(f'What was the first value submitted for {a}?' if mode==0 else f'What did {a} have on the sheet at the outset?',x)
            ask(f'What is the current entry for {a}?',y)
        elif mode==2:
            decision=rng.choice(['endorsed','turned down'])
            lines.insert(rng.randint(0,2),f'The panel {decision} a revision to {y} for {a}.')
            ask(f'What is the current entry for {a}?',y if decision=='endorsed' else x)
            ask(f'What reading belongs to {b}?',z,b)
        elif mode==3:
            ask(f'How much did {a} record?',x)
            ask(f'What was the entry for {h}?')
        else:
            lines.append(f'The other lab notebook lists {a} at {y}.')
            ask(f'If both notebooks count equally, what single reading did {a} record?')
            ask(f'Which value did {b} log?',z,b)
    return out

def run():
    import core as c,triage,practice,intake
    rows=cases()
    protected=c.read(c.ROOT/'evidence/curriculum-raw.json')['cases']
    import curriculum,practice_data
    previous=sum(protected.values(),[])+curriculum.create()+practice_data.cases()
    assert not set(map(practice.prompt,rows))&set(map(practice.prompt,previous))
    result=triage.rank([dict(question=r['question'],evidence=r['evidence']) for r in rows])
    assert not result['duplicates']
    def wrong(r):
        a=r['predictions'][1]
        return a['stop']!='eos' or a['reply']!=rows[r['index']]['target']
    n=len(rows)//4;total=sum(map(wrong,result['rows']))
    stats=dict(rows=len(rows),errors=total,budget=n,found=sum(map(wrong,result['rows'][:n])),
          uniform_expected=n*total/len(rows),missed_by_flags=sum(wrong(r) for r in result['rows'] if not r['risk']),
          unanimous_errors=sum(wrong(r) for r in result['rows'] if r['distinct']==1),
          flagged=result['flagged'],input_sha256=intake.stable(rows),audit='unseen fictional prompts, public diagnostic')
    return dict(stats=stats,rows=rows,selection=result['rows'])
if __name__=='__main__':print(json.dumps(run()['stats'],indent=2))
