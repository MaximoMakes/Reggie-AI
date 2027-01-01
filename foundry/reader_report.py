"""Assemble reproducible results and inspect collisions after feature reduction."""
from pathlib import Path
import random,shutil,collections
import core as c,intake,reader_trial,reader_audit,reader,writer,reggie,practice_data,torch,practice

def check_set():
    rows=[];rng=random.Random(842137)
    people='Roscoe Anne Sasha Paolo Elaine Duncan Bill Yasir Yvonne Mel Maeve Eden Kiko'.split()
    units=['mA','ft','kV','mW','mm/s','µF','mol/L','°F']
    for i in range(100):
        skill=['definitions','no definition','earlier','withhold','categories'][i%5]
        a,b,d=rng.sample(people,3)
        unit=rng.choice(units)
        x,y,z=[str(n)+'.0300 '+unit for n in rng.sample(range(32,302),3)]
        nonce='zim'+''.join(rng.choices('abcdeghijklmnopqrst',k=7))
        other='vim'+''.join(rng.choices('abcdefghijlmnopqrst',k=6))
        records=[f'At opening the register read {x} for {a}.',f'At opening the register read {y} for {b}.']
        if i%3==1:records.append(f'Reading for {d} is -0.0850 {unit}.')
        if i%3==2:records=records[:1]
        permutation=rng.sample(list(range(len(records)+3)),len(records)+3)
        for j in (0,1):
            ask=f'Where does the current result for {a} stand?'
            if skill in ('definitions','no definition'):
                lines=records+[f'The file update for {a} of {z} came back {nonce}.']
                if skill=='definitions':
                    yes,no=('declined','accepted') if j else ('accepted','declined')
                    lines+=[f'Policy says {nonce} means {yes}.',f'Policy says {other} means {no}.']
                    lines=[lines[t] for t in permutation]
                    target=a+' recorded '+(x if j else z)+'.'
                else:
                    if j:lines=lines[::-1]
                    target='Unknown.'
            elif skill=='earlier':
                lines=records+[f'The updated form from {a} at {z} has been authorized.']
                if j:ask=f'What was the initial figure against {a}?'
                target=a+' recorded '+(x if j else z)+'.'
            elif skill=='withhold':
                lines=records+[f'The form to replace the result for {a} with {z} remains undecided.']
                target='Unknown.'
                if j:ask=f'What did {a} file originally?';target=a+' recorded '+x+'.'
            else:
                lines=[f'{a} was assigned to cabin Neptune.',f'{a} was assigned to class Falcon.',f'{b} was assigned to cabin Vega.']
                ask='Which '+('class' if j else 'cabin')+' was allocated to '+a+'?'
                target='Falcon.' if j else 'Neptune.'
            rows.append(dict(evidence=lines,question=ask,target=target,skill=skill,pair=i))
    return rows

def representation(r):
    rec=reader.encode(r,compact='focus')
    return intake.stable([rec[k] for k in ('ids','lines','features','links')])

def make(home):
    torch.set_num_threads(2)
    e=c.ROOT/'evidence';writers=c.ROOT/'writers'
    raw=c.read(home/'varied/raw.json');x=c.read(home/'varied/audit.json')
    meta=x['arch'];rows=reader_trial.trainset(True)
    assert meta['inputs']==intake.stable(rows)
    raw['inputs']['challenge']=check_set()
    # The second benchmark explicitly supplies vocabulary meanings. It is scored separately.
    raw['inputs']['explained']=[dict(r,evidence=r['evidence']+['Ratified means approved.','Vetoed means rejected.']) for r in raw['inputs']['transfer'] if r['skill']=='new verb']
    reader_trial.check_data(rows,raw['inputs'])
    index=set(map(representation,rows))
    x['overlap']={k:dict(n=len(rr),identical_features=sum(representation(r) in index for r in rr),
                   unique_features=len(set(map(representation,rr)))) for k,rr in raw['inputs'].items()}
    manifest={}
    for s in [631,632,633]:
        key='linked-'+str(s); name='reader-'+str(s)
        model=home/'varied'/(key+'.reggie')
        assert c.digest(model)==meta['arms'][key]['sha256']
        for branch in ('compact','focus','trial','varied'):
            report=c.read(home/branch/'report.json')
            assert report['arms'][key]['draws']==report['arms']['independent-'+str(s)]['draws']
        manifest[name]=c.digest(model)
        shutil.copyfile(model,writers/(name+'.reggie'))
        for arm in ('sequence-'+str(s),key,'independent-'+str(s)):
            old=arm.startswith('sequence')
            m=writer.load_model(writers/(arm+'.reggie')) if old else reader.load(reggie.Reader(home/'varied'/(arm+'.reggie')))
            for k in ('challenge','explained'):
                data=raw['inputs'][k]
                res=writer.generate(m,data,True) if old else reader.generate(m,data)
                x['results'][arm][k]=practice_data.describe(data,res)
                raw['outputs'][arm][k]=[(a['reply'],a['stop']) for a in res]
            print(arm,[(k,v['pairs']) for k,v in x['results'][arm].items()],flush=True)
    x['variants']={k:c.read(home/k/'report.json') for k in ('trial','compact','focus')}
    c.atomic(writers/'readers.json',manifest)
    c.atomic(e/'reader-results.json',x);c.atomic(e/'reader-raw.json',raw)
    print(x['overlap'])
if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]))
