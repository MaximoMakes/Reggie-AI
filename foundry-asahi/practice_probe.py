"""Separate post-design checks. Labels only appear in public evaluation.
Run with two matched trial directories to create the comparison receipt."""
from pathlib import Path
import argparse
import core as c,intake,practice_data as course

def rows():
    people=['Arlen','Lina','Hiram','Elena','Catalin','Daphne','Aaron','Kit']
    last=['Cloud','Price','Ortega','Levy','Hall','Finch','Fox','Hudson']
    old=['+3.30','-10.5','37.078','1.001','-0.50','22.09','+705.2','981.10']
    new=['+3.03','-10.3','37.708','1.100','+0.50','22.89','+750.2','891.10']
    units=['N·m','km/s','kPa','nm','°C','kg/L','rad/s','pF']
    # Every person appears in each family. The scenarios repeat and are not independent.
    out=[]
    groups=['decision','full name','negation','new verb','other person','original value']
    for family in groups:
        for i,who in enumerate(people):
            a=who+(' '+last[i] if family=='full name' else '')
            b=people[(i+2)%8];x=old[i]+' '+units[i];y=new[i]+' '+units[i]
            yes,no=[('approved','rejected'),('accepted','declined'),('authorized','denied'),('confirmed','refused')][i%4]
            q=f"Only signed changes count. What's the current result for {a}?"
            if family=='original value':q=f'Before any changes, what was the original value for {a}?'
            for j in (0,1):
                positive=(i+j)%2==0
                word=yes if positive else no
                if family=='negation':word='approved' if positive else 'not approved'
                if family=='new verb':word='ratified' if positive else 'vetoed'
                initial=f'The initial entry for {a} was {x}.'
                if family=='other person':
                    notes=[initial,f'{b} started at -7.21 {units[i]}.',f'The signed change to {y} for {b} was {word}.']
                else:
                    change=(f'{word.capitalize()} by the committee, the amendment for {a} proposed {y}.' if i%2==0
                            else f'{a} had a proposed replacement of {y}. The board marked it {word}.')
                    notes=[initial,change]
                if i%4 in (0,3):notes.reverse()
                value=y if positive and family not in ('original value','other person') else x
                out.append(dict(evidence=notes,question=q,target=f'{a} recorded {value}.',skill=family,pair=len(out)//2))
    return out

def compare(root,before,after,out):
    import writer,torch
    torch.set_num_threads(2)
    cases=rows()
    z=dict(cases=cases,cases_sha256=intake.stable(cases),arms={})
    for seed in (631,632,633):
        name='expanded-'+str(seed)
        ref=c.read(before/(name+'.json'));trial=c.read(after/(name+'.json'))
        assert ref['draws']==trial['draws'] and ref['metadata']['lesson_sha256']==trial['metadata']['lesson_sha256']
        for label,path in [('parent',root/f'context-{seed}.reggie'),('single',before/(name+'.reggie')),('line',after/(name+'.reggie'))]:
            digest=c.digest(path)
            assert digest==dict(parent=trial['metadata']['parent_sha256'],single=ref['sha256'],line=trial['sha256'])[label]
            raw=writer.generate(writer.load_model(path),cases,True)
            stats=course.describe(cases,raw)
            print(seed,label,stats['pairs'],{k:v['both'] for k,v in stats['skills'].items()},flush=True)
            z['arms'][label+'-'+str(seed)]=dict(sha256=digest,score=stats,raw=raw)
    c.atomic(out,z)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('single',type=Path);parser.add_argument('line',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args()
    compare(c.ROOT/'writers',args.single,args.line,args.out)

