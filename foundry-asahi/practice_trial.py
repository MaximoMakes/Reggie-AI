"""Matched lexical ablation on synthetic public examples with approved project weights."""
import argparse,time,os,sys
import core as c,jobs,intake,practice_data as data
from pathlib import Path

def trial(folder,device,steps,protected=False,broadcast=False):
    import practice_train as tr,writer as w,writer_stress
    folder.mkdir(exist_ok=False,parents=True)
    lab=c.ROOT/'writers'
    stats=c.read(lab/'results.json')
    rows=data.cases()
    tests=dict(revisions=data.cases(True),previous=w.final_set(),stress=writer_stress.examples())
    def identity(x):return intake.norm('\n'.join([*x['evidence'],x['question']]))
    train=set(map(identity,rows+w.build_examples('train',1200)))
    assert not train.intersection({identity(r) for suite in tests.values() for r in suite})
    report=dict(steps=steps,device=device,train=intake.stable(rows),tests={k:intake.stable(v) for k,v in tests.items()},
                primary='Both members of a revision pair are exact and stop naturally',
                secondary=['Two-part names','Supported answers','Withholding','Previous wording retention','Mixed stress'],
                arms={})
    c.atomic(folder/'summary.json',report)
    for seed in (631,632,633):
        source=lab/f'context-{seed}.reggie'
        assert c.digest(source)==stats['results'][source.stem]['sha256']
        for expanded in ((True,) if broadcast else (False,True)):
            label=('expanded-' if expanded else 'base-')+str(seed)
            plan=dict(broadcast=broadcast,protect=protected,phrases=protected,seed=seed,steps=steps,device=device,expanded=expanded,source=source.stem,kind='course')
            z=tr.run(plan,source,rows,tests,folder/(label+'.reggie'),lambda *_:None)
            c.atomic(folder/(label+'.json'),z)
            info={k:v for k,v in z.items() if k not in ['tests','trace']}
            info['scores']={k:{s:r[s]['score'] for s in ('parent','candidate')} for k,r in z['tests'].items()}
            report['arms'][label]=info
            if expanded and not broadcast:assert report['arms'][f'base-{seed}']['draws']==info['draws']
            c.atomic(folder/'summary.json',report)
            print(label,round(z['trace'][-1]['loss'],4),[s['candidate']['pairs'] for s in info['scores'].values()],
                info['scores']['revisions']['candidate']['skills'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--steps',type=int,default=240)
    parser.add_argument('--protected',action='store_true')
    parser.add_argument('--broadcast',action='store_true')
    args=parser.parse_args();c.check(1<=args.steps<=600,'Use a short run')
    c.DATA.mkdir(exist_ok=True,parents=True)
    with jobs.global_lock(1):
        if args.device=='cuda':
            from train2 import validate_free
            validate_free()
        trial(args.out,args.device,args.steps,args.protected,args.broadcast)

