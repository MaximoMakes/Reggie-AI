"""Compare every reply, copied source index and stop flag across three independent implementations."""
from pathlib import Path
import os,sys,time,threading
import core as c,reggie,reader_cpu
def check(path,suites):
    import torch,writer,reader
    torch.set_num_threads(2)
    model=writer.load_model(path)
    stop=threading.Event()
    report=dict(weights=c.digest(path),checks={},rows=0)
    engine=reader_cpu.Engine(reggie.Reader(path))
    kernel=engine.kernel
    for suite,rows in suites.items():
        ref=reader.generate(model,rows)
        report['rows']+=len(rows)
        stats={}
        for name,f in [('numpy',None),('native',kernel)]:
            if name=='native' and not f:continue
            engine.kernel=f
            issues=[]
            for i,(r,want) in enumerate(zip(rows,ref)):
                m=dict(completion_tokens=0,stop='length')
                text=''.join(engine.stream(r['evidence'],r['question'],12,m,stop))
                if [text,m['stop'],m['copied_lines']]!=[want['reply'],{'limit':'length'}.get(want['stop'],want['stop']),want['copied_lines']]:
                    issues.append([i,text,want['reply'],m['copied_lines'],want['copied_lines']])
            stats[name]=dict(total=len(rows),differences=issues)
            if issues:print(suite,name,len(issues),issues[:2],flush=True)
        report['checks'][suite]=stats
    print(path.name,report['rows'],sum(len(v['differences']) for group in report['checks'].values() for v in group.values()),flush=True)
    return report
if __name__=='__main__':
    import binding_data,binding_trial
    cases=binding_trial.sets()
    import field15
    cases['missing']=binding_data.missing(True)
    cases['after']=field15.questions()
    report=[check(Path(path),cases) for path in sys.argv[2:]]
    c.atomic(Path(sys.argv[1]),report)
