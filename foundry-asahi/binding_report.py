"""Package public trial receipts, filtered pair results and a selected Reader 7."""
import sys,shutil
import torch,writer,binding_trial,binding_data,field15,reader,reader_trial,practice_data,intake,core as c
from pathlib import Path
def report(home):
    torch.set_num_threads(2)
    root=c.ROOT
    source=home/'extended/w64-633.reggie'
    trials={key:c.read(home/key/'report.json') for key in ('trials','extended','subject')}
    selected=trials['extended']['arms']['w64-633']
    assert c.digest(source)==selected['sha256']
    for name,trial in trials.items():
        for s in (631,632,633):
            assert len(set(v['draws'] for k,v in trial['arms'].items() if k.startswith('w') and k.endswith('-'+str(s))))==1
    prompts=binding_trial.sets()
    prompts['missing']=binding_data.missing(True)
    prompts['after']=field15.questions()
    rows=binding_trial.data(True)
    reader_trial.check_data(rows,prompts)
    assert intake.stable(rows)==trials['extended']['data_sha256']
    def fingerprint(row):
        r=reader.encode(row,compact='clauses')
        return intake.stable([r[k] for k in ('ids','lines','features','links')])
    seen=set(map(fingerprint,rows))
    compare={}
    for k,rows in prompts.items():
        grouped={}
        for i,r in enumerate(rows):
            if 'pair' in r:grouped.setdefault(str(r['pair']),[]).append(i)
        indices=[i for pair in grouped.values() if all(fingerprint(rows[j]) not in seen for j in pair) for i in pair]
        compare[k]=dict(indices=indices)
    raw={}
    for key,path in [('reader-631',root/'writers/reader-631.reggie'),('reader-7',source)]:
        net=writer.load_model(path)
        results,answers=binding_trial.assess(net,prompts)
        for k,rows in prompts.items():
            indices=compare[k]['indices']
            subset=practice_data.describe([rows[i] for i in indices],[dict(reply=answers[k][i][0],stop=answers[k][i][1]) for i in indices])
            compare[k][key]=dict(all=results[k],filtered=subset)
            if key=='reader-7' and k in selected['scores']:assert results[k]==selected['scores'][k]
        print(key,[(k,v['pairs'],v['total'],compare[k][key]['filtered']['pairs'],compare[k][key]['filtered']['total']) for k,v in results.items()],flush=True)
        print(results['after'],flush=True)
        raw[key]={k:answers[k] for k in ['after','binding','missing']}
    c.atomic(root/'evidence/binding.json',dict(arm='extended/w64-633',experiments=trials,compare=compare))
    c.atomic(root/'evidence/binding-raw.json',dict(field=prompts['after'],outputs=raw))
    shutil.copyfile(source,root/'writers/reader-7.reggie')
    c.atomic(root/'writers/binding.json',{'reader-7':c.digest(source)})
if __name__=='__main__':report(Path(sys.argv[1]))
