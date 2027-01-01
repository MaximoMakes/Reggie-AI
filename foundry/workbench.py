"""Shared local application services for the paired lab and measurement writer."""
import json,sys,subprocess,threading,functools
import core as c,arena
from pathlib import Path

LAB=c.ROOT/'writers'
guard=threading.Lock()
@functools.lru_cache(maxsize=2)
def _net(file,digest):
    import writer,torch
    torch.set_num_threads(2)
    c.check(c.digest(file)==digest,'Writer weights changed')
    return writer.load_model(file)
def writing(payload):
    key=payload.get('model','context-631')
    data=c.read(LAB/'results.json')['results']
    if isinstance(key,str) and key.startswith(('lesson-','revision-')):
        from practice import candidate
        file,digest=candidate(key)
    else:
        c.check(key in data and c.re.fullmatch(r'(?:context|token)-63[123]',key),'Unknown specialist')
        file=LAB/(key+'.reggie')
        digest=data[key]['sha256']
    lines=payload.get('evidence',[])
    c.check(isinstance(lines,list) and len(lines)<=8,'Use separate evidence lines')
    with guard:
        import writer
        query=dict(evidence=lines,question=payload.get('question'))
        compound=bool(payload.get('compound',True))
        writer.encode(query,compound)
        model=_net(file,digest)
        raw=writer.generate(model,[query],compound)[0]
        words={t for line in lines for t in writer.pieces(line,compound,model.phrases)}
        recognized=[t for line in lines for t in writer.tokens(line,compound) if t.lower() in writer.VERBS]
        diagnostics=[]
        if model.revised in (6,7):
            if raw.get('copied_lines'):diagnostics.append('Copied from lines '+', '.join(map(str,raw['copied_lines'])))
        elif model.revised:
            if not recognized:diagnostics.append('No familiar decision word in the notes.')
            if len(recognized)>1:diagnostics.append('The practice course used one decision per example.')
            if c.re.search(r"\b(?:not|never|no)\b|n['’]t\b",' '.join(lines),c.re.I):
                diagnostics.append('Check the negation. This writer can reverse its meaning.')
        return dict(**raw,compound=compound,model=key,sha256=digest,decision_words=recognized if model.revised else [],diagnostics=diagnostics,
                    appears_in_input=[t in words for t in raw['tokens']])
def request(a):
    op=a['op']
    if op=='writer':return writing(a)
    if op=='writerstats':
        stats=c.read(LAB/'results.json')
        probes=c.read(LAB/'stress.json')
        for k,res in stats['results'].items():
            for name in ('stress','units'):
                res['scores'][name]=probes[name]['results'][k]['compound']
                res['scores'][name+'_original']=probes[name]['results'][k]['scores']
        return stats
    if op=='writerexamples':
        dst={'final':c.read(LAB/'public.json')}
        for name,suite in c.read(LAB/'stress.json').items():
            dst[name]=[dict(case=case,results={k:dict(current=res['new'][i],prior=res['raw'][i]) for k,res in suite['results'].items()}) for i,case in enumerate(suite['cases'])]
        return dst
    if op=='clinic':
        import clinic
        return clinic.scan(a)
    if op=='batches':return dict(templates=arena.SAMPLE,archive=arena.archive())
    if op=='history':return arena.archive(a['key'])
    if op=='arena':
        arena.prepare(a.get('cases',arena.SAMPLE))
        proc=subprocess.run([sys.executable,'-B','-X','utf8',str(c.ROOT/'arena.py')],input=json.dumps(a),
            capture_output=True,text=True,encoding='utf8',cwd=c.ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode:
            try:msg=json.loads(proc.stdout)['error']
            except Exception:msg=proc.stderr[-440:] or 'Comparison did not finish'
            raise ValueError(msg)
        return json.loads(proc.stdout)
    raise ValueError('Unknown action')
