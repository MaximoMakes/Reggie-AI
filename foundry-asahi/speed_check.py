"""Side-by-side local speed check. Run in separate interpreters with the same ordered prompts."""
from pathlib import Path
import json,statistics,subprocess,sys,time,tempfile,os
code=r"""
import time
start=time.perf_counter()
import core as c,reggie_runner as rr,sys,json
rows=c.read('evidence/reader-field.json')['inputs']
def one(row):
    ms=[dict(role='user',content='\n'.join(row['evidence']+[row['question']]))]
    out=list(rr.ENGINE.stream(dict(messages=ms,model=sys.argv[1],device='cpu')))
    return ''.join(item.get('delta','') for item in out),out[-1]['done']
_,info=one(rows[0]);cold=(time.perf_counter()-start)*1000
latency=[];outputs=[]
for row in rows*3:
    t=time.perf_counter()
    reply,meta=one(row)
    latency.append(round((time.perf_counter()-t)*1000,4))
    outputs.append([reply,meta['stop'],meta.get('copied_lines')])
assert outputs[:32]==outputs[32:64]==outputs[64:]
print(json.dumps(dict(first_ms=round(cold,3),torch='torch' in sys.modules,engine=info.get('engine',info['backend']),warm_ms=latency,outputs=outputs[:32],bytes=rr.resolve(sys.argv[1]).stat().st_size)))
"""
def bench(root,key,runs=3):
    with tempfile.TemporaryDirectory() as home:
        raw=[json.loads(subprocess.check_output([sys.executable,'-B','-X','utf8','-c',code,key],
              env=dict(os.environ,FOUNDRY_HOME=home),cwd=root,timeout=60)) for i in range(runs)]
    times=sorted(sum([v['warm_ms'] for v in raw],[]));ms=[v['first_ms'] for v in raw]
    assert all(x['outputs']==raw[0]['outputs'] for x in raw)
    stats=dict(model=key,cold_ms=statistics.median(ms),warm_ms=statistics.median(times),p95_ms=times[int(len(times)*.95)],
               requests=len(times),bytes=raw[0]['bytes'],engine=raw[0]['engine'],torch=raw[0]['torch'])
    print(stats,flush=True)
    return dict(summary=stats,raw=raw)
if __name__=='__main__':
    path,model,out=sys.argv[1:]
    Path(out).write_text(json.dumps(bench(Path(path).resolve(),model),indent=1),encoding='utf8')
