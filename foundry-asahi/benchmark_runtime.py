"""Fixed-token parity and timing, independent of whether EOS appears early."""
import core as c,torch,time,statistics,reggie,jobs,argparse
from fast_decode import load,KV,Replay
def sync(device):
    if device=='cuda':torch.cuda.synchronize()
@torch.inference_mode()
def compare(path,device,duration=24,packed=True,repeat=7):
    reader=reggie.open_model(path);m=load(reader,device,packed)
    ids=c.TOK.encode('User: '+'The clock was slow, so the group boarded the train before lunch. '*repeat+'\nReggie:',True,False)[:860]
    graph=None;capture=0
    if device=='cuda':
        sync(device);t=time.perf_counter();graph=Replay(m);sync(device);capture=time.perf_counter()-t
    def decode(cached):
        data=ids[:];kv=KV(m,len(ids)+duration);scores=[]
        for i in range(duration):
            if cached=='graph':logits=graph.reset(data) if i==0 else graph.step(data[-1])
            else:logits=kv.advance(data if i==0 else data[-1:]) if cached else m(torch.tensor([data],device=device))[0,-1]
            data.append(int(logits[2:].argmax())+2)
            scores.append(logits.clone())
        return data[len(ids):],torch.stack(scores).cpu()
    times={};sequences={};logits=[]
    for mode in ([True] if device=='cpu' else [True,False,'graph']):
        name='graph' if mode=='graph' else 'cached' if mode else 'full'
        periods=[]
        for _ in range(3 if device=='cuda' else 1):
            sync(device);t=time.perf_counter();out,values=decode(mode);sync(device);periods.append(time.perf_counter()-t)
        times[name]=periods;sequences[name]=out;logits.append(values)
    result=dict(model=c.digest(path),bytes=path.stat().st_size,prompt=len(ids),tokens=duration,seconds=times,
        packed=m.mapped_linear,device=device,outputs=sequences)
    if len(logits)==3:
        result.update(capture=capture,equal=sequences['cached']==sequences['full']==sequences['graph'],max_error=max(float((logits[j]-logits[1]).abs().max()) for j in (0,2)), graph_speedup=statistics.median(times['full'])/statistics.median(times['graph']),
            speedup=statistics.median(times['full'])/statistics.median(times['cached']))
    return result,logits[0]
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('file',type=c.Path);parser.add_argument('--compressed',nargs='*',type=c.Path)
    parser.add_argument('--report',type=c.Path,required=True);args=parser.parse_args()
    c.DATA.mkdir(exist_ok=True,parents=True);torch.set_num_threads(4)
    with jobs.global_lock(2):
        results={}
        if torch.cuda.is_available():
            from train2 import validate_free
            validate_free()
            results['cuda'],_=compare(args.file,'cuda')
            results['long'],_=compare(args.file,'cuda',repeat=33)
            for k in ('cuda','long'):print(k,results[k]['prompt'],results[k]['graph_speedup'],results[k]['equal'],results[k]['max_error'],flush=True)
        for path in args.compressed or []:
            key=path.stem
            a,t=compare(path,'cpu',8);b,r=compare(path,'cpu',8,False)
            results[key]=dict(mapped=a,expanded=b,equal=a['outputs']==b['outputs'],max_error=float((t-r).abs().max()))
            print(key,results[key],flush=True)
        c.atomic(args.report,results)

