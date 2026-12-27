"""Compare only matched runs. Keep confidence intervals paired by scenario."""
from core import *
import sigma
from collections import defaultdict, Counter
def report():
    groups=defaultdict(dict)
    for f in sorted(RUNS.glob('*/recipe.json')):
        r=read(f)
        if not r.get('arm') or not (f.parent/'after.json').exists():continue
        if read(f.parent/'status.json')['state']!='complete':continue
        key=(r['parent_hash'],r['dataset'],r['scope'],r['lr'],r['batch'],r['steps'],r['seed'],r['replay'],r['precision'],r.get('experiment'),r.get('length'),r.get('tokenizer'),
             json.dumps(r.get('replay_pins'),sort_keys=True),r.get('calibrate'))
        groups[key][r['arm']]=f.parent
    pairs=[];totals=defaultdict(list)
    for key,d in groups.items():
        if not {'uniform','adaptive'}<=d.keys():continue
        first=d['uniform']
        before=read(first/'before.json')
        summary={}
        for arm,folder in d.items():
            results=read(folder/'after.json')
            status=read(folder/'status.json')
            if status['state']!='complete' or read(folder/'before.json')!=before:continue
            s=results['sigma']
            summary[arm]=dict(id=folder.name,correct=results['correct'],total=len(results['samples']),pairs=s['pairs'],families=s['family'],bpb=results['bpb'],supported=s['supported'],hold=s['withhold'],unique=s['unique'],common=s['most_common'],sensitive=s['order_sensitive'],
               tokens=status['processed'],scored=status['scored'],throughput=status['throughput'],calibration=status['calibration']['chosen'],verdict=status['decision'])
        if not {'uniform','adaptive'}<=summary.keys():continue
        base=max(x['pairs']['rate'] for x in [before['sigma'],*before['shortcuts'].values()])
        a,b=summary['uniform'],summary['adaptive']
        diffs=[int(b['families'][k])-int(a['families'][k]) for k in a['families']]
        pairs.append(dict(seed=key[6],steps=key[5],budget='Matched optimizer updates, different token counts',arms=summary,
                          parent=key[0],dataset=key[1],strongest=base,adaptive_minus_uniform=sum(diffs)/len(diffs),interval=sigma.interval(diffs)))
        totals[key[:6]+key[7:]].append(summary)
    results=[]
    for key,rows in totals.items():
        for arm in ('uniform','adaptive','mixed'):
            found=[r[arm] for r in rows if arm in r]
            if not found:continue
            gains=sum(r['verdict']['delta']>=.05 for r in found)
            passed=sum(not r['verdict']['flags'] for r in found)
            results.append(dict(arm=arm,seeds=len(found),gains=gains,passed=passed,decision='review only' if len(found)>=3 and passed>=2 else 'keep parent',steps=key[5]))
    return dict(comparisons=pairs,summary=results)
def regression():
    """Synthetic scorer checks with precise answers and ordinary failure modes."""
    import sigma
    rows=[dict(r,expected=r['target'],reply=r['target']) for r in sigma.bank()['rows'] if r['split']=='dev']
    perfect=sigma.metrics(rows)
    constant=sigma.metrics([dict(r,reply='44') for r in rows])
    decline=sigma.metrics([dict(r,reply='Unknown') for r in rows])
    false_explanation=sigma.metrics([dict(r,reply=r['target']+' Because the sun is cold.') for r in rows])
    order=sigma.metrics([dict(r,reply=r['evidence'][0]) if r['change']=='order' else r for r in rows])
    assert perfect['pairs']['rate']==1 and constant['constant'] and constant['pairs']['rate']==0
    assert decline['false_abstentions']==66 and decline['withhold']['rate']==1
    assert false_explanation['exact']['rate']==0 and order['order_sensitive']==6
    return dict(perfect=perfect['pairs'],constant=constant['pairs'],false_abstentions=decline['false_abstentions'],unsupported_suffix=false_explanation['exact'],order_sensitive=order['order_sensitive'])
if __name__=='__main__':
    print(regression())
    print(report()['summary'])

