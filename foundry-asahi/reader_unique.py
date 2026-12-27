"""Score whole development pairs when both sides are novel after Reader preprocessing."""
import collections
import core as c,reader_trial,reader_report as rr,practice_data

def compute():
    e=c.ROOT/'evidence'
    raw=c.read(e/'reader-raw.json')
    fitted=set(map(rr.representation,reader_trial.trainset(True)))
    summary={}
    for suite,rows in raw['inputs'].items():
        groups=collections.defaultdict(list)
        for i,r in enumerate(rows):
            if 'pair' in r:groups[str(r['pair'])].append(i)
        if not groups:continue
        assert all(len(ids)==2 for ids in groups.values())
        novel=[ids for ids in groups.values() if all(rr.representation(rows[i]) not in fitted for i in ids)]
        keep=sum(novel,[])
        scores={}
        for k,all_preds in raw['outputs'].items():
            pred=all_preds[suite]
            assert len(pred)==len(rows)
            scores[k]=practice_data.describe([rows[i] for i in keep],[dict(reply=pred[i][0],stop=pred[i][1]) for i in keep])
        summary[suite]=dict(rows=keep,pairs=len(novel),scores=scores)
        print(suite,len(novel),{k:x['pairs'] for k,x in scores.items() if k in ('sequence-632','linked-631','linked-632','linked-633')})
    return summary
if __name__=='__main__':
    path=c.ROOT/'evidence/reader-results.json'
    r=c.read(path);r['novel']=compute();c.atomic(path,r)
