"""Read-only project and migration checks. does not start services, train or run a model."""
import os,hashlib,json,sqlite3,sys,csv,shutil
from pathlib import Path
import core as c,jobs,streams
def verify(full=False):
    base=c.ROOT; home=c.DATA
    result=dict(app=str(base),project=str(home),python=sys.executable)
    db=home/'foundry.sqlite'
    if db.is_file():
        with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as cx:
            result['sqlite']=cx.execute('pragma integrity_check').fetchone()[0]
        c.check(result['sqlite']=='ok','SQLite integrity check failed')
    result['queue_length']=len(c.read(home/'queue.json')) if (home/'queue.json').is_file() else 0
    result['selected']=jobs.model_registry()['selected']
    result['tokenizer']=c.digest(c.VOCAB)
    c.check(result['tokenizer']==c.ASSETS['tokenizer_sha256'],'Tokenizer mismatch')
    try:p=jobs.resolve_model(result['selected'])
    except (FileNotFoundError,ValueError) as e:
        if any(c.RUNS.glob('*/recipe.json')):raise
        result['model_warning']=str(e)
    else:
        result['model']={'path':str(p),**jobs.inspect_model(p)}
    result['runs']={};resolved={}
    for path in sorted(c.RUNS.glob('*/recipe.json')):
        cfg=c.read(path);root=path.parent
        h=cfg['parent_hash']
        if h not in resolved:resolved[h]=jobs.pinned_parent(cfg)
        else:c.check(c.digest(c.VOCAB)==cfg['tokenizer'],'Tokenizer mismatch')
        c.check(c.digest(root/'data.json')==cfg['dataset'],'Dataset mismatch '+root.name)
        state=c.read(root/'status.json')
        result['runs'][root.name]=dict(state=state['state'],step=state['step'],parent_path_changed=str(resolved[h])!=cfg['parent'])
        if full:
            for key in ('active','previous','export'):
                f=root/(key+'.json')
                if not f.exists():continue
                info=c.read(f);filename='candidate.reggie' if key=='export' else info['file']
                c.check(filename in ('candidate.reggie','state0.pt','state1.pt'),'Unknown snapshot')
                c.check(c.digest(root/filename)==info['sha256'],'Checkpoint mismatch '+root.name)
    result['resolved_parents']={k:str(v) for k,v in resolved.items()}
    corpus=streams.root()
    if (corpus/'catalog.json').is_file():
        cat=streams.catalog()
        result['corpus']=dict(path=str(corpus),train=cat['train']['tokens'],dev=cat['dev']['tokens'])
        if full:
            sums=corpus/'SHA256SUMS'
            c.check(c.digest(sums)==streams.SUMS,'Corpus manifest changed')
            lines=sums.read_text(encoding='utf8').splitlines()
            for line in lines:
                if not line:continue
                digest,name=line.split('  ',1)
                c.check(c.digest(corpus/name)==digest,'Corpus mismatch '+name)
            result['corpus']['verified_files']=len(lines)
    if full:
        for name,folder in [('Source',base),('Project',home)]:
            file=base.parent/('Foundry-'+name+'-SHA256.csv')
            if not file.exists() or base.name!='Foundry' or home!=base/'project':continue
            rows=list(csv.DictReader(file.open(encoding='utf-8-sig')))
            mismatches=[r['Path'] for r in rows if not (folder/r['Path']).is_file() or c.digest(folder/r['Path'])!=r['SHA256'].lower()]
            result[name+'Migration']=dict(verified=len(rows)-len(mismatches),changed_since_copy=mismatches)
    return result
if __name__=='__main__':print(json.dumps(verify('--full' in sys.argv),indent=2))
