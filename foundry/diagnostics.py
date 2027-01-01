"""Read-only Foundry checks. Full mode re-hashes external corpus, run snapshots and parents."""
import os,json,sqlite3,shutil,threading,time,sys,re
from pathlib import Path
import core as c
guard=threading.Lock()
def verify_release(root):
    source=root/'SHA256SUMS'
    seal=root/'installation.sha256'
    if seal.is_file():
        c.check(source.is_file(),'Installed application manifest missing')
        c.check(c.digest(source)==seal.read_text(encoding='ascii').strip(),'Installation manifest changed')
    if not source.exists():return None
    lines=source.read_text(encoding='utf8').splitlines()
    entries=set()
    for line in lines:
        want,rel=line.split('  ',1)
        path=(root/rel).resolve()
        c.check(re.fullmatch('[a-f0-9]{64}',want) and rel not in entries and root.resolve() in path.parents,'Invalid manifest entry')
        c.check(path.is_file() and c.digest(path)==want,'Missing or changed release file '+rel)
        entries.add(rel)
    c.check({'web/app.js','studio.py','reggie_runner.py','reader.py','writers/readers.json','writers/binding.json','engine/reggie_reader.dll'}<=entries,'Incomplete manifest')
    return len(entries)
def check(full=False):
    import reggie_runner as runner
    c.check(type(full)==bool,'Choose a check type.')
    c.check(guard.acquire(False),'A check is already running.')
    rows=[];start=time.monotonic()
    def step(label,fn):
        now=time.monotonic()
        try:
            text=fn()
            rows.append(dict(name=label,state='passed' if text is not None else 'skipped',
                detail=text if text is not None else 'Source tree has no release manifest'))
        except Exception as exc:
            rows.append(dict(name=label,state='failed',detail=str(exc)[:320]))
        rows[-1]['ms']=round((time.monotonic()-now)*1000)
    def files():
        result=verify_release(c.ROOT)
        return f'{result} files match the release manifest' if result else None
    def sqlite():
        path=c.DATA/'foundry.sqlite'
        c.check(path.is_file(),'No database yet. Open Foundry once.')
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=3)
        try:
            c.check(db.execute('pragma quick_check').fetchall()==[('ok',)],'Database integrity check failed.')
            table={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
            c.check({'sources','settings','notes','imports'}<=table,'Missing project tables')
            return 'SQLite integrity and required tables passed'
        finally:db.close()
    def bundles():
        bundle=runner.bundle()
        for key in bundle:runner.resolve(key)
        c.check('reader-631' in bundle and 'reader-7' in bundle and len(bundle)==16,'Missing or unexpected packaged writers.')
        return str(len(bundle))+' writer files verified'
    def smoke():
        import reader,writer
        r=writer.load_model(runner.resolve('reader-7'))
        a=reader.generate(r,[dict(evidence=['Inez recorded +41.700 mV.','Tariq recorded -28.40 mV.'],question='What did Inez record?')])[0]
        c.check(a['stop']=='eos' and a['reply']=='Inez recorded +41.700 mV.' and a['copied_lines']==[1],'Reader failed the known-answer check.')
        request=dict(model='reader-7',device='cpu',messages=[dict(role='user',content='Lyra has a Blue hat and a Purple ticket.\nWhich ticket belongs to Lyra?')])
        x=list(runner.Runner().stream(request))
        c.check(''.join(p.get('delta','') for p in x)=='Purple.' and x[-1]['done']['stop']=='eos','Two-field inference failed.')
        return 'Reader 7 verified a signed value and chose the second field using '+x[-1]['done'].get('engine','PyTorch')
    def device():
        import torch
        from fast_decode import native
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'
        return str(torch.__version__)+' / '+gpu+' / '+('packed CPU' if native() else 'portable CPU')
    def tokenizer():
        c.check(c.digest(c.VOCAB)==c.ASSETS['tokenizer_sha256'],'Changed tokenizer')
        sample='Reggie – 4.0 °C'
        c.check(c.TOK.decode(c.TOK.encode(sample))[0]==sample,'Tokenizer round-trip mismatch')
        return 'Vocabulary checksum and Unicode round trip passed'
    def disk():
        free=shutil.disk_usage(c.DATA).free/2**30
        c.check(free>.1,'Less than 100 MiB free for this project')
        return f'{free:.1f} GiB free on project drive'
    def fg4():
        import fg4_native as native
        items=native.catalog()
        c.check(len({m['id'] for m in items})==len(items),'Duplicate FG4 identifiers')
        idx=c.read(native.MODEL_DIR/'index.json')
        c.check(len(idx['models'])==len(items),'A preview file is missing')
        c.check(any(m['preferred'] for m in items),'No default preview selected')
        for item in items:
            ref=next(r for r in idx['models'] if r['sha256']==item['sha256'])
            path=native.MODEL_DIR/item['filename']
            proof=(native.MODEL_DIR.parent/'results'/ref['report']).resolve()
            c.check(proof.parent==native.MODEL_DIR.parent/'results' and proof.is_file() and
                    c.digest(proof)==ref['report_sha256'],'FG4 deployment evidence changed')
            header=runner.reggie.open_model(path)
            meta=native.validate(header,verify=full)
            c.check(meta['snapshot']==ref['snapshot'] and meta['precision']==ref['precision'] and
                    meta['step']==ref['step'],'FG4 does not match its registered generation')
            if full:native.resolve(item['id'])
        return str(len(items))+' FG4 preview(s) · '+('all tensors and file digests verified' if full else 'architecture and deployment report verified')
    def project():
        import audit,practice
        queue=c.DATA/'queue.json'
        c.check(not queue.is_file() or not c.read(queue),'Wait until the training queue is idle.')
        lessons=imports=reports=0
        for file in (c.DATA/'writer-runs').glob('lesson-*/status.json'):
            state=c.read(file)
            key=file.parent.name
            c.check(state['id']==key,'Writer ID mismatch')
            c.check(state['state'] not in practice.ACTIVE,'Wait for the writer lesson to finish.')
            if state['state'] in ('complete','report only'):
                c.check(c.digest(file.parent/'report.json')==state['report_sha256'],'Changed writer report '+key)
                reports+=1
                model=file.parent/'candidate.reggie'
                if model.exists():
                    c.check(c.digest(model)==state['sha256'],'Changed writer weights '+key)
                    lessons+=1
        for file in (c.DATA/'chat-models').glob('local-*.reggie'):
            runner.resolve(file.stem)
            imports+=1
        x=audit.verify(True)
        runs=len(x['runs']);files=x.get('corpus',{}).get('verified_files',0)
        return f'{runs} runs, {files} corpus files, {reports} lesson reports, {lessons} lesson models, {imports} imports, '+('no FG3 connected' if x.get('model_warning') else 'selected model verified')
    try:
        for name,fn in [('Application',files),('Local database',sqlite),('Tokenization',tokenizer),
            ('Bundled weights',bundles),('Inference',smoke),('Runtime',device),('Storage',disk)]:step(name,fn)
        if (runner.fg4_native.MODEL_DIR/'index.json').is_file():step('FG4 deployment',fg4)
        if full:step('Project and corpus',project)
        return dict(full=full,ok=not any(r['state']=='failed' for r in rows),rows=rows,seconds=round(time.monotonic()-start,2))
    finally:guard.release()
if __name__=='__main__':
    r=check('--full' in sys.argv);print(json.dumps(r,indent=2));sys.exit(0 if r['ok'] else 1)
