"""Single implementation for CLI and desktop actions. Project-local, loopback only."""
from core import *
import core as c
import jobs,queue_runner as q,streams,sigma,intake,projects,public_report,vault,shutil,subprocess
import threading
gate=threading.Lock()
def gpu():
    if os.environ.get('FOUNDRY_DEVICE')=='cpu':return None
    try:
        info=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=7,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        name,driver,free,total,util=info.splitlines()[0].split(', ')
        return dict(name=name,driver=driver,free=int(free),total=int(total),util=int(util))
    except Exception:return None
def diagnosis(r):
    from collections import Counter
    if not r or not r['samples']:return None
    samples=r['samples'];a=Counter(x['reply'] for x in samples);b=Counter(x['expected'] for x in samples)
    value,count=a.most_common(1)[0]
    return dict(unique=len(a),guess=value,count=count,baseline=max(b.values()),collapsed=len(a)==1 and len(b)>1)
def status():
    reg=jobs.model_registry();queue=q.queue();active=q.busy();runs=[];orphaned=bool(queue and not active and not q.dispatching() and not (DATA/'HOLD').exists())
    for file in RUNS.glob('*/recipe.json'):
        d=file.parent
        if not (d/'status.json').is_file():continue
        s=read(d/'status.json');cfg=read(file)
        if not active and s['state'] in ('running','loading','evaluating','calibrating','exporting') :s['state']='interrupted'
        if d.name in queue and s['state'] in ('ready','paused','error'):s['state']='queued'
        summary={k:v for k,v in cfg['summary'].items() if k not in ('preview','example','alerts')}
        hist=s.get('history',[])
        for x in hist:x.pop('ids',None)
        if 'calibration' in s:s['calibration']=s['calibration'].get('chosen')
        runs.append(dict(id=d.name,status=s,summary=summary,steps=cfg['steps'],scope=cfg['scope'],created=cfg['created'],
            export=(d/'export.json').is_file(),report=(d/'after.json').exists(),arm=cfg.get('arm'),seed=cfg.get('seed'),
            parent_hash=cfg['parent_hash'],batch=cfg['batch'],lr=cfg['lr'],version=cfg.get('version',1)))
    runs.sort(key=lambda r:r['created'],reverse=True)
    scratch=read(DATA/'starter.json') if (DATA/'starter.json').is_file() else None
    return dict(orphaned=orphaned,starter=scratch,corpus=(streams.root()/'catalog.json').is_file(),runs=runs,queue=queue,hold=(DATA/'HOLD').exists(),busy=active,project=str(DATA),free=shutil.disk_usage(DATA).free,
        selected=reg['selected'],imports=reg['imports'],history=reg['history'][-8:],parent=scratch['sha256'] if scratch else ASSETS['models']['parent_v3']['sha256'],
        backup=read(DATA/'last-backup.json') if (DATA/'last-backup.json').is_file() else None)
def report(k):
    d=runpath(k)
    data={n:read(d/(n+'.json')) if (d/(n+'.json')).exists() else None for n in ('before','after','decision','export','calibration')}
    data['diagnosis']=diagnosis(data['after'])
    return data
def dispatch(keys):
    with gate:
        q.add(keys)
        if not (DATA/'HOLD').exists():q.spawn()
    return keys
def operation(a):
    op=a['op']
    if op in ('library_languages','library_add','library_default'):
        import conversation
        return conversation.manage(a)
    if op.startswith('chat_'):
        import chat_service
        return chat_service.action(a)
    if op.startswith('practice_'):
        import practice
        return practice.request(a)
    if op in ('writer','writerstats','writerexamples','clinic','batches','history','arena'):
        import workbench
        return workbench.request(a)
    if op=='ready':
        view='chat' if a.get('view')=='chat' else 'studio'
        caption=None
        if view=='chat':
            from window_title import chat_title
            caption=chat_title(ROOT)
        if os.getenv('FOUNDRY_SMOKE'):
            mark=Path(os.environ['FOUNDRY_SMOKE']).resolve()
            check(mark.parent==ROOT and re.fullmatch(r'smoke-[0-9]+\.ok',mark.name),'Invalid marker')
            atomic(mark,dict(rendered=True,project=str(DATA),view=view,caption=caption,runs=None if view=='chat' else len(status()['runs'])))
        return True
    if op=='starter':
        check(a.get('confirm') is True,'Confirm creation')
        subprocess.run([sys.executable,'-X','utf8',str(ROOT/'starter.py')],check=True,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return 'Sandbox created. Use New experiment to train a copy.'
    if op=='status':return status()
    if op=='gpu':return gpu()
    if op=='catalog':return streams.catalog()
    if op=='note':return note(a['name'],a['raw'])
    if op=='reference':return projects.ref_import(a)
    if op=='search':return search(a['q'])
    if op=='extract':
        return [dict(s,text=s['text'][:4000] if not s['private'] else 'Possible private content. Excluded.') for s in intake.extract(a)]
    if op=='reserve':return projects.add_hold(a)
    if op=='review':return projects.review_file(a)
    if op in ('prepare','preview'):
        pack,s=jobs.prepare(a,op=='prepare')
        return dict(s,estimate=jobs.estimate(a,s),release=pack.get('release'))
    if op=='train':
        check(a.get('confirm') is True,'Confirm training from the preview')
        keys=jobs.submit(a)
        return dispatch(keys)
    if op=='pausequeue':
        (DATA/'HOLD').touch();return True
    if op=='continue':
        (DATA/'HOLD').unlink(missing_ok=True)
        q.spawn();return True
    if op=='compare':return report(a['id'])
    if op=='sigma':
        report_data=public_report.report()
        spec=DATA/'specialists/report.json'
        report_data['specialist']=read(spec) if spec.exists() else None
        return report_data
    if op=='specialist':
        check(not q.busy(),'Please wait for the GPU worker to finish')
        subprocess.run([sys.executable,str(ROOT/'specialist.py')],check=True,cwd=ROOT,stdout=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return read(DATA/'specialists/report.json')
    if op=='scorechecks':return public_report.regression()
    if op=='register':return jobs.register(a['path'])
    if op=='inspect':return jobs.inspect_model(jobs.resolve_model(a.get('id','parent')))
    if op=='select':return jobs.select(a['id'],a.get('confirm') is True)
    if op=='backup':return vault.backup(a['folder'],a.get('models',False),a.get('states',True))
    if op=='restore':return vault.restore(a['path'],a['folder'])
    if op=='probe':
        check(a.get('prompt','').strip(),'Enter a prompt')
        data=dict(parent=a.get('base','parent'),other=a['id'],prompt=a['prompt'],limit=32)
        proc=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'inference.py')],input=json.dumps(data),text=True,
            capture_output=True,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        check(proc.returncode==0,proc.stderr[-550:]);return json.loads(proc.stdout)
    k=a['id'];d=runpath(k)
    if op=='recovery':
        import recovery
        check(not q.busy(),'Wait until training stops before inspecting snapshots')
        return recovery.examine(k)
    if op=='blind':
        from measure import blind
        return blind(d)
    if op=='archive':return str(jobs.resolve_model(k))
    if op=='pause':
        check(q.pending(k) in ('running','loading','calibrating'),'Run is no longer training')
        (d/'PAUSE').touch();return k
    if op=='dequeue':
        check(k in q.queue() and (q.queue()[0]!=k or (not q.busy() and not q.dispatching())),'Cannot remove live head')
        q.drop(k);return k
    if op=='resume':
        check(q.pending(k) not in ('complete','coincident'),'Finished')
        check(not q.busy(),'Worker is already running')
        def front(items):
            if k in items:items.remove(k)
            items.insert(0,k)
        q.edit(front);(d/'PAUSE').unlink(missing_ok=True);(DATA/'HOLD').unlink(missing_ok=True)
        q.spawn();return [k]
    raise ValueError('Unknown operation')

