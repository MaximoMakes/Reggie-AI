"""Project services shared by desktop, CLI and automation."""
from core import *
import core as c
import intake,streams,sigma
from collections import Counter
import shutil,subprocess,math
from filelock import FileLock, Timeout

@contextlib.contextmanager
def global_lock(wait=0):
    # A project may be open from two separate installations.
    sibling=ROOT.parent/'FG4'/'work'
    training=FileLock(str(sibling/'train.lock'),timeout=wait) if sibling.is_dir() else contextlib.nullcontext()
    with FileLock(str(ROOT/'gpu.lock'),timeout=wait),FileLock(str(DATA/'gpu.lock'),timeout=wait),training:
        yield
def model_registry():
    p=DATA/'registry.json'
    if p.exists():return read(p)
    return dict(selected='parent',imports={},history=[])
def inspect_model(path):
    import reggie as rt
    r=rt.open_model(path);cfg=rt.contract(r.metadata)
    check(cfg['architecture']=='FG3' and r.tokenizer==read(VOCAB),'Unsupported architecture or tokenizer')
    rt.check_fg3(cfg,r.index)
    return dict(contract=cfg,parameters=sum(rt.math.prod(e['shape']) for e in r.index.values()),step=r.metadata.get('step'),
                format=3 if isinstance(r,rt.Reader) else 2,tokenizer=digest(VOCAB),sha256=digest(path),
                bytes=path.stat().st_size,types=dict(Counter(e['codec'] for e in r.index.values())),exact_resume=False)
def register(src):
    import reggie as rt
    path=Path(src).resolve()
    check(path.is_file() and path.suffix.lower()=='.reggie','Choose a .reggie file')
    info=inspect_model(path)
    check(not any(k.startswith('q') for k in info['types']),'Use a native-precision training parent')
    rt.open_model(path).verify()
    key='import-'+info['sha256'][:16]
    folder=DATA/'models';folder.mkdir(exist_ok=True)
    dst=folder/(key+'.reggie')
    if not dst.exists():
        check(shutil.disk_usage(folder).free>path.stat().st_size+512*1048576,'Insufficient space')
        with path.open('rb') as inp:rt.atomic(dst,lambda f:shutil.copyfileobj(inp,f))
    check(digest(dst)==info['sha256'],'Import mismatch')
    with FileLock(str(DATA/'registry.lock')):
        reg=model_registry();reg['imports'][key]=info;atomic(DATA/'registry.json',reg)
    return key
def resolve_model(key):
    if key in ('parent',None):return parent()
    if key=='previous':
        x=ASSETS['models']['previous_v2'];p=Path(x['path']);check(digest(p)==x['sha256'],'24M hash');return p
    if key in model_registry()['imports']:
        p=DATA/'models'/(key+'.reggie')
        info=model_registry()['imports'][key]
    else:
        d=runpath(key)
        info=read(d/'export.json');p=d/'candidate.reggie'
        check(info['verified'],'Not verified')
    check(digest(p)==info['sha256'],'Changed model file')
    return p

def select(key,confirm=False):
    with FileLock(str(DATA/'registry.lock')):
        reg=model_registry();old=reg['selected']
        if key=='rollback':key=reg['history'][-1]['from'] if reg['history'] else 'parent'
        path=resolve_model(key)
        check(confirm or key=='parent','Explicit confirmation required')
        if old!=key:
            reg['history'].append(dict(at=time.time(),**{'from':old,'to':key},sha256=digest(path)))
            reg['selected']=key;atomic(DATA/'registry.json',reg)
    return reg

def prepare(cfg,commit=False):
    kind=cfg['kind'];limit=int(cfg.get('length',256))
    check(32<=limit<=1024,'context out of range')
    if kind=='sigma':pack=sigma.bank()
    elif kind=='lesson':pack=c.prepare('lesson','',limit)
    elif kind=='corpus':
        mix=streams.Mixer(cfg['mix'],limit,verify=commit)
        pack=dict(kind=kind,rows=[],dropped={},pins=mix.pins,mix=cfg['mix'],windows=mix.summary())
    else:
        import projects
        pack=intake.prepare(cfg)
        projects.reserve(cfg,False)
        if commit:
            check(not pack['held'],'Import held-out sources separately in the hold area')
            check(any(r['split']=='train' for r in pack['rows']),'No eligible rows')
            pack['release']=intake.freeze(cfg,pack)
            projects.reserve(cfg,True)
    rows=pack['rows']
    if kind=='corpus':
        preview=mix.sample(random.Random(631),16)
        s=summary(dict(pack,rows=preview))
        s.update(train=sum(v['windows'] for v in pack['windows'].values()),windows=pack['windows'],estimate=True,preview_count=len(preview))
    else:
        preview=[r for r in rows if r['split']=='train']
        s=summary(pack)
        s.update(alerts=pack.get('alerts',[]),feedback=sum(r['split']=='feedback' for r in rows),groups=len({r['group'] for r in rows}))
    example=random.Random(int(cfg.get('sample',0))).choice(preview) if preview else None
    if example:
        ids=example['ids'];start=example['start']
        s['preview']=dict(ids=ids,start=start,context=TOK.decode(ids[:start])[0],target=TOK.decode(ids[start:])[0],
                          citations=example.get('support_lines',[]),group=example.get('group'),padding=limit-len(ids))
    return pack,s
def estimate(cfg,s,meta=None):
    n=int(cfg.get('steps',24));batch=int(cfg.get('batch',4))
    scope=cfg.get('scope','projection')
    if meta is None:
        try:meta=inspect_model(resolve_model(cfg.get('model') or model_registry()['selected']))
        except (OSError,ValueError):meta=None
    width=meta['contract']['width'] if meta else 1024
    params=meta['parameters'] if meta else 204687360
    size={'projection':4*width*width+3*width,'block':12*width*width+15*width,'full':params}[scope]
    check(1<=n<=1000000 and int(cfg.get('interval',8))>=1,'Use positive updates and save interval')
    avg=s['processed']/max(1,s.get('preview_count',s['train']))
    total=int(n*avg*batch)
    # Two recovery slots plus transient write, FP32 export ceiling and free margin.
    reserve=params*4+8388608 if cfg.get('export',True) else 0
    clones=((3 if cfg.get('mixed') else 2)*(3 if cfg.get('replicate') else 1)) if cfg['kind']=='sigma' else 1
    space=size*12*(2*clones+1)+reserve*clones+300000000
    candidates=[]
    for f in RUNS.glob('*/status.json'):
        r=read(f)
        if not r.get('calibration') or r.get('state')!='complete':continue
        recipe=read(f.parent/'recipe.json')
        if recipe.get('scope')==scope and recipe['summary']['kind']==cfg['kind'] and recipe['batch']==batch and recipe.get('length')==int(cfg.get('length',256)):
            candidates.append(r)
    eta=None
    if candidates:
        prev=max(candidates,key=lambda r:r.get('step',0))
        eta=round(total/max(1,prev['throughput'])+prev.get('last_save',0)*math.ceil(n/int(cfg.get('interval',8))),1)
    return dict(trainable=size,parameters=params,copies=clones,tokens=total,repeats=round(n*batch/max(1,s['train']),4),free=shutil.disk_usage(DATA).free,required=space,seconds=eta)
def create_job(req,name=None,arm=None,pack_summary=None):
    p=resolve_model(req.get('model') or model_registry()['selected'])
    meta=inspect_model(p)
    pack,s=pack_summary or prepare(req,True)
    check(s['train']>0,'No eligible training rows')
    steps=int(req.get('steps',24));batch=int(req.get('batch',4));scope=req.get('scope','projection')
    length=int(req.get('length',256));lr=float(req.get('lr',0.0001))
    check(1<=steps<=1000000 and batch in (2,4,8,16,32) and scope in ('block','projection','full'),'Invalid training budget')
    check(1e-7<=lr<=.005 and 1<=int(req.get('interval',8))<=10000,'Invalid learning rate or save interval')
    check(steps<=1000 or req.get('long') is True,'Opt in to long training')
    check(length<=meta['contract']['context'] and all(len(r['ids'])<=length for r in pack['rows']),'Raise context for this lesson')
    check(arm in (None,'adaptive','uniform','mixed'),'Schedule')
    plan=estimate(req,s,meta)
    check(plan['required']<plan['free'],'Insufficient free disk for staged snapshots')
    check(req.get('precision','auto') in ('auto','fp32','bf16'),'Invalid precision')
    key=name or time.strftime('%Y%m%d-%H%M%S-')+(arm or req['kind'])+'-'+uuid.uuid4().hex[:5]
    d=runpath(key);d.mkdir()
    atomic(d/'data.json',pack)
    cfg=dict(version=2,id=key,experiment=req.get('_comparison'),parent=str(p),parent_hash=meta['sha256'],parent_step=meta['step'],
            tokenizer=digest(VOCAB),dataset=digest(d/'data.json'),created=time.time(),steps=steps,scope=scope,
            seed=int(req.get('seed',631)),batch=batch,lr=lr,length=length,interval=int(req.get('interval',8)),
            arm=arm,summary=s,estimate=plan,export=req.get('export',True),policy=sigma.POLICY,
            replay=bool(req.get('replay',False)),decision='Explicit selection only. Stop on nonfinite loss or failed verification.',
            metric='whole pairs on dev' if arm else 'held-out response accuracy and loss',
            budget='optimizer updates',precision=req.get('precision','auto'),calibrate=req.get('calibrate',True))
    if cfg['replay']:cfg['replay_pins']=streams.Mixer({'legacy/english':1,'legacy/stories':1},length,True).pins
    atomic(d/'recipe.json',cfg)
    atomic(d/'status.json',dict(state='ready',step=0))
    return key
def submit(req):
    check(req.get('kind') in ('lesson','pairs','prose','sigma','corpus'),'Invalid recipe')
    if req['kind']!='sigma':return [create_job(req)]
    cfg=dict(req)
    if 'replay' not in req:cfg['replay']=(streams.root()/'catalog.json').is_file()
    check(int(cfg.get('batch',4))>=4,'Sigma needs a batch of at least four')
    cfg['_comparison']=uuid.uuid4().hex
    shared=prepare(cfg,True)
    arms=['uniform','adaptive']
    if cfg.get('mixed'):arms.append('mixed')
    seeds=range(int(cfg.get('seed',631)),int(cfg.get('seed',631))+(3 if req.get('replicate') else 1))
    return [create_job(dict(cfg,seed=seed),arm=arm,pack_summary=shared) for seed in seeds for arm in arms]
def pinned_parent(cfg):
    """Locate immutable weights by digest. Never rewrite a signed recipe or trust a stale path."""
    h=cfg['parent_hash']
    choices=[DATA/'parents/original.reggie',DATA/'parents'/(h+'.reggie')]
    if os.getenv('FOUNDRY_PARENT'):choices.append(Path(os.environ['FOUNDRY_PARENT']))
    choices.extend(Path(x['path']) for x in ASSETS['models'].values() if x['sha256']==h)
    choices.extend(DATA/'models'/(k+'.reggie') for k,v in model_registry()['imports'].items() if v['sha256']==h)
    choices.extend(f.parent/'candidate.reggie' for f in RUNS.glob('*/export.json') if read(f).get('sha256')==h)
    old=Path(cfg['parent'])
    if old.is_absolute():choices.append(old)
    for p in dict.fromkeys(choices):
        if p.is_file() and digest(p)==h:return p
    raise ValueError('No matching parent. Restore or import weights with SHA-256 '+h)
def verify_inputs(d):
    cfg=read(d/'recipe.json')
    check(digest(d/'data.json')==cfg['dataset'] and digest(VOCAB)==cfg['tokenizer'],'Changed data or tokenizer')
    path=pinned_parent(cfg)
    data=read(d/'data.json')
    if data.get('release'):
        release=DATA/'releases'/data['release']
        manifest=read(release/'manifest.json')
        check(intake.stable(manifest['pack'])==data['release'],'Changed data release')
        for entry in data['sources']:check(digest(release/(entry['sha256']+'.source'))==entry['sha256'],'Changed source')
    return cfg,path,data


