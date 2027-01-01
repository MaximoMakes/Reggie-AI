"""Reggie Runner 1.5. Local .reggie inspection, conversion, inference and serving."""
import argparse,codecs,collections,contextlib,gc,json,math,os,re,shutil,sys,threading,time
from pathlib import Path
import core as c,jobs,reggie,fg4_native
from core import check
from filelock import Timeout
KNOWN=('FoundryWriter3','FoundryWriter4','FoundryWriter5','FoundryWriter6','FoundryWriter7')
HOME=c.ROOT/'writers'

def bundle():
    out={k:v['sha256'] for k,v in c.read(HOME/'results.json')['results'].items()}
    out.update({x['id']:x['sha256'] for x in c.read(HOME/'editions.json')})
    out.update(c.read(HOME/'series.json'))
    out.update(c.read(HOME/'readers.json'))
    out.update(c.read(HOME/'binding.json'))
    return out

def available():
    import practice
    models=fg4_native.catalog()
    for k,h in bundle().items():
        style,seed=k.split('-')
        title=dict(reader='Reader',sequence='Sequence',revision='Revision',token='Token',context='Context')[style]
        models.append(dict(id=k,name=title+' '+seed,kind='writer',source='included',sha256=h,reader=style=='reader',compact=k=='reader-7',bytes=(HOME/(k+'.reggie')).stat().st_size if (HOME/(k+'.reggie')).is_file() else 0))
    for x in practice.history():
        if x['state']=='complete':
            models.append(dict(id=x['id'],name='Lesson '+x['id'][-7:],kind='writer',source='trained',sha256=x['sha256'],reader=x['plan']['source'].startswith('reader-'),compact=x['plan']['source']=='reader-7'))
    def add(k,kind,label,source):
        models.append(dict(id=k,name=label,kind=kind,source=source))
    starter=(c.DATA/'starter.json').is_file()
    if starter or (c.DATA/'parents/original.reggie').exists() or any(Path(os.environ.get('FOUNDRY_PARENT',c.ASSETS['models'][k]['path'])).is_file() for k in ('parent_v2','parent_v3')):
        add('parent','FG3','Untrained sandbox' if starter else 'FG3.2 · 25M','project')
    prev=c.ASSETS['models'].get('previous_v2')
    if prev and Path(prev['path']).is_file():add('previous','FG3','FG3.2 · 24M','project')
    for k in jobs.model_registry()['imports']:
        if (c.DATA/'models'/(k+'.reggie')).is_file():add(k,'FG3',k,'import')
    for file in c.RUNS.glob('*/export.json'):
        if (file.parent/'candidate.reggie').is_file():add(file.parent.name,'FG3',file.parent.name,'trained')
    for file in (c.DATA/'chat-models').glob('local-*.json'):
        if not file.with_suffix('.reggie').is_file():continue
        meta=c.read(file);add(file.stem,meta['kind'],meta['name'],'import')
        models[-1]['compact']=meta.get('architecture')=='FoundryWriter7'
        models[-1]['reader']=meta.get('architecture') in ('FoundryWriter6','FoundryWriter7')
    return models

def resolve(key,allow_path=False):
    if allow_path and isinstance(key,(str,Path)) and str(key).lower().endswith('.reggie'):
        path=Path(key).expanduser().resolve()
        check(path.is_file(),'Choose an existing .reggie file')
        return path
    check(isinstance(key,str) and re.fullmatch('[a-zA-Z0-9_-]{1,80}',key),'Invalid model name')
    if key.startswith('fg4-'):return fg4_native.resolve(key)
    files=bundle()
    if key in files:
        path=HOME/(key+'.reggie')
        check(c.digest(path)==files[key],'Bundled model changed')
        return path
    if key.startswith('lesson-'):
        import practice
        return practice.candidate(key)[0]
    if key.startswith('local-'):
        path=c.DATA/'chat-models'/(key+'.reggie')
        check(c.digest(path)==c.read(path.with_suffix('.json'))['sha256'],'Imported model changed')
        return path
    return jobs.resolve_model(key)

def inspect(path,verify=True):
    path=Path(path);r=reggie.open_model(path)
    arch=r.metadata.get('model')
    if arch=='FG4':
        fg4_native.validate(r,verify)
    elif arch=='FG3':
        cfg=reggie.contract(r.metadata);reggie.check_fg3(cfg,r.index)
        check(cfg['context']<=8192 and r.tokenizer==c.read(c.VOCAB),'Unsupported FG3 context or tokenizer')
        if verify:r.verify()
    else:
        check(arch in KNOWN and isinstance(r,reggie.Reader),'Supported architectures are FG4, the FG4 family, FG3 and Writer 3 through 7')
        check(path.stat().st_size<=4*1024**2,'Invalid writer size')
        if verify:
            import reader_cpu
            if arch in reader_cpu.ARCH:reader_cpu.Engine(r)
            else:
                import writer
                writer.load_model(path)
    return dict(name=path.name,kind=arch if arch in ('FG3','FG4') else 'writer',architecture=r.metadata['variant'] if arch=='FG4' else arch,
        precision=r.metadata.get('precision'),snapshot=r.metadata.get('snapshot'),
        version=3 if isinstance(r,reggie.Reader) else 2,parameters=sum(math.prod(t['shape']) for t in r.index.values()),
        bytes=path.stat().st_size,sha256=c.digest(path),types=dict(collections.Counter(t['codec'] for t in r.index.values())),
        step=r.metadata.get('step'),context=r.metadata.get('context',160),verified=verify,
        tier=r.metadata.get('tier') if arch=='FG4' else None,
        chat_context=r.metadata.get('chat_context','direct') if arch=='FG4' else None)

def register(filename,language_only=False,existing=()):
    import tempfile
    check(isinstance(filename,str) and not filename.startswith(('\\\\','//')),'Use a local file')
    filename=filename.strip().strip('"')
    check(not filename.startswith(('\\\\','//')),'Use a local file')
    src=Path(filename).expanduser()
    check(src.is_absolute() and src.is_file() and src.suffix.lower()=='.reggie','Enter the full local path of a .reggie file')
    folder=c.DATA/'chat-models';folder.mkdir(exist_ok=True)
    size=src.stat().st_size
    check(size<=2400*1024**2 and shutil.disk_usage(folder).free>=size+100*1024**2,'Check file size and space for a local copy')
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target=Path(tmp)/src.name
        shutil.copyfile(src,target);meta=inspect(target)
        check(not language_only or meta['kind'] in ('FG3','FG4'),'Use Model lab for Reader and Writer files.')
        if meta['sha256'] in existing:return dict(id=existing[meta['sha256']],**meta)
        key='local-'+meta['sha256'][:24]
        out=folder/(key+'.reggie')
        if not out.exists():target.rename(out)
        check(c.digest(out)==meta['sha256'],'Local file conflict')
        c.atomic(out.with_suffix('.json'),meta)
    return dict(id=key,**meta)

def validate(a):
    msgs=a.get('messages')
    check(isinstance(msgs,list) and 1<=len(msgs)<=100 and all(isinstance(m,dict) and m.get('role') in ('system','user','assistant') and
        isinstance(m.get('content'),str) and len(m['content'])<=16000 for m in msgs),'Use up to 100 text messages')
    check(msgs[-1]['role']=='user' and msgs[-1]['content'].strip(),'End with a user question')
    check(sum(len(m['content']) for m in msgs)<=64000,'Start another conversation to reduce history')
    for k,d,lo,hi in [('max_tokens',96,1,512),('seed',631,0,2147483647),('top_k',40,1,2046)]:
        v=a.get(k,d);check(type(v)==int and lo<=v<=hi,'Invalid '+k)
    temp=a.get('temperature',0)
    check(type(temp) in (int,float) and 0<=temp<=2,'Temperature must be between 0 and 2')
    check(a.get('device','auto') in ('auto','cpu','cuda'),'Choose CPU, CUDA or auto')
    check(not a.get('tools') and a.get('n',1)==1,'Use one text response without tool calls')
    return msgs

def fields(msgs):
    """The final non-empty line asks a question. Explicit new notes replace older notes."""
    evidence=[];q=''
    for m in msgs:
        lines=[s.strip() for s in m['content'].splitlines() if s.strip()]
        if m['role']=='system' and lines:evidence=lines
        if m['role']!='user' or not lines:continue
        q=lines[-1]
        if len(lines)>1:evidence=lines[:-1]
    check(evidence,'Attach one or more notes and put the question on the last line.')
    return evidence,q

def prefix(msgs,capacity):
    # Include the newest whole turns that fit. Never silently trim the current question.
    roles={'user':'User','assistant':'Reggie','system':'System'}
    def form(ms):return c.TOK.encode('\n'.join(roles[x['role']]+': '+x['content'] for x in ms)+'\nReggie:',True,False)
    active=[msgs[-1]];tokens=form(active)
    check(len(tokens)<=capacity,'This message is too long for the selected model. Try sending a shorter part.')
    i=len(msgs)-2
    while i>=0:
        j=i-1 if i and msgs[i]['role']=='assistant' and msgs[i-1]['role']=='user' else i
        trial=msgs[j:i+1]+active
        if sum(len(x['content']) for x in trial)>capacity*64:break
        got=form(trial)
        if len(got)>capacity:break
        active=trial;tokens=got;i=j-1
    return tokens,len(msgs)-len(active)

def _writer(m,msgs,limit,meta,stop):
    lines,q=fields(msgs)
    if hasattr(m,'stream'):
        yield from m.stream(lines,q,limit,meta,stop)
        return
    import writer as w,torch
    if m.revised in (6,7):
        import reader
        sample=reader.encode(dict(evidence=lines,question=q),compact=m.compact)
        x,l,f,b,p,_=reader.pack([sample],'cpu')
        meta.update(prompt_tokens=len(sample['ids']),network='reader',revision=m.revised,evidence_lines=len(lines),copied_lines=[],linked=m.linked)
        with torch.inference_mode():
            ctx=m.context(x,l,f,b);out=[];last=''
            for _ in range(min(limit,12)):
                if stop.is_set():meta['stop']='cancelled';break
                pred,ctx=m.decode(ctx,p)
                i=int(pred[0,-1].argmax())
                t=w.WORDS[i] if i<reader.G else sample['words'][i-reader.G]
                meta['completion_tokens']+=1
                if t=='<end>':meta['stop']='eos';break
                if i>=reader.G:
                    line=sample['origin'][sample['lines'][i-reader.G]]
                    if line not in meta['copied_lines']:meta['copied_lines'].append(line)
                out.append(t);now=w.unpack(out)
                yield now[len(last):];last=now
                p=torch.tensor([[reader.token_id(t)]])
        meta['copied_lines'].sort()
        if not out or out[0]=='Unknown':meta['warning']='No single answer selected. Check missing information, conflicting records or undefined terms.'
        return
    words=[t.lower() for line in lines for t in w.tokens(line,True)]
    decisions=[t for t in words if t in w.VERBS]
    if m.original is not None:
        meta['network']='revision' if decisions else 'original'
        if not decisions:m=m.original
    meta['decisions']=decisions
    if set(words)&{'never','not','no'}:meta['warning']='Check the negation against your source.'
    row=w.encode(dict(evidence=lines,question=q),True,m.revised,m.phrases)
    x,f,p,_=w.batch([row],'cpu');ids=row[2];out=[];last=''
    meta.update(prompt_tokens=len(row[0]),evidence_lines=len(lines),network=meta.get('network','single'))
    with torch.inference_mode():
        for _ in range(min(limit,12)):
            if stop.is_set():meta['stop']='cancelled';break
            idx=int(m(x,f,p)[0,-1].argmax());t=ids[idx]
            meta['completion_tokens']+=1
            if t=='<end>':meta['stop']='eos';break
            out.append(t);now=w.unpack(out)
            yield now[len(last):];last=now
            p=torch.cat((p,torch.tensor([[w.index(t,m.revised)]])),1)

def _fg3(engine,msgs,a,meta,stop):
    import torch
    from fast_decode import KV,Replay
    m=engine.net;limit=a.get('max_tokens',96);temp=a.get('temperature',0)
    ids,dropped=prefix(msgs,m.wpe.num_embeddings-limit+1)
    meta.update(prompt_tokens=len(ids),dropped_messages=dropped,packed_projections=m.mapped_linear)
    if dropped:meta['warning']=f'Context omitted {dropped} older messages.'
    rng=torch.Generator(device=engine.device).manual_seed(a.get('seed',631))
    decoder=codecs.getincrementaldecoder('utf-8')('replace')
    with torch.inference_mode():
        if engine.device=='cuda' and engine.graph is None and os.getenv('REGGIE_EAGER')!='1':
            # Capture once per model. Eager decoding is available on unsupported backends.
            try:engine.graph=Replay(m)
            except RuntimeError:engine.graph=False
        if engine.graph:
            meta['backend']='cuda-graph';logits=engine.graph.reset(ids)
        else:
            kv=KV(m,len(ids)+limit-1)
            logits=kv.advance(ids)
        for i in range(limit):
            if stop.is_set():meta['stop']='cancelled';break
            if temp:
                v,ix=logits[2:].topk(a.get('top_k',40))
                j=int(ix[torch.multinomial((v/temp).softmax(0),1,generator=rng)].item())+2
            else:j=int(logits[2:].argmax())+2
            meta['completion_tokens']+=1
            if j==2:meta['stop']='eos';break
            chunk=decoder.decode(c.TOK.token_bytes(j))
            if chunk:yield chunk
            if i+1<limit:logits=engine.graph.step(j) if engine.graph else kv.advance([j])
        last=decoder.decode(b'',final=True)
        if last:yield last


class Runner:
    """A single resident model. No conversation state is shared between requests."""
    def __init__(self):
        self.lock=threading.Lock()
        self.net=self.graph=self.key=None
        self.device='cpu';self.last=0;self.digest=None;self.writer=False;self.fg4=False
    def release(self):
        if not self.lock.acquire(False):return False
        try:self.clear();return True
        finally:self.lock.release()
    def clear(self):
        self.graph=self.key=self.net=self.digest=None
        if self.device=='cuda':
            import torch
            gc.collect();torch.cuda.empty_cache()
        self.device='cpu'
    def _prime(self,name,path,pin):
        """Called under lock. Swap only after the actual mapped bytes and the network validate."""
        import hashlib,torch
        from fast_decode import load
        key=(name,'cpu',str(path))
        if self.key==key and self.digest==pin and not self.writer:return True
        torch.set_num_threads(4)
        r=reggie.open_model(path)
        check(hashlib.sha256(r._map).hexdigest()==pin,'The model changed while loading. Refresh the model list.')
        kind=r.metadata.get('model')
        check(kind in ('FG3','FG4') and r.tokenizer==c.read(c.VOCAB),'Select a supported language model.')
        net=fg4_native.load(r,'cpu',default_kernel='packed') if kind=='FG4' else load(r,'cpu')
        self.clear()
        self.writer=False
        self.fg4=kind=='FG4'
        self.net=net
        self.key=key
        self.digest=pin
        return False
    def prime(self,name,path,pin):
        check(self.lock.acquire(False),'A reply is in progress. Please try again when it finishes.')
        try:
            cached=self._prime(name,path,pin)
            self.last=time.monotonic()
            return dict(id=name,sha256=self.digest,cached=cached)
        finally:self.lock.release()
    def stream(self,a,stop=None,file=None,pin=None):
        msgs=validate(a);stop=stop or threading.Event()
        name=a.get('model','reader-7')
        check(isinstance(name,str),'Choose a model')
        check(self.lock.acquire(False),'Runner busy. Wait for the current generation.')
        begin=time.perf_counter();first=None
        try:
            want=a.get('device','auto')
            if want=='auto':want=os.getenv('FOUNDRY_DEVICE','auto')
            if want=='auto' and fg4_native.occupied():want='cpu'
            requested=(name,want,str(file or ''))
            hit=self.key==requested
            reused=hit
            if pin is not None:
                check(want=='cpu' and file is not None,'Select a local language model.')
                reused=self._prime(name,file,pin)
                hit=True
            if not hit:
                self.clear()
                path=file if file is not None else resolve(name)
                r=reggie.open_model(path)
                self.writer=r.metadata.get('model') in KNOWN
                self.fg4=r.metadata.get('model')=='FG4'
                if not self.writer:
                    import torch
                    torch.set_num_threads(4)
                    check((self.fg4 or r.metadata.get('model')=='FG3') and r.tokenizer==c.read(c.VOCAB),'Unsupported architecture or tokenizer')
                    check(want!='cuda' or torch.cuda.is_available(),'CUDA unavailable. Select CPU.')
                    self.device='cuda' if want!='cpu' and torch.cuda.is_available() else 'cpu'
            resource=jobs.global_lock(0) if self.device=='cuda' else contextlib.nullcontext()
            with resource, contextlib.ExitStack() as cleanup:
                # Release VRAM before returning the shared training lock, including on disconnect.
                if self.device=='cuda' and fg4_native.FG4_WORK.is_dir():cleanup.callback(self.clear)
                if not hit:
                    if self.writer:
                        import reader_cpu
                        check(path.stat().st_size<=4*1024**2,'Unexpected writer size')
                        import reader_kernel
                        if (r.metadata.get('model') in reader_cpu.ARCH and os.getenv('REGGIE_READER_ENGINE','auto')!='torch'
                                and os.getenv('REGGIE_PORTABLE')!='1' and reader_kernel.load()):
                            self.net=reader_cpu.Engine(r)
                        else:
                            import writer,torch
                            torch.set_num_threads(4)
                            self.net=writer.load_model(path)
                    else:
                        from fast_decode import load
                        if self.device=='cuda':
                            from train2 import validate_free
                            validate_free()
                        self.net=fg4_native.load(r,self.device) if self.fg4 else load(r,self.device)
                    self.digest=c.digest(path);self.key=requested
                    if name.startswith('fg4-') and file is None:
                        if name!='fg4-'+self.digest[:24]:
                            self.clear();raise ValueError('Model changed while loading')
                meta=dict(model=name,backend=self.device,kind='writer' if self.writer else ('FG4' if self.fg4 else 'FG3'),sha256=self.digest,
                          cache_hit=reused,stop='length',completion_tokens=0,prompt_tokens=0)
                start=time.perf_counter()
                if self.fg4:source=fg4_native.stream(self,msgs,a,meta,stop,prefix,conversation=pin is not None)
                elif self.writer:source=_writer(self.net,msgs,a.get('max_tokens',96),meta,stop)
                else:source=_fg3(self,msgs,a,meta,stop)
                try:
                    for chunk in source:
                        if first is None:first=time.perf_counter()
                        yield dict(delta=chunk)
                finally:source.close()
                end=time.perf_counter()
                meta.update(load_ms=round((start-begin)*1000,2),first_ms=round(((first or end)-begin)*1000,2),
                            elapsed_ms=round((end-begin)*1000,2),
                            tokens_per_second=round(meta['completion_tokens']/max(1e-6,end-start),2))
                yield dict(done=meta)
        except Timeout:raise ValueError('Training is active. Choose CPU or wait for it to finish.')
        finally:
            self.last=time.monotonic();self.lock.release()

ENGINE=Runner()

def idle_release():
    while True:
        time.sleep(20)
        if ENGINE.device=='cuda' and ENGINE.last and time.monotonic()-ENGINE.last>120:ENGINE.release()

def cli():
    ap=argparse.ArgumentParser(prog='reggie',description='Local ReggieTensor inference. Use a .reggie path or a model ID.')
    ap.add_argument('--project',type=Path,help='Foundry project folder')
    sub=ap.add_subparsers(dest='action',required=True)
    sub.add_parser('list')
    health=sub.add_parser('check')
    health.add_argument('--full',action='store_true')
    for operation in ['run','bench','inspect','quantize','serve']:
        arg=sub.add_parser(operation)
        arg.add_argument('model',help='model ID or full .reggie path')
        if operation=='quantize':
            arg.add_argument('out',type=Path)
            arg.add_argument('--mode',choices=['q4g32','q8g32','adaptive','hybrid4','native'],default='q4g32')
        if operation in ('run','serve','bench'):arg.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
        if operation=='serve':
            arg.add_argument('--port',type=int,default=8181);arg.add_argument('--alias',default='reggie')
        if operation in ('run','bench'):
            arg.add_argument('-p','--prompt')
            arg.add_argument('-n','--max-tokens',type=int,default=96)
            arg.add_argument('--temperature',type=float,default=0.0)
            arg.add_argument('--top-k',type=int,default=40)
            arg.add_argument('--seed',type=int,default=631)
            arg.add_argument('--notes',type=Path)
            if operation=='run':
                arg.add_argument('--json',action='store_true');arg.add_argument('--interactive',action='store_true')
    opts=ap.parse_args()
    if opts.project is not None:
        # core resolves project locations on process startup.
        import subprocess
        check(sys.argv[1]=='--project','Put --project before the command')
        sys.exit(subprocess.call([sys.executable,'-B','-X','utf8',__file__,*sys.argv[3:]],env=dict(os.environ,FOUNDRY_HOME=str(opts.project.resolve()))))
    if opts.action=='check':
        import diagnostics
        report=diagnostics.check(opts.full)
        print(json.dumps(report,indent=2));sys.exit(0 if report['ok'] else 1)
    if opts.action=='list':
        print(json.dumps(available(),ensure_ascii=False,indent=2));return
    path=resolve(opts.model,True)
    if opts.action=='inspect':
        print(json.dumps(inspect(path),indent=2));return
    if opts.action=='quantize':
        check(opts.out.suffix.lower()=='.reggie' and not opts.out.exists(),'Choose an unused .reggie path')
        kind=inspect(path)['kind']
        if kind=='FG4':fg4_native.compress(path,opts.out,opts.mode)
        else:
            check(kind=='FG3' and opts.mode!='hybrid4','Choose FG3 or FG4. Hybrid4 requires FG4.')
            reggie.convert(path,opts.out,opts.mode)
        print(json.dumps(inspect(opts.out),indent=2));return
    if opts.action=='serve':
        from runner_server import serve
        serve(path,opts.port,opts.alias,opts.device);return
    c.DATA.mkdir(exist_ok=True,parents=True)
    args=dict(model=path.stem,device=opts.device,max_tokens=opts.max_tokens,temperature=opts.temperature,top_k=opts.top_k,seed=opts.seed)
    notes=opts.notes.read_text(encoding='utf-8-sig').strip() if opts.notes else ''
    if notes:args['fg4_notes']=notes
    if opts.action=='bench':
        prompt=opts.prompt or 'Inez recorded +20.75 mV.\nMica recorded 61 mV.\nWhat did Inez record?'
        args.update(messages=[dict(role='user',content=(notes+'\n' if notes else '')+prompt)])
        results=[]
        for _ in range(4):
            result=list(ENGINE.stream(args,file=path));results.append(result[-1]['done'])
        print(json.dumps(results,indent=2));return
    msgs=[];prompt=opts.prompt
    if not opts.interactive and prompt is None:prompt=sys.stdin.read() if not sys.stdin.isatty() else input('You > ')
    while True:
        if prompt is None:
            try:prompt=input('You > ')
            except EOFError:break
        if opts.interactive and prompt=='/exit':break
        if opts.interactive and prompt=='/clear':msgs=[];prompt=None;continue
        msgs.append(dict(role='user',content=(notes+'\n' if notes and not msgs else '')+prompt))
        text=''
        for event in ENGINE.stream(dict(args,messages=msgs),file=path):
            if opts.json:print(json.dumps(event,ensure_ascii=False),flush=True)
            elif 'delta' in event:print(event['delta'],end='',flush=True)
            else:print()
            text+=event.get('delta','')
        if not opts.interactive:break
        msgs.append(dict(role='assistant',content=text));prompt=None

if __name__=='__main__':
    try:cli()
    except (ValueError,RuntimeError,KeyError,OSError) as error:
        print('Reggie Runner — '+str(error),file=sys.stderr);sys.exit(2)

