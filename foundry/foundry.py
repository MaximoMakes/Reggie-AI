"""Foundry CLI. Use --project before the command to select a project."""
import os,sys,argparse,json,base64
from pathlib import Path
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project')
    cmd=ap.add_subparsers(dest='cmd',required=True)
    cmd.add_parser('starter')
    sub=cmd.add_parser('clinic');sub.add_argument('source',type=Path);sub.add_argument('--kind',default='pairs',choices=['pairs','prose'])
    sub=cmd.add_parser('arena');sub.add_argument('right');sub.add_argument('--left',default='parent');sub.add_argument('--cases',type=Path);sub.add_argument('--save',action='store_true')
    sub=cmd.add_parser('writer');sub.add_argument('question');sub.add_argument('evidence',nargs='+');sub.add_argument('--model',default='context-631');sub.add_argument('--split-units',action='store_false',dest='compound')
    sub=cmd.add_parser('writer-train',help='Preview a lesson, then use --confirm with its digest to start')
    sub.add_argument('recipe',type=Path);sub.add_argument('--confirm',metavar='DIGEST')
    cmd.add_parser('writers',help='List included and trained writer models')
    sub=cmd.add_parser('writer-report');sub.add_argument('id')
    cmd.add_parser('doctor')
    for op in ['status','gpu','catalog','sigma','scorechecks','specialist','continue','pausequeue']:cmd.add_parser(op)
    for op in ('inspect','recovery','pause','resume','compare','blind','export','select','evaluate','dequeue'):
        sub=cmd.add_parser(op);sub.add_argument('id')
        if op=='select':sub.add_argument('--confirm',action='store_true')
        if op=='export':sub.add_argument('--to')
    for op in ('prepare','estimate','train','benchmark'):
        sub=cmd.add_parser(op);sub.add_argument('recipe',type=Path)
        if op=='train':sub.add_argument('--confirm',action='store_true',required=True)
    sub=cmd.add_parser('import');sub.add_argument('path');sub.add_argument('--purpose',choices=['model','reference','hold','review'],default='reference')
    sub=cmd.add_parser('search');sub.add_argument('q')
    sub=cmd.add_parser('probe');sub.add_argument('id');sub.add_argument('prompt')
    sub=cmd.add_parser('backup');sub.add_argument('folder');sub.add_argument('--models',action='store_true');sub.add_argument('--no-states',action='store_true')
    sub=cmd.add_parser('restore');sub.add_argument('path');sub.add_argument('folder')
    a=vars(ap.parse_args())
    if a['project']:os.environ['FOUNDRY_HOME']=a['project']
    import core as c,jobs,controller as api,subprocess
    c.init()
    op=a.pop('cmd');a.pop('project')
    if op=='writer-train':
        import practice,time
        cfg=json.loads(a['recipe'].read_text(encoding='utf-8-sig'))
        if cfg.get('file'):
            cfg['raw']=(a['recipe'].parent/cfg.pop('file')).read_text(encoding='utf-8-sig')
        if not a['confirm']:
            print(json.dumps(practice.view(practice.prepare(cfg)[0]),indent=2));return
        s=practice.start(dict(cfg,confirm=True,fingerprint=a['confirm']))
        print(s['id'],file=sys.stderr,flush=True)
        while s['state'] in practice.ACTIVE:
            time.sleep(.5);s=practice.info(practice.directory(s['id']))
        print(json.dumps(s,indent=2))
        if s['state']!='complete':raise SystemExit(1)
        return
    if op=='writers':op='practice_list'
    if op=='writer-report':op='practice_report'
    if op=='clinic':
        src=a.pop('source');a['files']=[dict(name=src.name,base64=base64.b64encode(src.read_bytes()).decode())]
    if op=='arena':
        src=a.pop('cases')
        if src:a['cases']=src.read_text(encoding='utf-8-sig')
    if op=='starter':
        import starter
        print(json.dumps(starter.create(),indent=2));return
    if op=='doctor':
        from audit import verify
        print(json.dumps(verify(),indent=2));return
    if op=='import':
        path=Path(a['path']).resolve()
        if a['purpose']=='model':op='register';a={'path':str(path)}
        else:
            op={'hold':'reserve','review':'review','reference':'reference'}[a['purpose']]
            a=dict(kind='pairs' if '.jsonl' in path.name else 'prose',files=[dict(name=path.name,base64=base64.b64encode(path.read_bytes()).decode())])
    if op=='inspect' and Path(a['id']).is_file():
        print(json.dumps(jobs.inspect_model(Path(a['id'])),indent=2));return
    if op in ('prepare','estimate','train','benchmark'):
        cfg=json.loads(a['recipe'].read_text(encoding='utf-8-sig'))
        if 'source' in cfg:
            src=a['recipe'].parent/cfg.pop('source')
            cfg['files']=[dict(name=src.name,base64=base64.b64encode(src.read_bytes()).decode())]
        cfg['confirm']=a.get('confirm',False)
        a=cfg
        if op=='estimate':op='preview'
        if op=='benchmark':
            key=jobs.create_job(cfg,arm='uniform' if cfg['kind']=='sigma' else None)
            subprocess.run([sys.executable,str(c.ROOT/'train2.py'),key,'--bench'],check=True)
            print(json.dumps(c.read(c.runpath(key)/'calibration.json'),indent=2));return
    if op=='evaluate':
        subprocess.run([sys.executable,str(c.ROOT/'reevaluate.py'),a['id']],check=True);return
    if op=='backup':a['states']=not a.pop('no_states')
    if op=='export':
        src=jobs.resolve_model(a['id'])
        if a.get('to'):
            import reggie,shutil
            with src.open('rb') as f:reggie.atomic(a['to'],lambda out:shutil.copyfileobj(f,out))
            c.check(c.digest(src)==c.digest(a['to']),'Copy mismatch')
        print(a.get('to') or src);return
    print(json.dumps(api.operation(dict(a,op=op)),indent=2))
if __name__=='__main__':main()

