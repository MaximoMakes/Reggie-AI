"""Verified project archives. Only local files explicitly part of the project are in scope."""
import json,os,zipfile,shutil,hashlib,sqlite3,tempfile,time
from pathlib import Path,PurePosixPath
from filelock import FileLock
import core as c, jobs
from core import check
def backup(folder,include_models=False,include_states=True):
    import queue_runner as q
    dest=Path(folder).expanduser().resolve()
    check(c.DATA not in [dest,*dest.parents],'Backup outside the project directory')
    dest.mkdir(parents=True,exist_ok=True)
    name='Foundry-'+time.strftime('%Y%m%d-%H%M%S')+'-'+c.uuid.uuid4().hex[:5]+'.zip'
    path=dest/name;tmp=path.with_suffix('.pending')
    with jobs.global_lock(), FileLock(str(c.DATA/'archive.lock'),timeout=0), tempfile.TemporaryDirectory(dir=dest) as scratch:
        check(not q.queue(),'Pause or empty the queue before backup')
        dbfile=Path(scratch)/'foundry.sqlite'
        with c.db() as source:
            db=sqlite3.connect(dbfile)
            try:source.backup(db)
            finally:db.close()
        files={'foundry.sqlite':dbfile}
        for p in c.DATA.rglob('*'):
            if not p.is_file() or p.is_symlink() or c.DATA not in p.resolve().parents:continue
            rel=p.relative_to(c.DATA).as_posix()
            if rel.split('/')[0] not in ('registry.json','runs','releases','models','library','holds.json','splits.json','datasets','specialists','starter.json','comparisons','writer-runs','chat-models'):continue
            if p.suffix in ('.tmp','.log','.lock') or p.name=='PAUSE':continue
            if (p.suffix=='.reggie' or p.name=='starter.json') and not include_models:continue
            if not include_states and (p.suffix=='.pt' or p.name in ('previous.json','active.json')):continue
            files[rel]=p
        if include_models:
            try:files['parents/original.reggie']=c.parent()
            except ValueError:pass
            known={c.digest(f) for f in files.values() if f.suffix=='.reggie'}
            for recipe in c.RUNS.glob('*/recipe.json'):
                cfg=c.read(recipe)
                h=cfg['parent_hash']
                if h not in known:
                    files['parents/'+h+'.reggie']=jobs.pinned_parent(cfg)
                    known.add(h)
        space=sum(f.stat().st_size for f in files.values())
        check(shutil.disk_usage(dest).free>space+128*1024**2,'Insufficient archive space')
        manifest=dict(version=2,models=include_models,states=include_states,files={},created=time.time())
        try:
            with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for rel,f in files.items():
                    manifest['files'][rel]=c.digest(f)
                    z.write(f,rel,compress_type=0 if f.suffix in ('.pt','.reggie') else 8)
                z.writestr('BACKUP.json',json.dumps(manifest))
            check(verify(tmp)==manifest,'Backup failed verification')
            c.replace(tmp,path)
        finally:tmp.unlink(missing_ok=True)
    info=dict(path=str(path),sha256=c.digest(path),at=time.time(),files=len(files),models=include_models,states=include_states,local=True)
    c.atomic(c.DATA/'last-backup.json',info)
    return info
def verify(zip_path,out=None):
    with zipfile.ZipFile(zip_path) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.getinfo('BACKUP.json').file_size<32*1024**2,'Duplicate entries or oversized index')
        manifest=json.loads(z.read('BACKUP.json'))
        check(manifest['version']==2 and set(z.namelist())==set(manifest['files'])|{'BACKUP.json'},'Archive layout')
        if out:check(sum(v.file_size for v in z.infolist())+128*1024**2<shutil.disk_usage(out).free,'Insufficient restore space')
        for rel,h in manifest['files'].items():
            parts=PurePosixPath(rel).parts
            check(parts and not rel.startswith('/') and '..' not in parts and ':' not in rel and '\\' not in rel and all(v.rstrip(' .')==v for v in parts),'Unsafe archive entry')
            if out:
                dst=Path(out).joinpath(*parts)
                check(Path(out).resolve() in dst.resolve().parents,'Invalid destination')
                dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(rel) as f, (dst.open('xb') if out else open(os.devnull,'wb')) as g:
                sha=hashlib.sha256()
                for b in iter(lambda:f.read(1048576),b''):
                    sha.update(b);g.write(b)
                check(sha.hexdigest()==h,'Damaged backup '+rel)
    return manifest
def restore(path,to):
    dest=Path(to).resolve();check(not dest.exists(),'Restore only into a new project')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        root=Path(scratch)/'copy';root.mkdir()
        manifest=verify(path,root)
        db=sqlite3.connect(str(root/'foundry.sqlite'))
        try:check(db.execute('pragma integrity_check').fetchone()[0]=='ok','SQLite restore failed')
        finally:db.close()
        if not manifest['models']:
            c.atomic(root/'registry.json',{'selected':'parent','imports':{},'history':[]})
            for f in (root/'runs').glob('*/export.json'):f.rename(f.with_name('external-export.json'))
        root.rename(dest)
    return dict(project=str(dest),verified=len(manifest['files']),models=manifest['models'],states=manifest['states'])

