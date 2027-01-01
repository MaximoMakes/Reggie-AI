"""Atomic file queue shared by desktop and CLI. Worker owns the experiment even when the UI exits."""
import os,sys,time,traceback
import jobs
from core import *
from filelock import FileLock,Timeout
QUEUE=DATA/'queue.json'
def queue():
    return read(QUEUE) if QUEUE.exists() else []
def edit(fn):
    with FileLock(str(DATA/'queue.lock'),timeout=10):
        q=queue();fn(q);atomic(QUEUE,q)
def pending(k):
    d=runpath(k)
    check((d/'recipe.json').is_file(),'Unknown run')
    return read(d/'status.json')['state']
def add(keys):
    def append(q):
        for k in keys:
            state=pending(k)
            check(state not in ('complete','coincident'),'Finished job')
            if k not in q:
                (runpath(k)/'PAUSE').unlink(missing_ok=True)
                q.append(k)
    edit(append)
def drop(key):
    edit(lambda q:q.remove(key))
def busy():
    try:
        with jobs.global_lock():return False
    except Timeout:return True
def dispatching():
    try:
        with FileLock(str(DATA/'dispatch.lock'),timeout=0):return False
    except Timeout:return True
def spawn():
    log=DATA/'queue.log'
    import subprocess
    with log.open('ab') as f:
        return subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'queue_runner.py')],cwd=ROOT,
            stdout=f,stderr=f,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
            start_new_session=os.name!='nt')
def process():
    import subprocess
    with FileLock(str(DATA/'dispatch.lock'),timeout=1.5):
        while queue() and not (DATA/'HOLD').exists():
            if busy():time.sleep(1);continue
            k=queue()[0];d=runpath(k)
            if pending(k) in ('complete','coincident'):
                drop(k);continue
            print('starting',k,flush=True)
            modern=read(d/'recipe.json').get('version')==2
            code='train2.py' if modern else 'worker.py'
            with (d/'worker.log').open('ab') as f:
                result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/code),k],cwd=ROOT,stdout=f,stderr=f,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdin=subprocess.DEVNULL)
            state=pending(k)
            if result.returncode or state in ('error','paused'):(DATA/'HOLD').touch()
            if k in queue():drop(k)
            print(k,state,flush=True)
            if result.returncode or state in ('error','paused'):
                if result.returncode and state!='error':
                    info=read(d/'status.json')
                    info.update(state='error',error='Worker exited. See worker.log.')
                    atomic(d/'status.json',info)
                (DATA/'HOLD').touch()
                break
if __name__=='__main__':
    init()
    try:process()
    except Timeout:pass

