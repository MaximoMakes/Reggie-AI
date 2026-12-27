"""Single local Studio per project, plus access to the standard Runner CLI."""
import hashlib, http.client, json, os, secrets, subprocess, sys, threading, time, webbrowser
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('FOUNDRY_DEVICE','cpu')
os.environ.setdefault('FOUNDRY_HOME',str(ROOT.parent.parent/'project'))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')

def output(url,browser):
    print('Reggie Foundry is running at '+url,flush=True)
    if browser:
        try:webbrowser.open(url,new=2)
        except (OSError,webbrowser.Error):pass

def current(state):
    try:
        d=json.loads(state.read_text(encoding='utf8'));port=d['port']
        if type(port) is not int or not 1024<=port<=65535:return None
        conn=http.client.HTTPConnection('127.0.0.1',port,timeout=1)
        try:
            conn.request('GET','/mark.svg')
            r=conn.getresponse()
            if r.status==200 and r.read(262144)==(ROOT/'web/mark.svg').read_bytes():
                return 'http://127.0.0.1:'+str(port)
        finally:conn.close()
    except (ValueError,TypeError,KeyError,OSError,http.client.HTTPException):pass
    return None

def serve(args):
    from filelock import FileLock, Timeout
    import core,studio,reggie_runner
    base=core.DATA
    base.mkdir(parents=True,exist_ok=True,mode=0o700)
    state=base/'.studio-url.json';stop=base/'.studio-stop'
    lock=FileLock(str(base/'.studio-instance.lock'))
    if '--stop' in args:
        if current(state):
            core.atomic(stop,core.read(state))
            print('Closing the local UI. Separate training jobs continue.')
        else:print('No local Studio is running.')
        return
    browser='--no-browser' not in args
    try:lock.acquire(timeout=0)
    except Timeout:
        for _ in range(50):
            url=current(state)
            if url:return output(url,browser)
            time.sleep(.1)
        raise SystemExit('Studio is starting or closing. Retry in a few seconds.')
    try:
        core.init()
        with studio.ThreadingHTTPServer(('127.0.0.1',0),studio.Handler) as server:
            server.addr='127.0.0.1:'+str(server.server_port)
            active=dict(port=server.server_port,session=secrets.token_hex(16))
            stop.unlink(missing_ok=True)
            core.atomic(state,active)
            threading.Thread(target=reggie_runner.idle_release,daemon=True).start()
            def watch():
                while True:
                    time.sleep(.5)
                    try:
                        if stop.exists() and core.read(stop)==active:
                            server.shutdown()
                            return
                    except (ValueError,OSError):pass
            threading.Thread(target=watch,daemon=True).start()
            # Do not block serving the first GET while a desktop browser starts.
            url='http://'+server.addr
            output(url,False)
            if browser:threading.Thread(target=webbrowser.open,args=(url,2),daemon=True).start()
            try:server.serve_forever(poll_interval=.2)
            except KeyboardInterrupt:pass
    finally:
        state.unlink(missing_ok=True)
        stop.unlink(missing_ok=True)
        lock.release()

def main(args):
    if not args or all(s in ('--stop','--no-browser') for s in args):
        serve(args)
    elif args[0]=='--check':
        import core,diagnostics
        core.init()
        data=diagnostics.check(full=True)
        print(json.dumps(data,indent=2))
        if not data['ok']:raise SystemExit(1)
    else:
        raise SystemExit(subprocess.call([sys.executable,'-B','-X','utf8',str(ROOT/'reggie_runner.py'),*args]))
if __name__=='__main__':main(sys.argv[1:])
