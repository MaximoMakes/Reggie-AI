"""Reggie Foundry for Fedora Asahi. Run with python3 foundry-asahi or python3 KIT.zip."""
import argparse, hashlib, os, platform, shlex, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath
from contextlib import ExitStack

HERE=Path(__file__).absolute().parent
VERSION='1.5.0-asahi'
def sha(content):return hashlib.sha256(content).hexdigest()
def data_root():
    xdg=os.getenv('XDG_DATA_HOME')
    return Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home()/'.local/share'
def write(p,data,mode=0o600):
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data)
        os.chmod(name,mode)
        os.replace(name,p)
    finally:Path(name).unlink(missing_ok=True)

def unpack(target=None):
    with ExitStack() as stack:
        if HERE.is_file():reader=stack.enter_context(zipfile.ZipFile(HERE)).read
        else:reader=lambda name:(HERE/name).read_bytes()
        manifest=reader('SHA256SUMS')
        seen=set()
        for line in manifest.decode('utf8').splitlines():
            digest,name=line.split('  ',1)
            path=PurePosixPath(name)
            if not path.parts or path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name or name!=path.as_posix() or name in seen:
                raise ValueError('Invalid release entry '+name)
            data=reader(name)
            if sha(data)!=digest:raise ValueError('Damaged release file '+name+'. Get a fresh copy.')
            seen.add(name)
            if target:
                out=target/name
                out.parent.mkdir(parents=True,exist_ok=True)
                with out.open('xb') as f:f.write(data)
        if not {'__main__.py','asahi_launcher.py','asahi_native.py','web/app.js','engine/reader.cpp','engine/vector_dot.h','engine/packed.cpp','requirements-cpu.txt','writers/reader-7.reggie'}<=seen:
            raise ValueError('Incomplete kit')
        if target:
            (target/'SHA256SUMS').write_bytes(manifest)
            (target/'installation.sha256').write_text(sha(manifest),encoding='ascii')
        return sha(manifest),len(seen)

def pick_python():
    for exe in ('python3.13','python3.12','python3.14','python3.11',sys.executable):
        if not shutil.which(exe):continue
        test='import sys,sqlite3,venv,ensurepip; assert (3,11)<=sys.version_info[:2]<=(3,14) and not hasattr(sys,"pypy_version_info"); sqlite3.connect(":memory:").execute("create virtual table t using fts5(x)")'
        if subprocess.call([exe,'-I','-c',test],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)==0:return exe
    raise RuntimeError('Install an interpreter with venv and FTS5, e.g. sudo dnf install python3.13, then retry.')

def environment(prefix,app,offline,existing):
    if existing:
        exe=Path(sys.executable).absolute()
    else:
        system=pick_python()
        abi=subprocess.check_output([system,'-I','-c','import sys;print(sys.implementation.cache_tag)'],text=True).strip()
        key=sha((app/'requirements-cpu.txt').read_bytes())[:10]
        v=prefix/'env'/(abi+'-'+key)
        exe=v/'bin/python'
        if not (v/'.ready').exists():
            print('Preparing a private CPU environment with',system,flush=True)
            subprocess.run([system,'-I','-m','venv',str(v)],check=True)
            pip=[str(exe),'-I','-m','pip','install','--disable-pip-version-check','--only-binary=:all:','--no-cache-dir']
            requirements=app/'requirements-cpu.txt'
            if offline:
                pip+=['--no-index','--find-links',str(offline)]
            else:
                # Select PyTorch's dedicated ARM CPU index before resolving other dependencies.
                # PyPI may otherwise select the much larger NVIDIA distribution on aarch64.
                spec=next(line for line in requirements.read_text(encoding='utf8').splitlines() if line.startswith('torch=='))
                if not spec.endswith('+cpu'):raise RuntimeError('CPU-only torch pin missing')
                subprocess.run(pip+['--no-deps','--index-url','https://download.pytorch.org/whl/cpu',spec],check=True)
            subprocess.run(pip+['-r',str(requirements)],check=True)
            subprocess.run([str(exe),'-I','-c','import sys,torch; sys.exit("Expected a CPU build of torch" if torch.version.cuda or torch.version.hip else 0)'],check=True)
            subprocess.run([str(exe),'-I','-m','pip','check'],check=True)
            (v/'.ready').touch()
    subprocess.run([str(exe),'-I','-c','import torch,numpy,cryptography,pypdf,filelock,sqlite3; print("PyTorch",torch.__version__," NumPy",numpy.__version__); sqlite3.connect(":memory:").execute("create virtual table t using fts5(x)")'],check=True)
    return exe

def desktop_quote(value):
    if any(x in value for x in ('\n','\r','\0')):raise ValueError('Unsupported desktop path')
    s=value.replace('%','%%')
    for c in ('\\','"','`','$'):s=s.replace(c,'\\'+c)
    return '"'+s.replace('\\','\\\\')+'"'

def launchers(data,app,python):
    # Avoid taking over another application's launcher.
    cli=Path.home()/'.local/bin/reggie-foundry'
    desk=data/'applications/io.reggie.Foundry.desktop'
    marker='# Reggie Foundry Asahi launcher'
    for dest in (cli,desk):
        if dest.is_symlink() or (dest.exists() and marker.encode() not in dest.read_bytes()[:160]):
            raise RuntimeError('Unrelated launcher already exists at '+str(dest))
    cmd='exec '+shlex.quote(str(python))+' -B -X utf8 '+shlex.quote(str(app/'asahi_launcher.py'))+' "$@"'
    write(cli,('#!/bin/sh\n'+marker+'\n'+cmd+'\n').encode(),0o755)
    icon=data/'icons/hicolor/scalable/apps/io.reggie.Foundry.svg'
    write(icon,(app/'web/mark.svg').read_bytes(),0o644)
    execpath=desktop_quote(str(cli))
    text=f"""[Desktop Entry]
{marker}
Type=Application
Name=Reggie Foundry
Comment=Local chat and CPU training on Fedora Asahi
Exec={execpath}
Icon=io.reggie.Foundry
Terminal=false
Categories=Development;Education;
Actions=Stop;

[Desktop Action Stop]
Name=Close local web server
Exec={execpath} --stop
"""
    write(desk,text.encode(),0o644)
    return cli

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='Check the kit only. No installation or network.')
    parser.add_argument('--no-launch',action='store_true',help='Install and test without launching the desktop')
    parser.add_argument('--portable',action='store_true',help='Use PyTorch only. Skip the optional local C++ build.')
    parser.add_argument('--offline',type=Path,metavar='WHEELS',help='Use a local directory of matching wheels only')
    parser.add_argument('--use-current-python',action='store_true',help='Reuse this interpreter with its existing packages. Skip pip.')
    parser.add_argument('--unpack-to',type=Path,metavar='NEW_DIRECTORY',help='Verify and extract only, for developer tests')
    args=parser.parse_args()
    fingerprint,count=unpack()
    print('Verified',count,'files.',fingerprint,flush=True)
    if args.verify:return
    if args.unpack_to:
        args.unpack_to.mkdir(parents=True,exist_ok=False)
        unpack(args.unpack_to)
        return
    if sys.platform!='linux' or platform.machine().lower() not in ('aarch64','arm64') or sys.byteorder!='little':
        raise RuntimeError('Install on an ARM64 Linux system. Use --verify or --unpack-to for testing elsewhere.')
    import fcntl
    os.umask(0o077)
    data=data_root().resolve()
    prefix=data/'reggie-foundry'
    apps=prefix/'apps'
    apps.mkdir(parents=True,exist_ok=True)
    project=prefix/'project'
    app=apps/(VERSION+'-'+fingerprint[:12]+('-portable' if args.portable else ''))
    env=dict(os.environ,FOUNDRY_HOME=str(project),FOUNDRY_DEVICE='cpu',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    for k in ('PYTHONHOME','PYTHONPATH','FOUNDRY_PYTHON','FOUNDRY_PARENT','FOUNDRY_CORPUS','FOUNDRY_SMOKE','FOUNDRY_SUPERVISED'):env.pop(k,None)
    with (prefix/'install.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=apps) as tmp:
            stage=Path(tmp)/'app'
            stage.mkdir()
            if unpack(stage)[0]!=fingerprint:raise RuntimeError('Release changed during installation')
            python=environment(prefix,stage,args.offline,args.use_current_python)
            target=app if app.exists() else stage
            if target==stage and not args.portable:
                subprocess.run([str(python),'-B','-c','import asahi_native; asahi_native.build()'],cwd=stage,env=env,check=True)
            # Keep tests and sample conversations out of the owner's project.
            smoke=dict(env,FOUNDRY_HOME=str(Path(tmp)/'smoke'))
            subprocess.run([str(python),'-B',str(target/'asahi_launcher.py'),'--check'],cwd=target,env=smoke,check=True)
            if target==stage:stage.rename(app)
        project.mkdir(mode=0o700,exist_ok=True)
        cli=launchers(data,app,python)
    print('Installed',app,'\nProject',project,'\nStart',cli,flush=True)
    if not args.no_launch:
        log=prefix/'studio.log'
        with log.open('ab') as out:
            child=subprocess.Popen([str(cli)],cwd=app,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=out,start_new_session=True)
        try:code=child.wait(timeout=2)
        except subprocess.TimeoutExpired:code=0
        if code:raise RuntimeError('Studio failed to launch. Check '+str(log))
        print('Open Reggie Foundry from Applications. The local URL is also in',log)
if __name__=='__main__':
    try:main()
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError,zipfile.BadZipFile) as e:
        raise SystemExit('Setup stopped. '+str(e))
