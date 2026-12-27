"""Optional local build, with parity tests in a child process before activation."""
import sys, os, platform, subprocess, shutil, tempfile, json, hashlib
from pathlib import Path
import core
import native_cpu

HERE=Path(__file__).resolve().parent
ENGINE=HERE/'engine'
STAMP=ENGINE/'native-build.json'

def verify():
    import numpy as np, torch, threading
    import reader, writer, reader_cpu, reggie, reader_kernel, field15, rt2, fast_decode
    torch.set_num_threads(2)
    if not (reader_kernel.load() and fast_decode.native()):
        raise RuntimeError('Missing local kernel')
    cases=field15.questions()
    tested=0
    for key in ('reader-7','reader-631','reader-632','reader-633'):
        file=HERE/'writers'/(key+'.reggie')
        expected=reader.generate(writer.load_model(file),cases)
        engine=reader_cpu.Engine(reggie.Reader(file))
        if engine.kernel is None:raise RuntimeError('Reader was not loaded')
        for row,gold in zip(cases,expected):
            meta=dict(completion_tokens=0,stop='length')
            answer=''.join(engine.stream(row['evidence'],row['question'],12,meta,threading.Event()))
            if (answer,meta['stop'],meta['copied_lines'])!=(gold['reply'],{'limit':'length'}.get(gold['stop'],gold['stop']),gold['copied_lines']):
                raise RuntimeError('Reference mismatch in '+key)
            tested+=1
    rng=np.random.default_rng(631)
    count=0
    for cols,rows in ((32,1),(128,17),(512,129),(1024,32)):
        for bits,codec in ((4,'q4g32'),(8,'q8g32')):
            shape=[rows,cols]
            w=rng.normal(size=shape).astype('f4')/(cols**0.5)
            bias=torch.from_numpy(rng.normal(size=rows).astype('f4'))
            packed=rt2.pack(w,codec)
            matrix=torch.from_numpy(rt2.unpack(packed,shape,codec).copy())
            layer=fast_decode.PackedLinear(packed,shape,bits,bias)
            for n in (1,3,8,9,23):
                x=torch.from_numpy(rng.normal(size=(n,cols)).astype('f4'))
                torch.testing.assert_close(layer(x),torch.nn.functional.linear(x,matrix,bias),rtol=2e-5,atol=2e-5)
                count+=1
    print(json.dumps(dict(native=native_cpu.kind(),reader_replies=tested,packed_projections=count)),flush=True)

def manifest():
    paths=[ENGINE/native_cpu.filename(key) for key in ('reader','packed')]
    core.atomic(STAMP,dict(arch=platform.machine(),kernel=native_cpu.kind(),libraries={p.name:core.digest(p) for p in paths}))

def build():
    # This only runs on an isolated staged installation. Existing running apps stay untouched.
    compiler=shutil.which('g++') or shutil.which('clang++')
    if not compiler or sys.platform!='linux' or native_cpu.kind()!='neon' or os.environ.get('REGGIE_PORTABLE')=='1':
        print('Using the portable PyTorch path. ARM64 Linux and a C++17 compiler enable native inference.')
        return False
    STAMP.unlink(missing_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=ENGINE) as tmp:
            for name in ('reader','packed'):
                out=Path(tmp)/native_cpu.filename(name)
                base=[compiler,'-std=c++17','-O3','-march=armv8-a+simd','-ffp-contract=off',
                      '-fPIC','-fvisibility=hidden','-shared','-Wl,-z,max-page-size=65536','-o',str(out),
                      str(ENGINE/(name+'.cpp'))]
                for mode in ([['-fopenmp'],[]] if name=='packed' else [[]]):
                    attempt=subprocess.run(base+mode,timeout=120,capture_output=True,text=True)
                    if not attempt.returncode:break
                if attempt.returncode:raise RuntimeError(attempt.stderr[-600:])
                out.replace(ENGINE/out.name)
        manifest()
        subprocess.run([sys.executable,'-B',str(HERE/'asahi_native.py'),'--test'],cwd=HERE,check=True,timeout=160)
        return True
    except (OSError,subprocess.SubprocessError,RuntimeError) as err:
        STAMP.unlink(missing_ok=True)
        print('Local kernel check failed. Using PyTorch instead.',err,file=sys.stderr)
        return False
if __name__=='__main__':
    if sys.argv[1:]!=['--test']:raise SystemExit('Use --test to compare an installed kernel with PyTorch.')
    verify()
