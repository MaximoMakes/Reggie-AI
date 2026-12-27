"""Disposable CPU training, export, compression and inference. No existing project required."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def smoke():
    with tempfile.TemporaryDirectory(prefix='reggie-check-') as temp:
        project=Path(temp)/'temporary data'
        env={k:v for k,v in os.environ.items() if not k.startswith('FOUNDRY_')}
        env.update(FOUNDRY_HOME=str(project),FOUNDRY_DEVICE='cpu',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        def call(*args):
            return subprocess.check_output([sys.executable,'-B','-X','utf8',*map(str,args)],cwd=ROOT,env=env,timeout=420,text=True,encoding='utf8')
        def cli(*args):return json.loads(call('asahi_launcher.py',*args))
        def require(value,msg):
            if not value:raise RuntimeError(msg)
        def answer(key,question):
            events=[json.loads(x) for x in call('asahi_launcher.py','run',key,'--device','cpu','--json','-p',question,'-n','8').splitlines()]
            return ''.join(x.get('delta','') for x in events),events[-1]['done']
        before=cli('--check')
        require(before['ok'] and len(before['rows'])==8,'Health check failed')
        require(len([x for x in cli('list') if x['source']=='included'])==16,'Missing models')
        notes='Kiran has the Green badge and the Copper pass.\nAster has a Grey pass.\n'
        for thing,want in [('pass','Copper.'),('badge','Green.')]:
            text,meta=answer('reader-7',notes+'Which '+thing+' belongs to Kiran?')
            require(text==want and meta['copied_lines']==[1],'Reader attribution failed')
        print('Verified Reader and all 16 bundled models. Testing an isolated FG3 training run.',flush=True)
        call('starter.py')
        call('-c',"import core,jobs; core.init(); jobs.create_job(core.read('recipes/lesson.json'),name='offline')")
        call('train2.py','offline')
        run=json.loads(call('foundry.py','compare','offline'))['export']
        require(run['verified'] and run['changed_tensors']>0,'Training did not produce a changed export')
        raw=cli('inspect','offline')
        sizes={}
        for mode in ('q4g32','q8g32'):
            dest=Path(temp)/(mode+'.reggie')
            info=cli('quantize','offline',dest,'--mode',mode)
            require(info['verified'] and info['bytes']<raw['bytes'],'Compression failed')
            _,result=answer(dest,'Testing')
            require(result['kind']=='FG3' and result['completion_tokens']>0,'FG3 generation failed')
            sizes[mode]=[info['bytes'],result.get('packed_projections',0)]
        report=cli('--check')
        require(report['ok'] and raw['sha256']==cli('inspect','offline')['sha256'],'Final integrity check failed')
        print(json.dumps(dict(verified=True,checks=len(report['rows']),reader=meta.get('engine','torch'),
              training_steps=raw['step'],changed=run['changed_tensors'],compressed_bytes_and_projections=sizes)))
if __name__=='__main__':smoke()
