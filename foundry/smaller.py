"""Estimate disk use, then make and register a verified FG3 inference copy. No training state changes."""
import tempfile,shutil,threading
from pathlib import Path
from filelock import FileLock
import core as c,reggie,reggie_runner as rr
from core import check
MODES=('q8g32','q4g32')
def plan(key,mode):
    check(mode in MODES,'Choose Q4 or Q8.')
    check(any(x['id']==key and x['kind']=='FG3' for x in rr.available()),'Select a connected FG3 model.')
    source=rr.resolve(key)
    r=reggie.open_model(source)
    cfg=reggie.contract(r.metadata)
    check(cfg['architecture']=='FG3' and r.tokenizer==c.read(c.VOCAB),'Requires the FG3 vocabulary')
    reggie.check_fg3(cfg,r.index)
    check(all(x['codec'] in ('f32','f16') for x in r.index.values()),'Choose original weights. Avoid compressing a compressed copy.')
    total=0;count=0
    for k,t in r.index.items():
        shape=t['shape']
        if len(shape)==2 and shape[1]%32==0 and k not in ('wte.weight','wpe.weight'):
            size=reggie.rt2.layout(shape,mode);count+=1
        else:size=t['size']
        total=reggie.align(total)+size
    check(count>0,'No suitable tensors found')
    estimated=total+reggie.align(1024*64)
    free=shutil.disk_usage(c.DATA).free
    return source,dict(source=key,mode=mode,sha256=c.digest(source),original=source.stat().st_size,estimated=estimated,
        free=free,required=estimated*2+128*1024**2,projections=count)
def action(a):
    key=a.get('model');mode=a.get('mode')
    if a.get('op')=='chat_size':return plan(key,mode)[1]
    check(a.get('op')=='chat_pack' and a.get('confirm') is True,'Confirm a separate inference copy.')
    with FileLock(str(c.DATA/'compression.lock'),timeout=0):
        source,info=plan(key,mode)
        check(a.get('sha256')==info['sha256'],'Model changed. Check the size again.')
        check(info['free']>=info['required'],'Free more project space before converting.')
        dest=c.DATA/'chat-models';dest.mkdir(exist_ok=True)
        check(dest.resolve()==dest,'Invalid model directory')
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            path=Path(temp)/(key+'-'+mode[:2].upper()+'.reggie')
            reggie.convert(source,path,mode)
            meta=rr.inspect(path)
            check(meta['types'].get(mode)==info['projections'] and meta['bytes']<info['original'],'Conversion failed size or tensor verification')
            check(c.digest(source)==info['sha256'],'Original changed during conversion')
            target=dest/('local-'+meta['sha256'][:24]+'.reggie')
            if not target.exists():path.rename(target)
            check(c.digest(target)==meta['sha256'],'Saved copy digest mismatch')
            c.atomic(target.with_suffix('.json'),dict(meta,parent=info['sha256'],mode=mode))
            return dict(info,id=target.stem,actual=meta['bytes'],saved=info['original']-meta['bytes'],verified=True,digest=meta['sha256'])
