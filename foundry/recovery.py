"""Validate rolling recovery snapshots without loading tensors in the UI."""
from pathlib import Path
import json,os
import core as c

def pointer(d,slot):
    c.check(slot in ('active','previous'),'Invalid recovery slot')
    manifest=d/(slot+'.json')
    c.check(manifest.is_file(),'Unavailable')
    item=c.read(manifest)
    c.check(isinstance(item,dict) and item.get('file') in ('state0.pt','state1.pt'),'Invalid recovery pointer')
    f=d/item['file']
    c.check(f.is_file() and not f.is_symlink(),'Missing snapshot')
    c.check(c.digest(f)==item.get('sha256'),'Snapshot checksum mismatch')
    return item
def examine(k):
    d=c.runpath(k);recipe=c.read(d/'recipe.json')
    result=dict(id=k,slots=[],steps=recipe['steps'],input_ok=False)
    try:
        import jobs
        _,p,_=jobs.verify_inputs(d)
        result.update(input_ok=True,parent=str(p),relocated=str(p)!=recipe['parent'])
    except (OSError,ValueError,KeyError,TypeError) as e:result.update(input_error=str(e))
    for slot in ['active','previous']:
        row=dict(slot=slot,ok=False)
        try:
            receipt=pointer(d,slot)
            row.update(receipt,ok=True,bytes=(d/receipt['file']).stat().st_size)
        except (OSError,ValueError) as e:row.update(error=str(e))
        result['slots'].append(row)
    valid=next((r for r in result['slots'] if r['ok']),None)
    result['selected']=valid['slot'] if valid and result['input_ok'] else None
    return result

def load(d,signature,env,loader):
    """Never promote an older pointer until its bytes, recipe and environment match."""
    issues=[]
    import pickle
    for slot in ['active','previous']:
        try:
            ptr=pointer(d,slot)
            state=loader(d/ptr['file'])
            c.check(isinstance(state,dict) and state.get('signature')==signature,'Recipe differs')
            c.check(all(state['env'][k]==env[k] for k in ('gpu','torch','cuda','trainable')),'Resume environment changed')
            c.check(all(k in state for k in ['weights','optimizer','python','numpy','cpu','gpu','history','errors','calibration','step']),'Incomplete snapshot')
        except (OSError,ValueError,TypeError,KeyError,RuntimeError,EOFError,pickle.UnpicklingError) as exc:
            issues.append(slot+' / '+str(exc));continue
        if slot=='previous':
            c.atomic(d/'active.json',ptr)
        return state,issues
    raise ValueError('No matching snapshot. '+' | '.join(issues))

