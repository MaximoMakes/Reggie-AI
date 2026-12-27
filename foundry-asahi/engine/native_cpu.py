"""Load only this installation's locally built, digest-checked CPU libraries."""
from functools import lru_cache
from pathlib import Path
import ctypes, hashlib, json, os, platform, sys

HERE=Path(__file__).resolve().parent
def kind():
    arm=platform.machine().lower() in ('aarch64','arm64')
    return 'neon' if arm and sys.platform=='linux' else 'scalar'

def filename(name):
    if name not in ('reader','packed'):raise ValueError('Unknown kernel')
    return 'libreggie_'+name+('.dll' if os.name=='nt' else '.so')

@lru_cache(None)
def library(name):
    try:
        digest=json.loads((HERE/'native-build.json').read_text(encoding='utf8'))
        path=HERE/filename(name)
        if digest['arch']!=platform.machine() or digest['kernel']!=kind():return None
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest['libraries'][path.name]:return None
        return ctypes.CDLL(str(path))
    except (KeyError,TypeError,ValueError,OSError):return None
