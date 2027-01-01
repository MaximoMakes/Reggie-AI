from __future__ import annotations
"""Offline experimental trusted compiler harness; accepts no custom compiler source."""
from pathlib import Path
import hashlib,hmac,time
from bf_rgbf import BytecodeError,decode,normalize
R=Path(__file__).resolve().parent
from brainfuck_core import compile_program, TAPE_LENGTH,ALPHABET
SOURCE=(R/'rgbf-compiler.bf').read_bytes()
DIGEST='e6062eaefeaefd7ff126a20a8d18092e3e554612ebca8eb4cc44418051a703d6'
if not hmac.compare_digest(hashlib.sha256(SOURCE).hexdigest(),DIGEST):
    raise RuntimeError('compiler integrity check failed')
TRUSTED=tuple((ord(op),to) for op,_,to in compile_program(SOURCE.decode('ascii')))
# Compiler-only limits, not exposed to programs or supplied source.
COMPILER_STEPS=5_000_000
COMPILER_SECONDS=3
COMPILER_OUT=200
OFFSETS=set(ord(x) for x in ALPHABET)

def raw_compile(data):
    if type(data) is not bytes or b'\0' in data: raise BytecodeError('invalid raw source stream')
    if len(data)>65:
        # 33 instructions suffice to send the overflow byte; no prefix runs.
        data=data[:65]
    tape=bytearray(TAPE_LENGTH);out=bytearray()
    p=pc=i=count=0;until=time.monotonic()+COMPILER_SECONDS
    while pc<len(TRUSTED):
        if count>=COMPILER_STEPS or (not count&4095 and time.monotonic()>until):
            raise BytecodeError('trusted compiler budget exceeded')
        n,dst=TRUSTED[pc];pc+=1;count+=1
        if n==62:
            p+=1
            if p>=len(tape): raise BytecodeError('compiler exceeded tape')
        elif n==60:
            p-=1
            if p<0: raise BytecodeError('compiler exceeded tape')
        elif n==43:tape[p]=(tape[p]+1)&255
        elif n==45:tape[p]=(tape[p]-1)&255
        elif n==44:
            tape[p]=data[i] if i<len(data) else 0
            i+=i<len(data)
        elif n==46:
            if len(out)>=COMPILER_OUT:raise BytecodeError('compiler output limit')
            out.append(tape[p])
        elif n==91:
            if not tape[p]:pc=dst+1
        elif n==93:
            if tape[p]:pc=dst+1
        else:raise AssertionError(n)
    return bytes(out),count

def compile_bf(text):
    data,offsets=normalize(text)
    receipt,steps=raw_compile(data)
    try:
        rows=decode(receipt,data)
    except BytecodeError as exc:
        if exc.index is None or exc.index>=len(offsets):
            raise
        pos=offsets[exc.index]-1
        line=text.count('\n',0,pos)+1
        col=pos-text.rfind('\n',0,pos)
        raise BytecodeError(f'{exc} at line {line}, column {col} (instruction {exc.index})',exc.index) from exc
    return receipt,rows,steps,offsets
