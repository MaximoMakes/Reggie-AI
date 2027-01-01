from __future__ import annotations
"""Strict RGBF v1 transport decoder and differential VM."""
from dataclasses import dataclass
import struct
MAGIC=b'RGBF'
OPS=b'><+-.,[]'
MAX_OPS=64
NO_TARGET=65535
STEPS=100_000
CELLS=4096
OUTLIMIT=2048
ERRORS={1:'invalid input',2:'too many instructions',3:'unmatched closing bracket',4:'unclosed opening bracket'}
H=struct.Struct('<4sBBH')
INSTR=struct.Struct('<BH')
class BytecodeError(ValueError):
    def __init__(self,message,index=None):
        super().__init__(message)
        self.index=index

def normalize(text):
    if not isinstance(text,str) or len(text)>8192:
        raise BytecodeError('source must be text within the input limit')
    data=[];offsets=[]
    for pos,op in enumerate(text,1):
        if op in ' \t\r\n': continue
        if op=='\0': raise BytecodeError('embedded NUL in source')
        # Non-ASCII code points are diagnosed, never collapsed to EOF.
        if ord(op)>127: raise BytecodeError(f'invalid non-ASCII source at {pos}')
        data.append(ord(op));offsets.append(pos)
    return bytes(data),tuple(offsets)

def decode(binary, normalized=None):
    if type(binary) is not bytes or len(binary)<H.size:
        raise BytecodeError('truncated header')
    magic,version,status,count=H.unpack_from(binary)
    if magic!=MAGIC or version!=1: raise BytecodeError('unsupported bytecode header')
    if status:
        if len(binary)!=H.size or status not in ERRORS or count>MAX_OPS:
            raise BytecodeError('malformed error receipt')
        raise BytecodeError(ERRORS[status],count)
    if count>MAX_OPS: raise BytecodeError('too many records')
    if len(binary)!=H.size+count*INSTR.size: raise BytecodeError('truncated or trailing records')
    rows=tuple(INSTR.iter_unpack(binary[H.size:]))
    if normalized is not None and normalized!=bytes(op for op,_ in rows):
        raise BytecodeError('compiler opcodes do not match normalized input')
    stack=[]
    for i,(op,dst) in enumerate(rows):
        if op not in OPS: raise BytecodeError('unknown opcode')
        if op==91:
            if dst<=i or dst>=count or rows[dst]!=(93,i):
                raise BytecodeError('invalid opening jump')
            stack.append(i)
        elif op==93:
            if not stack or stack.pop()!=dst: raise BytecodeError('invalid closing jump')
        elif dst!=NO_TARGET: raise BytecodeError('operand on non-jump instruction')
    if stack: raise BytecodeError('unclosed jump')
    return rows

@dataclass(frozen=True)
class Result:
    output:bytes
    steps:int
    pointer:int
    used:int
    cells:bytes

def execute(blob,data=b'',*,steps=STEPS,normalized=None):
    if type(data) is not bytes or len(data)>4096 or type(steps) is not int or not 1<=steps<=STEPS:
        raise BytecodeError('invalid VM limits or input')
    code=decode(blob,normalized)
    pc=p=n=used=0
    tape=bytearray(CELLS);out=bytearray()
    while pc<len(code):
        if n>=steps:raise BytecodeError('instruction limit')
        op,to=code[pc];n+=1;pc+=1
        if op==62:
            p+=1
            if p>=len(tape):raise BytecodeError('right tape boundary')
        elif op==60:
            p-=1
            if p<0:raise BytecodeError('left tape boundary')
        elif op==43:tape[p]=(tape[p]+1)&255
        elif op==45:tape[p]=(tape[p]-1)&255
        elif op==44:
            tape[p]=data[used] if used<len(data) else 0
            used+=used<len(data)
        elif op==46:
            if len(out)>=OUTLIMIT:raise BytecodeError('output limit')
            out.append(tape[p])
        elif (op==91 and not tape[p]) or (op==93 and tape[p]):
            pc=to+1
    return Result(bytes(out),n,p,used,bytes(tape))
