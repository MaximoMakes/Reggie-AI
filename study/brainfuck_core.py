from __future__ import annotations
"""Standalone offline Brainfuck bytecode compiler and bounded VM.

Dialect: zero-initialized unsigned 8-bit cells; pointer begins at zero;
EOF byte is zero; pointers may not leave the tape. No host capabilities.
"""
from dataclasses import dataclass
from typing import NamedTuple

ALPHABET="><+-.,[]"
STEP_LIMIT=100_000
SOURCE_LIMIT=8192
TAPE_LENGTH=4096
INPUT_LIMIT=4096
OUTPUT_LIMIT=2048

class BrainfuckError(ValueError):
    pass

class Instruction(NamedTuple):
    op:str
    offset:int
    target:int=-1

class TraceRow(NamedTuple):
    offset:int
    op:str
    pointer:int
    value:int
    jumped:bool

@dataclass(frozen=True)
class Outcome:
    output:bytes
    steps:int
    pointer:int
    input_consumed:int
    trace:tuple[TraceRow,...]=()

def compile_program(source:str)->tuple[Instruction,...]:
    if type(source) is not str or len(source)>SOURCE_LIMIT:
        raise BrainfuckError(f"Source must contain at most {SOURCE_LIMIT} characters.")
    code:list[Instruction]=[]
    openings:list[int]=[]
    for pos,op in enumerate(source):
        if op in " \t\r\n":
            continue
        if op not in ALPHABET:
            raise BrainfuckError(f"Unexpected character at position {pos+1}. Use only Brainfuck instructions and whitespace.")
        if op==']':
            if not openings:
                raise BrainfuckError(f"Unmatched ] at position {pos+1}.")
            first=openings.pop()
            code[first]=Instruction('[',code[first].offset,len(code))
            code.append(Instruction(']',pos,first))
        else:
            if op=='[':
                openings.append(len(code))
            code.append(Instruction(op,pos))
    if openings:
        raise BrainfuckError(f"Unclosed [ at position {code[openings[-1]].offset+1}.")
    return tuple(code)

def run_program(source:str, data:bytes=b'', *, steps:int=STEP_LIMIT, trace:bool=False)->Outcome:
    # Only trusted callers shrink the limit; supplied text cannot expand it.
    if type(steps) is not int or not 1<=steps<=STEP_LIMIT:
        raise BrainfuckError("Invalid step limit.")
    if type(data) is not bytes or len(data)>INPUT_LIMIT:
        raise BrainfuckError(f"Input must contain at most {INPUT_LIMIT} bytes.")
    code=compile_program(source)
    tape=bytearray(TAPE_LENGTH)
    out=bytearray()
    cursor=pc=counter=used=0
    log=[]
    while pc<len(code):
        if counter==steps:
            raise BrainfuckError(f"Stopped at the {steps:,}-instruction limit; this program did not finish.")
        op,pos,dst=code[pc]
        previous_pc=pc
        counter+=1
        if op=='>':
            cursor+=1
        elif op=='<':
            cursor-=1
        elif op=='+':
            tape[cursor]=(tape[cursor]+1)&255
        elif op=='-':
            tape[cursor]=(tape[cursor]-1)&255
        elif op==',':
            tape[cursor]=data[used] if used<len(data) else 0
            used+=used<len(data)
        elif op=='.':
            if len(out)==OUTPUT_LIMIT:
                raise BrainfuckError(f"Stopped at the {OUTPUT_LIMIT:,}-byte output limit.")
            out.append(tape[cursor])
        elif op=='[' and not tape[cursor]:
            pc=dst
        elif op==']' and tape[cursor]:
            pc=dst
        if not 0<=cursor<TAPE_LENGTH:
            raise BrainfuckError(f"Tape pointer out of bounds at position {pos+1}.")
        if trace and len(log)<24:
            log.append(TraceRow(pos+1,op,cursor,tape[cursor],previous_pc!=pc))
        pc+=1
    return Outcome(bytes(out),counter,cursor,used,tuple(log))

def display(outcome:Outcome)->str:
    if not outcome.output:
        shown="(no output)"
    else:
        # JSON quoting makes newlines and control bytes unambiguous.
        import json
        if all(32<=b<127 or b in (9,10,13) for b in outcome.output):
            shown=json.dumps(outcome.output.decode("ascii"))
        else:
            shown="hex "+" ".join(f"{b:02x}" for b in outcome.output)
    text=f"Brainfuck output: {shown}\nCompleted in {outcome.steps:,} instructions."
    if outcome.trace:
        rows=["Step | Source position | Instruction | Cell after step"]
        for i,(offset,op,pointer,value,jumped) in enumerate(outcome.trace,1):
            rows.append(f"{i} | {offset} | {op}"+(" (jump)" if jumped else "")+f" | cell {pointer} = {value}")
        if outcome.steps>len(outcome.trace):
            rows.append(f"Showing the first {len(outcome.trace)} steps of {outcome.steps}.")
        text+="\n\n"+"\n".join(rows)
    return text
