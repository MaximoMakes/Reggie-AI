from __future__ import annotations
"""Opt-in compiler lab. Existing Brainfuck commands and limits are untouched."""
import re
from bf_rgbf import BytecodeError,execute
CMD=re.compile(r"^(?P<verb>compile|run) with brainfuck compiler\s*:\s*(?P<body>.*)$",re.I|re.S)
FENCE=re.compile(r"^\x60\x60\x60(?:bf|brainfuck)?[ \t]*\r?\n(.*?)\r?\n\x60\x60\x60[ \t]*$",re.I|re.S)

def request(q,raw_input,brainfuck_error):
    if not isinstance(q,str) or not 22<=len(q)<=9220:
        return None
    m=CMD.fullmatch(q.strip())
    if not m:
        return None
    try:
        body=m['body'].strip()
        raw=raw_input(body)
        if raw and m['verb'].casefold()=='compile':
            return "Brainfuck compiler lab: compile does not take input data; use Run with Brainfuck compiler for execution."
        data=b''
        if raw is not None:
            body,data=raw
        if match:=FENCE.fullmatch(body):
            body=match[1]
        # Compile the pinned Brainfuck compiler itself lazily. Its Python
        # bootstrap only runs it; it does not map the user's brackets.
        from bf_self_compiler import compile_bf
        receipt,rows,spent,offsets=compile_bf(body)
        pairs=sum(op==91 for op,_ in rows)
        header=f"Brainfuck compiler lab: {len(rows)} instructions, {pairs} matched loop pairs. The compiler ran as Brainfuck and emitted RGBF v1."
        if m['verb'].casefold()=='compile':
            return header+" Not executed.\nBytecode (hex): "+receipt.hex(' ')
        result=execute(receipt,data)
        return header+f"\nBrainfuck output bytes: {list(result.output)}\nCompleted in {result.steps:,} instructions."
    except (BytecodeError,brainfuck_error) as exc:
        return "Brainfuck compiler lab: "+str(exc)+". No output from an unfinished program is shown."
