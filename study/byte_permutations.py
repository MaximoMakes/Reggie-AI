from __future__ import annotations
"""Generate and verify finite byte permutations in the standalone Brainfuck VM."""
import re
from brainfuck_core import run_program

COMMAND=re.compile(r"^(?:please +)?(?:compile +brainfuck|write +(?:a +)?brainfuck(?: +program)?) +to +(?P<op>reverse|rotate) +(?:the first +)?(?P<n>[0-9]{1,4}) +(?:input +)?bytes?(?: +(?P<direction>left|right) +by +(?P<k>[0-9]{1,4})(?: +(?:byte|bytes|position|positions))?)?[.!]?$",re.I)

def compile_permutation(order):
    n=len(order)
    if not 1<=n<=64 or sorted(order)!=list(range(n)):
        raise ValueError("A fixed permutation must cover each of 1–64 bytes exactly once.")
    source=[",>"*(n-1),","]
    pos=n-1
    for dest in order:
        source.extend(((">" if dest>pos else "<")*abs(dest-pos),"."))
        pos=dest
    src="".join(source)
    # Symbolic I/O pass: tape holds unique input IDs instead of byte values,
    # verifying the path for arbitrary bytes, not a few particular examples.
    pos=read=0; tape={}; writes=[]
    for op in src:
        if op==",": tape[pos]=read;read+=1
        elif op==">": pos+=1
        elif op=="<": pos-=1
        elif op==".": writes.append(tape.get(pos))
        else: raise ValueError("Unexpected opcode in permutation.")
        if not 0<=pos<n: raise ValueError("Pointer left the expected input range.")
    if read!=n or writes!=list(order):
        raise ValueError("The generated program failed its symbolic byte-order check.")
    fixtures=(bytes(range(n)),bytes((255-i*5)%256 for i in range(n)),bytes((0,255,0,128)[i%4] for i in range(n)))
    for f in fixtures:
        if run_program(src,f).output!=bytes(f[i] for i in order):
            raise ValueError("The generated program failed the offline interpreter check.")
    return src

def propose(q):
    if not (m:=COMMAND.fullmatch(q.strip())): return None
    op=m["op"].lower(); n=int(m["n"])
    if not 1<=n<=64: return "Choose a fixed count from 1 to 64 input bytes. I didn’t generate a program."
    direction=m["direction"]
    if op=="reverse":
        if direction: return "Specify either reverse or rotate, not both."
        order=list(reversed(range(n))); desc=f"Reverses exactly {n} input byte{'s' if n!=1 else ''}."
    else:
        if not direction: return "Which direction and how many positions should the bytes rotate?"
        k=int(m["k"]); shift=(k if direction.lower()=="left" else -k)%n
        order=list(range(shift,n))+list(range(shift))
        desc=f"Rotates exactly {n} input byte{'s' if n!=1 else ''} {direction.lower()} by {k}."
    try: src=compile_permutation(order)
    except ValueError as exc: return f"No verified Brainfuck program: {exc}"
    return f"{desc} This works on bytes, not Unicode characters. Byte order verified symbolically and in the offline interpreter.\n\n```brainfuck\n{src}\n```"
