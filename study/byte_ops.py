from __future__ import annotations
"""Verified simple Brainfuck programs for explicit one- or two-byte operations."""
from dataclasses import dataclass
from itertools import product
import re

from brainfuck_core import run_program
from byte_multiply import program as multiply_program

@dataclass(frozen=True)
class Recipe:
    instruction_source:str
    size:int
    expected:object

RECIPES={
  "multiply":Recipe(multiply_program(),2,lambda a: bytes([(a[0]*a[1])%256])),
  "add":Recipe(",>,[<+>-]<.",2,lambda a: bytes([(a[0]+a[1])%256])),
  "subtract":Recipe(",>,[<->-]<.",2,lambda a: bytes([(a[0]-a[1])%256])),
  "reverse":Recipe(",>,.<.",2,lambda a: a[::-1]),
  "duplicate":Recipe(",..",1,lambda a: a*2),
}

_COMMAND=re.compile(
    r"^(?:please +)?(?:compile +brainfuck|write +(?:a +)?brainfuck(?: +program)?) +to +"
    r"(?:(?P<binary>add|subtract|multiply|reverse) +(?:the +)?(?:first +)?two +(input +)?bytes"
    r"|(?P<unary>duplicate) +(?:the +)?(?:first +)?(?:input +)?byte)[.!]?$",re.I)

def compile_recipe(name,*,verify_full=False):
    rec=RECIPES[name]
    boundary=(0,1,2,64,127,128,254,255)
    sweep=range(256) if verify_full else boundary
    tested=0
    for tup in product(sweep,repeat=rec.size):
        data=bytes(tup);want=rec.expected(data)
        got=run_program(rec.instruction_source,data).output
        if got!=want:
            raise ValueError(f"Offline byte check failed for {name}; no program returned.")
        tested+=1
    return rec.instruction_source,tested

def propose(q):
    if not (m:=_COMMAND.fullmatch(q.strip())):
        return None
    name=(m["binary"] or m["unary"]).lower()
    src,checks=compile_recipe(name)
    explanation={
      "add":"Reads two bytes and prints their sum modulo 256.",
      "multiply":"Reads two unsigned input bytes and prints their product modulo 256.",
      "subtract":"Reads two bytes and prints the first minus the second modulo 256.",
      "reverse":"Reads two bytes and prints them in reverse order.",
      "duplicate":"Reads one byte and prints it twice.",
    }[name]
    return f"{explanation} Verified on {checks} boundary inputs.\n\n```brainfuck\n{src}\n```"
