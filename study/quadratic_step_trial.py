from __future__ import annotations
"""Bounded real solution-set comparison for explicitly pasted quadratic equations."""
from fractions import Fraction as F
from worked_polynomial import parse,add
from exact_equations import roots,check,label
import re

HEAD=re.compile(r"check my quadratic work *:",re.I)
MARK=re.compile(r"^([1-8])\.( +)")
HELP="Paste 2–8 equations in x after “Check my quadratic work:”, one equation per line. Include the original. This checks real solutions with no variable denominators or extra domain restrictions."

def equation(line):
    a,_,b=line.partition('=')
    if not a.strip() or not b.strip() or '=' in b:
        raise ValueError("Expected a single equality")
    left,right=(parse(side.strip())[1] for side in (a,b))
    if any(k>2 for p in (left,right) for k in p):
        raise ValueError("Degree above two")
    return add(left,right,-1)

def signature(p):
    rr=roots(p)
    if rr is None:
        return ('all',())
    if any(b for a,b,d in rr):
        # Over the rationals a degree-two equation with irrational roots is
        # irreducible. It shares a real root with another quadratic only if
        # their monic polynomials match.
        return ('irrational',tuple(p.get(i,F(0))/p[2] for i in (0,1)))
    return ('finite',tuple(sorted(a for a,b,d in rr)))

def counterexample(before,after):
    a,b=roots(before),roots(after)
    if a is None or b is None:
        # At most two roots can satisfy a nonzero polynomial of degree two.
        pool=[(F(i),F(0),0) for i in range(3)]
    else:
        pool=[*a,*b]
    for root in pool:
        left=check(before,root)==0
        right=check(after,root)==0
        if left!=right:
            return label(*root),left
    raise AssertionError("Different solution sets must differ on a witness")

def command(text):
    if not isinstance(text,str) or not (h:=HEAD.match(text.lstrip())):
        return None
    body=text.lstrip()[h.end():].strip()
    lines=body.splitlines()
    if len(body)>780 or not 2<=len(lines)<=8:
        return 'missing',HELP
    marks=[MARK.match(l.strip()) for l in lines]
    if any(marks):
        if not all(m and int(m[1])==i for i,m in enumerate(marks,1)):
            return 'missing',"Number the lines in order, starting at 1. "+HELP
        lines=[l.strip()[m.end():] for l,m in zip(lines,marks)]
    prev=None
    for i,line in enumerate(lines,1):
        try:
            this=equation(line)
        except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
            return 'missing',f"I couldn’t verify line {i}. Use one polynomial equation in x of degree at most two, without variable denominators or restrictions."
        if prev is not None and signature(prev)!=signature(this):
            x,before=counterexample(prev,this)
            part=f"works in line {i-1} but not line {i}" if before else f"works in line {i} but not line {i-1}"
            return 'worked',f"The first change is on line {i}. x = {x} {part}. Recheck the operation between those lines."
        prev=this
    return 'worked',"Each line has the same real solution set as the previous line. I checked equivalence, not whether the last line lists all answers explicitly."
