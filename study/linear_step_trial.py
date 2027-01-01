from __future__ import annotations
"""Exact prototype: identify first change of solution set in 1-variable linear work.
No app integration and no guessing of steps from prose.
"""
import re
from worked_polynomial import parse,add,value
from fractions import Fraction

def signature(line):
    left,sep,right=line.partition('=')
    if not sep or '=' in right:
        raise ValueError('Give one equation per line.')
    a,b=parse(left.strip())[1],parse(right.strip())[1]
    if any(k>1 for terms in (a,b) for k in terms):
        raise ValueError('Only linear x terms are supported in this check.')
    p=add(a,b,-1)
    if p.get(1):
        return ('point',-p.get(0,Fraction(0))/p[1]),p
    return ('none' if p else 'all',None),p

def first_change(lines):
    if not 2<=len(lines)<=8:
        return ('help',None,None)
    first,p=signature(lines[0])
    for i,line in enumerate(lines[1:],1):
        try: next_set,q=signature(line)
        except (ValueError,SyntaxError,ZeroDivisionError):
            return ('unsupported',i+1,None)
        if next_set!=first:
            for sig,other in [(first,q),(next_set,p)]:
                x=sig[1]
                if x is not None and value(other,x)!=0:
                    return ('change',i+1,x)
            if first[0]=='all' or next_set[0]=='all':
                return ('change',i+1,next(x for x in (Fraction(0),Fraction(1)) if (value(p,x)==0)!=(value(q,x)==0)))
            return ('change',i+1,None)
        first,p=next_set,q
    return ('same',None,None)


HEAD=re.compile(r"check my linear work *:",re.I)
MARK=re.compile(r"^([1-8])\.( +)")
HELP="Paste two to eight equations in x after “Check my linear work:”, one equation per line. Keep the original as line 1."

def command(text):
    if not isinstance(text,str):
        return None
    hit=HEAD.match(text.lstrip())
    if hit is None:
        return None
    body=text.lstrip()[hit.end():]
    if len(body)>800:
        return 'missing',HELP
    lines=body.strip().splitlines()
    if not 2<=len(lines)<=8:
        return 'missing',HELP
    has_labels=[MARK.match(l.strip()) for l in lines]
    if any(has_labels):
        if not all(m and int(m[1])==i for i,m in enumerate(has_labels,1)):
            return 'missing',"Number the lines in order, starting with 1. "+HELP
        lines=[l.strip()[m.end():] for l,m in zip(lines,has_labels)]
    try: kind,i,x=first_change(lines)
    except (ValueError,SyntaxError,ZeroDivisionError):
        return 'missing',"I couldn’t verify line 1. Use a linear equation in x with no variable denominator."
    if kind=='unsupported':
        return 'missing',f"I couldn’t verify line {i}. Check that it contains one linear equation in x with no variable denominator."
    if kind=='same':
        return 'worked',"Each line has the same solution set as the previous one. I checked equivalence, not whether the last line is fully solved."
    if x is None:
        return 'worked',f"Line {i} changes the solution set."
    prev,_=signature(lines[i-2]); nxt,_=signature(lines[i-1])
    satisfies_before=prev[0]=='all' or prev==('point',x)
    direction=f"works in line {i-1} but not line {i}" if satisfies_before else f"works in line {i} but not line {i-1}"
    return 'worked',f"The first change is on line {i}. x = {x} {direction}. Recheck the operation between those two lines."
