from __future__ import annotations
"""Bounded real-domain average-value lesson for elementary functions."""
from fractions import Fraction
import re

_POW=re.compile(r"x\s*\^\s*\(\s*(?P<p>[+-]?\d{1,2})\s*/\s*(?P<q>[1-9]\d?)\s*\)")
_ROOT=re.compile(r"(?:(?:sqrt|root)\(\s*x\s*\)|√\s*(?:\(\s*x\s*\)|x))")
_EXP=re.compile(r"(?:e\s*\^\s*x|exp\(\s*x\s*\))")

def integer_root(n,q):
    lo,hi=0,n+1
    while hi-lo>1:
        m=(lo+hi)//2
        if m**q<=n:
            lo=m
        else:
            hi=m
    return lo if lo**q==n else None

def exact_power(x,r):
    p,q=r.numerator,r.denominator
    u,qden=integer_root(abs(x.numerator),q),integer_root(x.denominator,q)
    if u is None or qden is None:
        return None
    root=Fraction(-u if x<0 else u,qden)
    return root**p

def power_at(x,r):
    result=exact_power(x,r)
    return str(result) if result is not None else f"({x})^({r})"

def average_elementary(expr,a,b):
    expr=expr.strip().lower()
    if not (type(a) is Fraction and type(b) is Fraction and a<b):
        return None
    width=b-a
    if _EXP.fullmatch(expr):
        exp=lambda t:"1" if not t else "e" if t==1 else f"e^({t})"
        difference=f"{exp(b)} − {exp(a)}"
        mean=difference if width==1 else f"({difference})/({width})"
        return f"Average value: {mean}.\n1. An antiderivative of eˣ is eˣ.\n2. Evaluate it at {b} and {a}: {difference}.\n3. Divide by the interval length, {width}."
    if _ROOT.fullmatch(expr):
        r=Fraction(1,2)
    elif m:=_POW.fullmatch(expr):
        r=Fraction(int(m["p"]),int(m["q"]))
    else:
        return None
    if (r.denominator>9 or abs(r.numerator)>10 or r<=0
            or max(abs(a),abs(b))>100):
        return None
    if a<0 and r.denominator%2==0:
        return f"The real-valued average is undefined: x^({r}) is not real for negative x in this interval."
    t=1+r
    fa,fb=exact_power(a,t),exact_power(b,t)
    denom=t*width
    mean=str((fb-fa)/denom) if fa is not None and fb is not None else f"({power_at(b,t)} − ({power_at(a,t)}))/({denom})"
    return (f"Average value: {mean}.\n"
            f"1. Use the power rule: an antiderivative of x^({r}) is x^({t})/({t}).\n"
            f"2. Evaluate at {b} and {a}: [{power_at(b,t)} − ({power_at(a,t)})]/({t}).\n"
            f"3. Divide by the interval length, {width}.")
