from __future__ import annotations
"""Bounded exact notation and decimal approximation for e^(kx) intervals."""
from decimal import Decimal, localcontext
from fractions import Fraction
import re

_COEF=re.compile(r"^(?:e\s*\^\s*\(\s*(?P<k>[+-]?(?:\d{1,2}(?:/\d{1,2})?)?)\s*\*?\s*x\s*\)|e\s*\^\s*x)$")
_NUM=r"[+-]?\d{1,2}(?:/\d{1,2})?"
_LOG=re.compile(rf"^ln\s*(?:\(\s*(?P<a>{_NUM})\s*\)|\s+(?P<b>{_NUM}))$",re.I)

def dec(f):
    return Decimal(f.numerator)/Decimal(f.denominator)

def bound(q):
    q=q.strip().lower()
    if re.fullmatch(_NUM,q):
        x=Fraction(q)
        if abs(x)<=8:
            return str(x),dec(x),x,None
    if m:=_LOG.fullmatch(q):
        z=Fraction(m['a'] or m['b'])
        if Fraction(1,100)<=z<=100:
            if z==1:
                return "0",Decimal(0),Fraction(0),None
            return f"ln {z}",dec(z).ln(),None,z
    return None

def exponent_at(k,endpoint):
    label,_,value,logarithm=endpoint
    if logarithm is not None:
        if k.denominator==1:
            return str(logarithm**k.numerator),logarithm**k.numerator
        return f"({logarithm})^({k})",None
    arg=k*value
    if arg==0:
        return "1",Fraction(1)
    return ("e" if arg==1 else f"e^({arg})"),None

def solve(expr,left,right,*,approximate=False):
    if not (m:=_COEF.fullmatch(expr.strip().lower())):
        return None
    k=Fraction({"": "1",None:"1","+":"1","-":"-1"}.get(m["k"],m["k"]))
    if abs(k)>8 or k.denominator>12:
        return None
    with localcontext() as ctx:
        ctx.prec=40
        for endpoint in (left,right):
            log=_LOG.fullmatch(endpoint.strip())
            if log and Fraction(log["a"] or log["b"])<=0:
                return "There is no real average on that interval: the natural logarithm of a nonpositive number is undefined."
        a,b=bound(left),bound(right)
        if a is None or b is None:
            return None
        if a[1]==b[1]:
            return "The average needs an interval of nonzero length."
        a,b=sorted((a,b),key=lambda x:x[1])
        text_width=(b[0] if not a[1] else f"({b[0]} − ({a[0]}))") if a[2] is None or b[2] is None else str(b[2]-a[2])
        if k==0:
            return "Average value: 1. This function is the constant e⁰ = 1."
        l,lv=exponent_at(k,a)
        r,rv=exponent_at(k,b)
        numerator=f"({r} − ({l}))" if lv is None or rv is None else str(rv-lv)
        if lv is not None and rv is not None:
            integral=str((rv-lv)/k)
            mean=f"{integral}/({text_width})"
        elif k==1:
            integral=numerator
            mean=integral if text_width=="1" else f"{integral}/({text_width})"
        else:
            integral=f"{numerator}/({k})"
            mean=f"{numerator}/(({k}) × {text_width})"
        nk=dec(k)
        number=((nk*b[1]).exp()-(nk*a[1]).exp())/(nk*(b[1]-a[1]))
        extra=(f" ≈ {number:.6g}" if approximate else "")
        return (f"Average value: {mean}{extra}.\n"
                f"1. Use the antiderivative e^(({k})x)/({k}).\n"
                f"2. Subtract its values at {b[0]} and {a[0]}: {integral}.\n"
                f"3. Divide by the interval length, {text_width}.")
