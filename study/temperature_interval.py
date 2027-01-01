from __future__ import annotations
"""Exact conversions for differences; do not mistake temperature changes for absolute readings."""
from fractions import Fraction as F
import re
N=r"[+−-]?\d{1,7}(?:\.\d{1,7}|/\d{1,7})?"
U=r"(?:°\s*[CF]|degrees?\s*(?:[CF]\b|Celsius|Fahrenheit)|deg\s*[CF]|Celsius|Fahrenheit|kelvins?\b|K\b)"
CHANGE=r"(?:a\s+)?(?:signed\s+)?(?:temperature\s+)?(rise|increase|decrease|drop|change|difference|interval)\s+(?:of\s+)?"
END=r"(?:\s+(?:as|to|in)\s+)(?:a\s+(?:temperature\s+)?(?:change|difference|interval)\s+in\s+)?"
CONVERT=re.compile(rf"^\s*(?:please\s+)?(?:convert|express|convert the|what is)\s+{CHANGE}({N})\s*({U}){END}({U})\s*[.?!]?\s*$",re.I)
ABSOLUTE=re.compile(rf"^\s*(?:please\s+)?(?:convert|express)\s+((?:an?\s+)?absolute(?:\s+temperature)?(?:\s+of)?\s+)?({N})\s*({U})\s+(?:to|in|as)\s+({U})\s*[.?!]?\s*$",re.I)
BARE=re.compile(rf"^\s*(?:please\s+)?(?:convert|express)\s+({N})\s+degrees?\s+(?:to|in|as)\s+({U})\s*[.?!]?\s*$",re.I)
ALTERNATE=re.compile(rf"^\s*(?:please\s+)?(?:convert|express)\s+({N})\s*({U})\s+(?:of\s+)?(?:temperature\s+)?(rise|increase|decrease|drop|change|difference|interval){END}({U})\s*[.?!]?\s*$",re.I)
K0=F("273.15")

def units(s):
    normalized=re.sub(r"\s+", "",s).lower()
    if normalized in {"k","kelvin","kelvins"}:return "K"
    if normalized.endswith("c") or normalized.endswith("celsius"):return "°C"
    return "°F"

def fnum(s):return F(s.replace("−","-"))

def fmt(n):
    if n.denominator==1:return str(n.numerator)
    s=f"{float(n):.6f}".rstrip("0").rstrip(".")
    return s if F(s)==n else f"{n} (≈ {s})"

def solve(q):
    if not isinstance(q,str) or not 4<=len(q)<=135 or "\n" in q:return None
    query=q.strip()
    hit=CONVERT.fullmatch(query)
    alt=ALTERNATE.fullmatch(query) if hit is None else None
    if hit or alt:
        direction,number,start,end=hit.groups() if hit else (alt[3],alt[1],alt[2],alt[4])
        try: v=fnum(number)
        except ZeroDivisionError:return "missing","The temperature change has a zero denominator."
        direction=direction.casefold()
        if direction in {"rise","increase","decrease","drop"} and v<0:
            return "missing","Do you mean a signed temperature change, or a positive magnitude with a direction? Specify one, not both."
        a,b=units(start),units(end)
        k=v*F(5,9) if a=="°F" else v
        value=k*F(9,5) if b=="°F" else k
        descriptor=("decrease" if direction in {"drop","decrease"} else "increase" if direction in {"rise","increase"} else "change")
        proof=("Multiply by 5/9." if a=="°F" and b!="°F" else "Multiply by 9/5." if b=="°F" and a!="°F" else "The interval has the same numeric size on these scales.")
        return "worked",f"Temperature {descriptor}: {fmt(v)} {a} = {fmt(value)} {b}. {proof} This is a difference, so no offset is added."
    if m:=ABSOLUTE.fullmatch(query):
        try: v=fnum(m[2])
        except ZeroDivisionError:return "missing","The stated temperature has a zero denominator."
        a,b=units(m[3]),units(m[4])
        k=v if a=="K" else v+K0 if a=="°C" else (v-32)*F(5,9)+K0
        if k<0:return "missing","That is below absolute zero. Check the value and scale, or state that you mean a temperature change."
        if m[1]:
            c=k-K0
            value=k if b=="K" else c if b=="°C" else c*F(9,5)+32
            return "worked",f"Absolute temperature: {fmt(v)} {a} = {fmt(value)} {b}."
        return None  # Keep proven original conversion behavior for valid absolute temperatures.
    if BARE.fullmatch(query):
        return "missing","What is the starting scale, Celsius or Fahrenheit? “Degrees” alone is ambiguous."
    return None
