from __future__ import annotations
"""Worked gravity-to-kinetic transfer for a known drop and known losses."""
from fractions import Fraction as Q
import math
import re

def solve(facts,request):
    from multistep_physics import N,MASS,UNKNOWN,scaled,num
    if not re.search(r"\b(?:kinetic energy|speed at the bottom|final speed)\b",request,re.I):
        return None
    if not re.search(r"\b(?:sled|cart|object|block)\b",facts,re.I):
        return None
    drops=re.findall(rf"\b(?:drops?|descends?|falls?)\s+({N})\s*(m|cm)\s+vertically\b|\b(?:vertical drop|vertical height loss)\s*(?:is|of|=|:)?\s*({N})\s*(m|cm)\b",facts,re.I)
    if len(drops)!=1: return None
    if not re.search(r"\b(?:from rest|starts? at rest|initially at rest)\b",facts,re.I):
        return 'missing','Give the starting speed; initial kinetic energy contributes to the energy at the bottom.'
    if re.search(r"\b(?:motor|spring|push(?:es|ed)?|pulled|added work|applied force)\b",facts,re.I):
        return 'missing','Give the work done by the additional force as well as the drop and losses.'
    n,u,n1,u1=drops[0]
    h=Q(n or n1)*({'cm':Q(1,100)}.get((u or u1).lower(),1))
    m=scaled(MASS,facts,{'g':Q(1,1000)})
    if m in (None,UNKNOWN) or m<=0: return 'missing','Give one positive mass for the object.'
    if h<0: return 'missing','For this calculation, enter a positive vertical drop.'
    gvals=re.findall(rf"\b(?:g|gravitational acceleration)\s*(?:is|=|of)\s*({N})\s*m/s(?:²|\^?2)(?!\w)",facts,re.I)
    if len(gvals)>1 or re.search(r"\b(?:moon|mars|another planet)\b",facts,re.I) and not gvals:
        return 'missing','Give one local value for the gravitational acceleration.'
    g=Q(gvals[0]) if gvals else Q('9.81')
    if g<=0: return 'missing','Give a positive magnitude for the gravitational acceleration.'
    losses=re.findall(rf"\b(?:friction (?:dissipates|removes)|loses)\s+({N})\s*(kJ|J)\b",facts,re.I)
    if len(losses)>1: return 'missing','Give a single total energy loss for the descent.'
    if losses:
        number,unit=losses[0]
        diss=Q(number)*(1000 if unit.lower()=='kj' else 1)
        if diss<0: return 'missing','Give the energy dissipated as a nonnegative amount.'
    elif re.search(r"\b(?:no friction|negligible friction|frictionless|without friction|neglect(?:ing)? friction|ignore friction)\b",facts,re.I) and not re.search(r"\b(?:unknown friction|friction of unknown|friction is unknown)\b",facts,re.I):
        diss=Q(0)
    else:
        return 'missing','Give the energy dissipated by friction (or say it is negligible). The vertical drop alone determines the gravitational energy lost, not the kinetic energy gained.'
    potential=m*g*h
    k=potential-diss
    if k<0:
        return 'missing','The claimed energy loss exceeds the gravitational energy released. From rest this cannot reach the bottom under the stated assumptions.'
    speed=math.sqrt(float(2*k/m))
    f=lambda x:f'{float(x):.6g}'
    return 'worked',(f"Kinetic energy = {f(k)} J; speed ≈ {speed:.6g} m/s.\n"
      f"1. The drop releases mgh = {f(m)} kg × {f(g)} m/s² × {f(h)} m = {f(potential)} J.\n"
      f"2. It starts from rest, so K at the bottom = mgh − energy dissipated = {f(potential)} − {f(diss)} = {f(k)} J.\n"
      f"3. Solve K = mv²/2 for speed: v = √(2K/m) ≈ {speed:.6g} m/s.")
