from __future__ import annotations
"""Compute the energy lost from independently specified height and final speed."""
from fractions import Fraction as Q
import re

def solve(facts,request):
    from multistep_physics import N,MASS,UNKNOWN,scaled
    if not (re.search(r"\b(?:how much|find|calculate|determine)\b",request,re.I)
        and re.search(r"\b(?:energy|work)\b.{0,45}\bfriction\b|\bfriction\b.{0,45}\b(?:work|energy)\b",request,re.I)
        and re.search(r"\b(?:removed?|loss|lost|dissipate[ds]?)\b",request,re.I)):
        return None
    if not re.search(r"\b(?:crate|cart|block|sled|object)\b",facts,re.I): return None
    high=re.compile(rf"({N})\s*(m|cm)\s+(?:high|of vertical (?:height|drop))\b",re.I)
    bottom=re.compile(rf"\b(?:reaches?|arrives? at)\s+the bottom at\s+({N})\s*(m/s|km/h)\b",re.I)
    height=scaled(high,facts,{'cm':Q(1,100)})
    final=scaled(bottom,facts,{'km/h':Q(5,18)})
    m=scaled(MASS,facts,{'g':Q(1,1000)})
    if height is None and final is None: return None
    if any(v in (None,UNKNOWN) for v in (height,final,m)) or m<=0 or height<0 or final<0:
        return 'missing','Give one positive mass, the vertical drop, and the speed at the bottom.'
    if not re.search(r"\b(?:from rest|starts? at rest|initially at rest)\b",facts,re.I):
        return 'missing','Give the initial speed as well as the final speed so I can determine the kinetic energy change.'
    if re.search(r"\b(?:motor|spring|pull(?:ed|s)?|push(?:ed|es)?|other work|applied force)\b",facts,re.I):
        return 'missing','Give the work by the other force before attributing the energy difference to friction.'
    g=scaled(re.compile(rf"\bg\s*=\s*({N})\s*(m/s)(?:²|\^?2)(?!\w)"),facts,{})
    if g is UNKNOWN or g is not None and g<=0: return 'missing','Give one positive value of g.'
    if g is None: g=Q('9.81')
    released=m*g*height
    gained=m*final**2/2
    loss=released-gained
    if loss<0: return 'missing','The final kinetic energy exceeds the available gravitational energy. Check the numbers or specify what supplied additional energy.'
    f=lambda x:f'{float(x):.6g}'
    return 'worked',(f'Energy removed by friction = {f(loss)} J, assuming friction is the only loss.\n'
      f'1. Gravity releases mgh = {f(m)} × {f(g)} × {f(height)} = {f(released)} J.\n'
      f'2. From rest, the kinetic energy gain is mv²/2 = {f(m)} × {f(final)}²/2 = {f(gained)} J.\n'
      f'3. Friction removes the difference: {f(released)} − {f(gained)} = {f(loss)} J.')
