from __future__ import annotations
"""Sequential one-dimensional motion with explicit phase boundaries."""
from fractions import Fraction as Q
import re

def solve(facts,request,targets,givens):
    # Imported lazily so the original one-stage module does not depend on
    # a second copy of physics units, conditions, or graph rules.
    from multistep_physics import (
        ACCEL,DURATION,AFTER,N,UNKNOWN,scaled,num
    )
    pieces=re.split(r"\bthen\b",facts,flags=re.I)
    if len(pieces)==1: return None
    if not 2<=len(pieces)<=4:
        return 'missing','Give two to four clearly separated motion intervals.'
    durations={'min':60,'minute':60,'minutes':60}
    a_units={'cm/s':Q(1,100)}
    brake=re.compile(rf"^\s*(?:it\s+)?brakes?\s+at\s*({N})\s*(m/s|cm/s)(?:²|\^?2)(?!\w)",re.I)
    # Explicit state is needed for a transition. A missing initial speed
    # or a missing subsequent duration cannot silently become zero.
    u=givens['u']
    if u in (None,UNKNOWN): return 'missing','Give a single initial velocity before the first interval.'
    m=givens['m']
    if m not in (None,UNKNOWN) and m<=0: return 'missing','Mass must be positive.'
    current=u
    elapsed=Q(0)
    displacement=Q(0)
    distance=Q(0)
    steps=[]
    end_after=scaled(AFTER,request,durations)
    if end_after is UNKNOWN: return 'missing','Which elapsed time do you want to evaluate?'
    if 'F' in targets: return 'missing','Net force depends on the interval; specify which interval you mean.'
    for i,piece in enumerate(pieces,1):
        if i>1 and not re.match(r"\s*(?:it\s+)?(?:accelerates?|coasts?|brakes?)\b",piece,re.I):
            return 'missing',f'State how the object moves in interval {i}: constant acceleration, braking, or coasting.'
        duration=scaled(DURATION,piece,durations)
        if duration in (None,UNKNOWN) or duration<=0:
            return 'missing',f'Give one positive duration for interval {i}.'
        a=scaled(ACCEL,piece,a_units)
        if i>1:
            coast=bool(re.match(r"\s*(?:it\s+)?coasts?\b",piece,re.I))
            if coast:
                if a not in (None,Q(0)) or re.search(r"\b(?:uphill|downhill|friction|resistance)\b",piece,re.I):
                    return 'missing',f'Coasting is not enough to infer constant speed in interval {i}; give its acceleration.'
                a=Q(0)
            elif re.match(r"\s*(?:it\s+)?brakes?\b",piece,re.I):
                match=brake.match(piece)
                if match is None: return 'missing',f'Give the braking acceleration for interval {i}.'
                a=Q(match[1])*a_units.get(match[2].lower(),Q(1))
                if not current or not a or a*current>0:
                    return 'missing',f'The signed acceleration for interval {i} does not describe slowing the given initial velocity.'
                if current*(current+a*duration)<0:
                    return 'missing',f'The cart would reach rest before interval {i} ends. Tell me whether it stays stopped or reverses after that.'
        if a in (None,UNKNOWN):
            return 'missing',f'Give the signed acceleration for interval {i}, or explicitly say it coasts at constant speed.'
        v=current+a*duration
        dx=(current+v)*duration/2
        segment=abs(dx)
        if current*v<0:
            turn=-current/a
            segment=abs(current*turn/2)+abs(v*(duration-turn)/2)
        elapsed+=duration
        displacement+=dx
        distance+=segment
        steps.append(f"Interval {i}: v = {num(current)} + ({num(a)})({num(duration)}) = {num(v)} m/s; Δx = ({num(current)} + {num(v)}) × {num(duration)}/2 = {num(dx)} m."
                     + (f" It reverses here, so distance for this interval is {num(segment)} m." if current*v<0 else ""))
        current=v
    if end_after is not None and end_after!=elapsed:
        return 'missing',f"The described intervals total {num(elapsed)} s. This route reports the final state after all intervals; give the intervals up to the requested time."
    values={'v':f'{num(current)} m/s','speed':f'{num(abs(current))} m/s',
            's':f'{num(displacement)} m','d':f'{num(distance)} m'}
    labels={'v':'final velocity','speed':'final speed','s':'displacement','d':'total distance','K':'kinetic energy','p':'momentum'}
    if 'K' in targets and m not in (None,UNKNOWN):
        energy=m*current*current/2
        values['K']=f'{num(energy)} J'
        steps.append(f"Use the final velocity in K = mv²/2: {num(m)} × ({num(current)})²/2 = {num(energy)} J.")
    if 'p' in targets and m not in (None,UNKNOWN):
        values['p']=f'{num(m*current)} kg·m/s'
        steps.append(f"Use the final velocity in p = mv: {num(m)} × {num(current)} = {num(m*current)} kg·m/s.")
    out='; '.join(f'{labels[k]} = {values[k]}' for k in targets if k in values)
    if not out: return 'missing','\n'.join(steps)+"\nGive the object's mass for the requested quantity."
    if 's' in targets or 'd' in targets:
        steps.append(f'Total displacement adds the signed intervals: {num(displacement)} m. Total distance adds the path lengths: {num(distance)} m.')
    if any(k not in values for k in targets): steps.append("Give the object's mass for the remaining quantity.")
    return 'worked',out[0].upper()+out[1:]+'.\n'+'\n'.join(steps)
