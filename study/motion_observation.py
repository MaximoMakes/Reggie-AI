from __future__ import annotations
"""Two useful inverse/observational cases, with signed displacement."""
from fractions import Fraction as Q
from math import sqrt
import re

def solve(facts,request):
    from multistep_physics import N,num,scaled,UNKNOWN
    direction=re.compile(rf"({N})\s*(km|m)\s+(north|south|east|west)\s+in\s+({N})\s*(s|seconds?|minutes?|min)\b",re.I)
    clauses=re.split(r"\bthen\b",facts,flags=re.I)
    asks_speed=bool(re.search(r"\baverage speed\b",request,re.I))
    asks_velocity=bool(re.search(r"\baverage velocity\b",request,re.I))
    if len(clauses)>1 and (asks_speed or asks_velocity) and direction.search(facts):
        if len(clauses)>6: return 'missing','Use no more than six labeled segments for this calculation.'
        x=y=distance=time=Q(0)
        notes=[]
        for i,clause in enumerate(clauses,1):
            matches=list(direction.finditer(clause))
            if len(matches)!=1:
                return 'missing',f'Give the distance, compass direction, and elapsed time for segment {i}.'
            measure,u,heading,duration,t=matches[0].groups()
            amount=Q(measure)*(1000 if u.lower()=='km' else 1)
            span=Q(duration)*(60 if t.lower().startswith('min') else 1)
            if amount<0 or span<=0: return 'missing','Use nonnegative distances and positive times for each segment.'
            heading=heading.lower()
            if heading=='north': y+=amount
            if heading=='south': y-=amount
            if heading=='east': x+=amount
            if heading=='west': x-=amount
            time+=span; distance+=amount
            notes.append(f'{num(amount)} m')
        total=re.compile(rf"\b(?:whole|total)\s+({N})\s*(s|seconds?|min|minutes?)\b",re.I)
        requested=scaled(total,request,{'min':60,'minute':60,'minutes':60})
        if requested is UNKNOWN or requested not in (None,time):
            return 'missing',f'The segments total {num(time)} s; clarify the different time in the question.'
        v=(x/time,y/time)
        answers=[]
        if asks_speed: answers.append(f'average speed = {num(distance/time)} m/s')
        if asks_velocity:
            if re.search(r'\bmagnitude\b',request,re.I):
                size=abs(v[0] or v[1]) if not all(v) else f'{sqrt(float(v[0]**2+v[1]**2)):.6g}'
                answers.append(f'magnitude of average velocity = {size} m/s')
                if bool(x)!=bool(y):
                    direction_word=('east' if x>0 else 'west') if x else ('north' if y>0 else 'south')
                    answers[-1]+=f' ({direction_word})'
            else:
                answers.append(f'average velocity = ({num(v[0])} east, {num(v[1])} north) m/s, using signed components')
        lines=f'Total distance = {" + ".join(notes)} = {num(distance)} m. Net displacement has components {num(x)} m east, {num(y)} m north. Both averages divide by total time, {num(time)} s.'
        out='; '.join(answers)
        return 'worked',out[0].upper()+out[1:]+'.\n'+lines
    if not re.search(r"\b(?:tram|train|cart|sled|bike|object)\b",facts,re.I) or not re.search(r"\bbrakes?\b.*\buntil it stops\b.*\b(?:stays parked|remains at rest|stays (?:stopped|still))\b",facts,re.I):
        return None
    if not re.search(r"\b(?:how far|distance travel(?:ed|led))\b",request,re.I): return None
    v=scaled(re.compile(rf"\b(?:moving|travel(?:ing|ling))\s+at\s+({N})\s*(m/s|km/h)\b",re.I),facts,{'km/h':Q(5,18)})
    a=scaled(re.compile(rf"\bbrakes?\s+at\s+(?:a constant\s+)?({N})\s*(m/s|cm/s)(?:²|\^?2)(?!\w)",re.I),facts,{'cm/s':Q(1,100)})
    elapsed=scaled(re.compile(rf"\b(?:t\s*=|after)\s*({N})\s*(s|seconds?|min|minutes?)\b",re.I),request,{'min':60,'minute':60,'minutes':60})
    if v in (None,UNKNOWN) or a in (None,UNKNOWN,Q(0)) or elapsed in (None,UNKNOWN) or elapsed<0:
        return 'missing','Give the initial speed, a positive braking-rate magnitude, and the elapsed time from the start of braking.'
    if a<0 and v<0: return 'missing','That signed acceleration would increase the speed in the stated direction. Give a braking magnitude or a sign opposite the velocity.'
    stop=abs(v/a); moving=min(stop,elapsed)
    total=(abs(v)+(abs(v)-abs(a)*moving))*moving/2
    extra=elapsed-moving
    return 'worked',(f'Distance = {num(total)} m.\n'
                     f'Time to stop = initial speed ÷ braking rate = {num(abs(v))}/{num(abs(a))} = {num(stop)} s.\n'
                     f'Use the average speed over {num(moving)} s of braking: ({num(abs(v))} + {num(abs(v)-abs(a)*moving)})/2 × {num(moving)} = {num(total)} m. '
                     +(f'It remains parked for the last {num(extra)} s, so those seconds add no distance.' if extra else 'The requested window does not extend beyond braking.'))
