from __future__ import annotations
"""Conservative worked equations for one-dimensional motion and one DC resistor."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from typed_formula import parse_qty
from motion_phases import solve as solve_phases
from energy_transfer import solve as gravity_transfer
from motion_observation import solve as observed_motion
from energy_inverse import solve as energy_inverse

N=r"[+-]?\d{1,5}(?:\.\d{1,5})?"
MASS=re.compile(rf"(?<![\d.])({N})\s*(kg|g)\b",re.I)
VELOCITY=re.compile(rf"\b(?:start(?:s|ing)?\s+(?:at|with)|initial velocity\s*(?:is|of|=|:)?|initially\s+(?:moves|travels)\s+at)\s+({N})\s*(m/s|km/h)\b(?!\s*(?:\^?2|²))",re.I)
REST=re.compile(r"\b(?:start\w* from rest|starts? at rest|initially at rest|initially stationary|starts? stationary)\b",re.I)
ACCEL=re.compile(rf"\b(?:accelerates?\s+at|(?:constant\s+)?acceleration\s*(?:of|is|=|:)?)\s*({N})\s*(m/s|cm/s)(?:²|\^?2)(?!\w)",re.I)
DURATION=re.compile(rf"\b(?:for|over|during)\s+({N})\s*(s|seconds?|min|minutes?)\b",re.I)
AFTER=re.compile(rf"\bafter\s+({N})\s*(s|seconds?|min|minutes?)\b",re.I)
VOLTAGE=re.compile(rf"(?<![\d.])({N})\s*(mV|V|volts?)\b",re.I)
CURRENT=re.compile(rf"(?<![\d.])({N})\s*(mA|A|amps?|amperes?)\b",re.I)
RESIST=re.compile(rf"(?<![\d.])({N})\s*(kΩ|Ω|kilohms?|ohms?)\b",re.I)
ASK=re.compile(r"\b(?:find|calculate|determine|how (?:far|much)|what (?:is|are|was|were))\b",re.I)

@dataclass(frozen=True)
class Rule:
    destination:str
    args:tuple[str,...]
    label:str
    operation:object

MOTION={
 "v":Rule("v",("u","a","t"),"v = u + at",lambda u,a,t:u+a*t),
 "s":Rule("s",("u","v","t"),"Δx = (u + v)t/2",lambda u,v,t:(u+v)*t/2),
 "K":Rule("K",("m","v"),"K = mv²/2",lambda m,v:m*v*v/2),
 "F":Rule("F",("m","a"),"F = ma",lambda m,a:m*a),
 "p":Rule("p",("m","v"),"p = mv",lambda m,v:m*v),
}
CIRCUIT={
 "R":Rule("R",("V","I"),"R = V/I",lambda v,i:v/i),
 "I":Rule("I",("V","R"),"I = V/R",lambda v,r:v/r),
 "P":Rule("P",("V","I"),"P = VI",lambda v,i:v*i),
 "E":Rule("E",("P","t"),"E = Pt",lambda p,t:p*t),
 "Q":Rule("Q",("I","t"),"Q = It",lambda i,t:i*t),
}
LABEL={
 'u':('initial velocity','m/s'),'a':('acceleration','m/s²'),'t':('elapsed time','s'),
 'm':('mass','kg'),'v':('final velocity','m/s'),'s':('displacement','m'),
 'd':('total distance','m'),'K':('kinetic energy','J'),'F':('net force','N'),
 'p':('momentum','kg·m/s'),'V':('voltage across the resistor','V'),
 'R':('resistance','Ω'),'I':('current','A'),'P':('power','W'),
 'E':('energy dissipated','J'),'Q':('charge','C'),
}
UNKNOWN=object()

def num(x): return str(x).replace('-','−')

def scaled(p,text,multipliers):
    matches=p.findall(text)
    if not matches: return None
    values={Q(n)*multipliers.get(unit.lower(),Q(1)) for n,unit in matches}
    return values.pop() if len(values)==1 else UNKNOWN

def solve_for(targets,givens,rules):
    values={k:v for k,v in givens.items() if v is not None}
    steps=[]
    missing=set()
    def obtain(key,trail=()):
        if key in trail: raise ValueError("Cyclic equation dependency")
        if key in values:
            if values[key] is UNKNOWN:
                missing.add(key)
                return None
            return values[key]
        if key not in rules:
            missing.add(key)
            return None
        rule=rules[key]
        known=[obtain(dep,(*trail,key)) for dep in rule.args]
        if any(v is None for v in known): return None
        value=rule.operation(*known)
        values[key]=value
        args=", ".join(f"{symbol} = {num(v)} {LABEL[symbol][1]}" for symbol,v in zip(rule.args,known))
        steps.append(f"{rule.label}. With {args}, {LABEL[key][0]} = {num(value)} {LABEL[key][1]}.")
        return value
    for target in targets:
        obtain(target)
    return values,steps,missing

def outcome(targets,givens,rules,context):
    has_distance='d' in targets
    need=list(dict.fromkeys([k for k in targets if k!='d']+(['s','v'] if has_distance else [])))
    if has_distance and 'a' in rules and 'a' not in need:
        need.append('a')
    if not need: return None
    values,steps,missing=solve_for(need,givens,rules)
    if has_distance and all(k in values and values[k] is not UNKNOWN for k in ('s','v','a','u','t')):
        u,v,a,t=map(values.__getitem__,('u','v','a','t'))
        if u*v<0:
            turn=-u/a
            first=u*turn/2
            second=v*(t-turn)/2
            values['d']=abs(first)+abs(second)
            steps.append(f"Velocity changes sign at t = −u/a = {num(turn)} s. Split the trip there: distance = |{num(first)} m| + |{num(second)} m| = {num(values['d'])} m.")
        else:
            values['d']=abs(values['s'])
            steps.append(f"There is no reversal in this interval. Distance is |Δx| = {num(values['d'])} m.")
    summary="; ".join(f"{LABEL[k][0]} = {num(values[k])} {LABEL[k][1]}" for k in targets if k in values and values[k] is not UNKNOWN)
    if missing:
        needed=", ".join(LABEL[k][0] for k in sorted(missing))
        steps.append(f"I still need a single unambiguous value for: {needed}.")
    if not summary: return 'missing','\n'.join(steps) if steps else 'There is not enough information to solve this.'
    return 'worked',summary[0].upper()+summary[1:]+'.\n'+context+'\n'+'\n'.join(f'{i}. {line}' for i,line in enumerate(steps,1))

ENERGY_VALUE=re.compile(rf"(?<![\d.])({N})\s*(mJ|kJ|J|joules?)\b",re.I)
RESISTOR_VALUE=re.compile(rf"({N})\s*(?:kΩ|Ω|kilohms?|ohms?)[ -]+resistor\b",re.I)
CIRCUIT_CLOCK=re.compile(r"\b(?:how long|find (?:the )?(?:elapsed )?time|time (?:it )?takes|elapsed time)\b",re.I)

def circuit_duration(q):
    coil=re.search(r"\bheating (?:coil|element)\b",q,re.I)
    if not re.search(r"\b(?:resistor|Ohm.s law)\b",q,re.I) and not coil:
        return None
    if re.search(r"\b(?:which|what)\b.{0,45}\b(?:use|trust|correct)\b",q,re.I) and re.search(r"\b(?:same|conflict\w*|disagree\w*|also)\b",q,re.I):
        if scaled(CURRENT,q,{'ma':Q(1,1000)}) is UNKNOWN:
            return 'missing','Those are different current readings. I can’t choose one for Ohm’s law without knowing which measurement applies to the resistor under the stated conditions.'
    if not CIRCUIT_CLOCK.search(q) or not (ENERGY_VALUE.search(q) or re.search(r"\b(?:energy|dissipat\w*|use(?:s|d)?)\b",q,re.I)):
        return None
    if not (RESISTOR_VALUE.search(q) or coil or (RESIST.search(q) and re.search(r"\bacross\b",q,re.I)) or re.search(r"\b(?:voltage|potential difference)\b.{0,55}\bacross\b",q,re.I)):
        return None
    if coil and re.search(r"\b(?:water|cup|container|surroundings|room)\b",q,re.I) and (re.search(r"\b(?:not all|some heat|unknown efficiency|heat loss(?:es)? (?:are|occur))\b",q,re.I) or not re.search(r"\b(?:all (?:of )?(?:its|the) heat|all (?:the )?heat|no heat loss|100% (?:of the heat|efficient))\b",q,re.I)):
        return 'missing','The heating time for the target also depends on how much of the coil’s energy reaches it. Provide that fraction or state that all heat goes into it.'
    if len(re.findall(r"\b(?:resistors?|heating (?:coil|element))\b",q,re.I))!=1 or re.search(r"\b(?:series|parallel|alternating|AC|RMS|varying|variable|second resistor|battery capacity)\b",q,re.I):
        return 'missing','This calculation needs the constant voltage across one specified resistor, its resistance, and its own energy target.'
    if not re.search(r"\b(?:across|connected to|source|supply)\b",q,re.I) or CURRENT.search(q):
        return None
    v=scaled(VOLTAGE,q,{'mv':Q(1,1000)})
    r=scaled(RESIST,q,{'kω':1000,'kilohm':1000,'kilohms':1000})
    e=scaled(ENERGY_VALUE,q,{'mj':Q(1,1000),'kj':1000})
    if r is UNKNOWN:
        return 'missing','The resistance values disagree. Check the meter reading or tell me which resistance applies before calculating the time.'
    needed=[label for label,value in (('voltage across the resistor',v),('resistance',r),('energy target',e)) if value in (None,UNKNOWN)]
    if needed:
        return 'missing','Give one unambiguous value for: '+', '.join(needed)+'.'
    if r<=0 or e<0:
        return 'missing','Use a positive resistance and a nonnegative energy target for this model.'
    if not v:
        return 'missing', ('With zero voltage the resistor dissipates no power, so there is no finite time to reach a positive energy target.' if e else 'With zero voltage and zero energy, there is no unique elapsed time.')
    current=v/r
    power=v*current
    dt=e/power
    assumption='assuming the supply holds that voltage and all the coil’s heat reaches the target' if coil and re.search(r'\b(?:water|cup|container|surroundings|room)\b',q,re.I) else 'assuming the source maintains that voltage across one ideal resistor'
    return 'worked',f'Elapsed time = {num(dt)} s, {assumption}.\n1. I = V/R = ({num(v)} V)/({num(r)} Ω) = {num(current)} A.\n2. P = VI = ({num(v)} V)({num(current)} A) = {num(power)} W.\n3. t = E/P = ({num(e)} J)/({num(power)} W) = {num(dt)} s.'

_MOTION_SETUP=re.compile(r"^motion setup\s*:\s*(.+?)\.\s*find\s*:\s*(.+?)[.?!]?$",re.I)
_MOTION_SETUP_PREFIX=re.compile(r"^motion setup\s*:|^motion setup help[.?!]?$",re.I)
_INPUT={k:(symbol,parse_qty('1 '+unit).dim) for k,symbol,unit in (
    ('initial velocity','u','m/s'),('final velocity','v','m/s'),
    ('elapsed time','t','s'),('mass','m','kg'),
)}
_OUTPUT={'acceleration':'a','displacement':'s','distance':'d','net force':'F'}
_SETUP_HELP=("Use “Motion setup: initial velocity=36 km/h; final velocity=0 m/s; "
             "elapsed time=5 s; mass=500 g. Find: acceleration, net force, distance”. "
             "This models a single straight-line interval with constant acceleration. "
             "Use a minus sign for velocity in the opposite direction. Mass is only needed for net force.")

def motion_setup(q):
    if not isinstance(q,str) or not _MOTION_SETUP_PREFIX.search(q.strip()):
        return None
    if len(q)>480 or any(c in q for c in '\r\n'):
        return 'missing',_SETUP_HELP
    if re.fullmatch(r"motion setup help[.?!]?",q.strip(),re.I):
        return 'concept',_SETUP_HELP
    match=_MOTION_SETUP.fullmatch(q.strip())
    if not match:
        return 'missing',_SETUP_HELP
    givens={}
    for row in match[1].split(';'):
        left,sep,right=row.partition('=')
        name=' '.join(left.casefold().split())
        if not sep or name not in _INPUT:
            return 'missing','Use only the fields initial velocity, final velocity, elapsed time and mass. '+_SETUP_HELP
        key,dim=_INPUT[name]
        if key in givens:
            return 'missing',f'There is more than one entry for {name}. Confirm one value rather than listing both.'
        try:
            val=parse_qty(right.strip().replace('−','-'))
        except (ValueError,SyntaxError,ArithmeticError):
            return 'missing',f'I couldn’t read {name}. Give a number and a unit, as in the example. '+_SETUP_HELP
        if val.dim!=dim:
            return 'missing',f'{LABEL[key][0].capitalize()} needs units compatible with {LABEL[key][1]}.'
        if key in {'t','m'} and val.n<=0:
            return 'missing',f'{LABEL[key][0].capitalize()} must be greater than zero.'
        givens[key]=val.n
    targets=[]
    for name in re.split(r",\s*(?:and\s+)?|\s+and\s+",match[2].strip().casefold()):
        key=_OUTPUT.get(' '.join(name.split()))
        if key is None or key in targets:
            return 'missing','Choose each output once: acceleration, displacement, distance or net force.'
        targets.append(key)
    if not targets:
        return 'missing','Which result should I find: acceleration, displacement, distance or net force?'
    rules={
        's':MOTION['s'],'F':MOTION['F'],
        'a':Rule('a',('v','u','t'),'a = (v − u)/t',lambda v,u,t:(v-u)/t),
    }
    return outcome(targets,givens,rules,'Using signed velocities in one dimension and constant acceleration over the interval.')


_AVG_N=r"[+−-]?(?:[0-9]{1,7}(?:\.[0-9]{1,7}|/[1-9][0-9]{0,6})?|\.[0-9]{1,7})"
_AVG_U=r"(?:m/s|km/h|cm/s)"
_AVG_TIME=r"(?:ms|s|min|h)"
_AVG_TARGET=re.compile(r"\b(?:what (?:is|was|are)|can I (?:find|calculate|work out)) (?:its |the )?average acceleration(?: vector| components)?(?: between (?:those|the two|the) (?:frames|snapshots|readings))?(?: in (?:m/s²|m/s\^2))?\?\Z",re.I)
_AVG_VECTOR=re.compile(rf"\bvelocity changes from \(({_AVG_N}),[ ]*({_AVG_N})\)[ ]*({_AVG_U}) to \(({_AVG_N}),[ ]*({_AVG_N})\)[ ]*({_AVG_U}) in ({_AVG_N})[ ]*({_AVG_TIME})\.",re.I)
_AVG_SCALAR=re.compile(rf"\bvelocity changes from ({_AVG_N})[ ]*({_AVG_U}) to ({_AVG_N})[ ]*({_AVG_U}) in ({_AVG_N})[ ]*({_AVG_TIME})\.",re.I)
_AVG_SLOWS=re.compile(rf"\b(?:travelling|traveling|moving)[ ]+(east|west|north|south)[ ]+(?:slows|speeds up) from ({_AVG_N})[ ]*({_AVG_U}) to ({_AVG_N})[ ]*({_AVG_U}) in ({_AVG_N})[ ]*({_AVG_TIME})\.",re.I)
_AVG_DELTA=re.compile(rf"\b(?:signed velocity change|change in velocity)(?: was| is| of| =)[ ]+({_AVG_N})[ ]*({_AVG_U})[ ]+(?:over|in|during)[ ]+({_AVG_N})[ ]*({_AVG_TIME})[.]",re.I)
_AVG_LINE=re.compile(r"\b(?:straight line|signed axis|one dimension|on a fixed axis|velocity component)\b",re.I)
_AVG_AXIS=re.compile(r"\b(?:with|take)[ ]+(east|west|north|south)[ ]+(?:as[ ]+)?positive",re.I)
_AVG_TURN=re.compile(r"\b(?:bend|curve|curved|turns?|direction change|changes direction|headings?)\b",re.I)
_AVG_CROSS=re.compile(r"\b(?:elapsed time|duration|time) (?:was|is|came|comes|was measured) (?:from|for|in) (?:an? |the )?(?:previous trial|earlier run|prior run|previous run|different run|different trial)\b",re.I)

def scoped_average_acceleration(text):
    from fractions import Fraction
    if not isinstance(text,str) or len(text)>400 or "\n" in text or "\r" in text:
        return None
    q=text.strip()
    end=_AVG_TARGET.search(q)
    if not end or "?" in q[:end.start()]:
        return None
    tol={"m/s":Fraction(1),"km/h":Fraction(5,18),"cm/s":Fraction(1,100)}
    sec={"ms":Fraction(1,1000),"s":Fraction(1),"min":Fraction(60),"h":Fraction(3600)}
    f=lambda a:Fraction(a.replace("−","-"))
    def duration(n,u):return f(n)*sec[u.lower()]
    def speed(n,u):return f(n)*tol[u.lower()]
    def fmt(v):
        from unit_relation import report_number
        return report_number(v)
    if _AVG_CROSS.search(q):
        return "focus_missing","Give the velocity change and elapsed time for the same interval. I won’t combine readings from different trials."
    variants=[]
    for pattern,tag in [(_AVG_VECTOR,"vector"),(_AVG_SCALAR,"scalar"),(_AVG_SLOWS,"speed"),(_AVG_DELTA,"delta")]:
        variants.extend((tag,m) for m in pattern.finditer(q))
    if len(variants)>1:
        return "focus_missing","Which one interval should I use? Give its velocity change and elapsed time."
    if variants:
        tag,m=variants[0]
        tail=q[m.end():end.start()].strip()
        if tail and not re.fullmatch(r"(?:Take (?:east|west|north|south) as positive|The components are east and north)\.",tail,re.I):
            return "focus_missing","Which interval do you want to use? State one velocity change and its elapsed time."
        if tag=="vector":
            x1,y1,u,x2,y2,v,t,s=m.groups()
            d=duration(t,s)
            if d<=0:return "focus_missing","The elapsed time must be positive."
            dx,dy=speed(x2,v)-speed(x1,u),speed(y2,v)-speed(y1,u)
            axis=" (east, north)" if re.search(r"\bcomponents are east and north\b",q,re.I) else " (same component order)"
            return "offline_applied_physics",f"Average acceleration: ({fmt(dx/d)}, {fmt(dy/d)}) m/s²{axis}. Divide the velocity change ({fmt(dx)}, {fmt(dy)}) m/s by {fmt(d)} s."
        if re.search(r"\b(?:vector|components)\b",end[0],re.I):
            return "focus_missing","Give all the velocity components for the requested vector. One signed speed or component is not the whole vector."
        if tag=="speed":
            direction,x,u,y,v,t,s=m.groups()
            axis=_AVG_AXIS.search(q)
            if not axis or axis[1].casefold()!=direction.casefold() or _AVG_TURN.search(q):
                return "focus_missing","The speeds alone don’t establish the velocity change. Give the start and end directions or signed velocities."
            start,last=speed(x,u),speed(y,v)
            slows=" slows " in m[0].casefold()
            if min(start,last)<0:
                return "focus_missing","Speed magnitudes cannot be negative. Give the signed velocities instead."
            if (slows and last>start) or (not slows and last<start):
                return "focus_missing","The stated speed change conflicts with the two values. Confirm the initial and final speeds."
            dx=last-start;d=duration(t,s)
            assumption=f"Taking travel as {direction.casefold()} throughout and {direction.casefold()} as positive. "
        elif tag=="scalar":
            if not _AVG_LINE.search(q) or _AVG_TURN.search(q):
                return "focus_missing","Give signed velocities on one axis or the components of both velocities."
            x,u,y,v,t,s=m.groups();dx=speed(y,v)-speed(x,u);d=duration(t,s)
            axis=_AVG_AXIS.search(q)
            assumption=f"Taking {axis[1].casefold()} as positive. " if axis else ""
        else:
            if not _AVG_LINE.search(q) and "signed" not in m[0].casefold():
                return "focus_missing","Which velocity component is changing? Give a signed change on a specified axis."
            n,u,t,s=m.groups();dx=speed(n,u);d=duration(t,s);assumption=""
        if d<=0:return "focus_missing","The elapsed time must be positive."
        return "offline_applied_physics",f"Average acceleration: {fmt(dx/d)} m/s². {assumption}Divide Δv = {fmt(dx)} m/s by elapsed time {fmt(d)} s."
    if re.search(r"\b(?:timestamp|stamped|tracker|timestamped)\b",q,re.I) and re.search(r"\b(?:missing|not recorded|unknown|only)\b",q,re.I):
        return "focus_missing","I need the elapsed time or both timestamps. A final timestamp alone is not a duration."
    if _AVG_TURN.search(q) and re.search(r"\b(?:headed|heading|headings|direction)\b",q,re.I):
        return "focus_missing","Give the initial and final headings or velocity components. Speed alone doesn’t establish the velocity change."
    if re.search(r"\b(?:timer|elapsed time|duration)\b[^.!?]{0,35}\b(?:blank|missing|not recorded)\b",q,re.I):
        return "focus_missing","The velocity change still needs an elapsed duration. Give the elapsed time for that same run."
    if re.search(r"\b(?:first|initial) velocity(?: reading)?[ ]+(?:is missing|was unrecorded)\b|don['’]t have the (?:first|initial) velocity",q,re.I):
        return "focus_missing","Give the signed initial velocity or signed change in velocity. I won’t assume it started from rest."
    velocity_cue=re.search(r"\b(?:velocity|speed)\b",q,re.I) or re.search(rf"(?<![\w/]){_AVG_N}[ ]+{_AVG_U}(?![\w/²^])",q,re.I)
    if velocity_cue and re.search(r"\b(?:ends?|last|final|finishes?|closing|first|initial|snapshot|window|recording|change)\b",q,re.I):
        return "focus_missing","I couldn’t verify the interval from that wording. State the signed initial and final velocities (or the change in velocity) and the elapsed time explicitly."
    return None


_KE_ASK=re.compile(
    r"(?:(?:what is (?:its |the )?(?:final )?kinetic energy(?: at the end| afterward| afterwards)?)\?"
    r"|find (?:its |the )?final kinetic energy(?: in joules| in J)?\."
    r"|how much kinetic energy does it have(?: afterward| afterwards| at the end)\?)\Z",re.I)
_KE_MASS=re.compile(rf"(?<![\w/])({_AVG_N})[ ]*(kg|g)\b")
_KE_FORCE=re.compile(rf"(?<![\w/])({_AVG_N})[ ]*(kN|mN|N)\b")
_KE_DT=re.compile(rf"\b(?:for(?: the next)?|over(?: the next)?|during(?: the next)?)\s+({_AVG_N})[ ]*(ms|s|sec(?:onds?)?|min(?:utes?)?|h(?:ours?)?)\b",re.I)
_KE_NET=re.compile(r"\b(?:net|resultant)(?: horizontal)? force\b",re.I)
_KE_CONSTANT=re.compile(r"\b(?:constant|steady|stays? at|does not change)\b",re.I)
_KE_VARIABILITY=re.compile(r"\b(?:net |resultant )?force (?:varies|varied|changes|changed|is variable|is not constant)\b",re.I)
_KE_REST=re.compile(r"\b(?:starts? from rest|begins? at rest|initially stationary|is initially at rest|was initially at rest)\b",re.I)
_KE_ALREADY=re.compile(r"\b(?:already (?:sliding|moving|travelling|traveling)|initial (?:speed|velocity) (?:is |was )?unknown|initial speed and direction weren.t recorded)\b",re.I)
_KE_CROSS=re.compile(r"\b(?:earlier|prior|previous|other|different|separate) (?:trials?|runs?|intervals?|objects?|carts?|pucks?)\b",re.I)

def scoped_rest_kinetic_energy(text):
    from fractions import Fraction
    from unit_relation import report_number
    if not isinstance(text,str) or not 22<=len(text)<=390 or "\n" in text or "\r" in text:
        return None
    q=text.strip()
    end=_KE_ASK.search(q)
    if not end or "?" in q[:end.start()]:
        return None
    prefix=q[:end.start()]
    masses=list(_KE_MASS.finditer(prefix))
    if not masses or not re.search(r"\bforce\b",prefix,re.I):
        return None
    if _KE_CROSS.search(prefix):
        return "focus_missing","Give the mass, net force and elapsed time for one object in one interval."
    if _KE_VARIABILITY.search(prefix) or re.search(r"\b(?:only force reading|force at the end)\b",prefix,re.I):
        return "focus_missing","Give the net impulse or how the net force varied over the interval. The final force reading alone does not determine the impulse."
    if _KE_ALREADY.search(prefix):
        return "focus_missing","Give the signed initial velocity or initial momentum. Force over time tells me the change in momentum, not the initial momentum."
    if not _KE_REST.search(prefix):
        return "focus_missing","Was it initially at rest? If not, give the signed initial velocity or momentum."
    blocks=re.split(r"(?<=[.!?])[ ]+",prefix.strip())
    net=[]
    for sentence in blocks:
        force_numbers=list(_KE_FORCE.finditer(sentence))
        if _KE_NET.search(sentence) and len(force_numbers)>1:
            return "focus_missing","Which single net force applies over the interval? I won’t choose between the stated values."
        for mag in force_numbers:
            lead=sentence[:mag.start()]
            n=list(_KE_NET.finditer(lead))
            if not n:
                continue
            scope=lead[n[-1].start():]
            if len(scope)>76 or re.search(r"\b(?:unknown|unmeasured|not recorded|maybe|might|if|target|planned)\b",scope,re.I):
                continue
            left=lead[:n[-1].start()]
            if _KE_CONSTANT.search(scope) or re.search(r"\b(?:constant|steady)[ ]+$",left,re.I):
                net.append((sentence,mag))
    if len(net)!=1:
        if not net:
            return "focus_missing","Give the constant net force or net impulse. An applied force alone need not be the net force."
        return "focus_missing","Which single net-force value applies over the interval?"
    if len(masses)!=1:
        return "focus_missing","Give one mass for the object experiencing that net force."
    sentence,mag=net[0]
    times=list(_KE_DT.finditer(sentence))
    time_numbers=re.findall(rf"(?<![\w/]){_AVG_N}[ ]*(?:ms|s|sec(?:onds?)?|min(?:utes?)?|h(?:ours?)?)\b",sentence,re.I)
    if len(times)!=1 or len(time_numbers)!=1:
        return "focus_missing","Give how long that same constant net force acts. A timestamp or a different interval cannot determine the impulse."
    f=lambda s:Fraction(s.replace("−","-"))
    m_unit=masses[0][2];mass=f(masses[0][1])*(Fraction(1,1000) if m_unit=="g" else 1)
    force=f(mag[1])*{"N":Fraction(1),"mN":Fraction(1,1000),"kN":Fraction(1000)}[mag[2]]
    raw_t,u=times[0].groups();u=u.lower()
    scale=Fraction(1,1000) if u=="ms" else Fraction(60) if u.startswith("min") else Fraction(3600) if u.startswith("h") else Fraction(1)
    elapsed=f(raw_t)*scale
    if mass<=0 or elapsed<=0:
        return "focus_missing","Give a positive mass and positive elapsed time."
    momentum=force*elapsed
    result=momentum*momentum/(2*mass)
    velocity=(force/mass)*elapsed
    assert result==mass*velocity*velocity/2
    return "offline_applied_physics",f"Final kinetic energy: {report_number(result)} J. From rest under a constant net force, Δp = F×t = {report_number(force)} N × {report_number(elapsed)} s = {report_number(momentum)} kg·m/s. K = p²/(2m) with m = {report_number(mass)} kg."


_IMP_ASK=re.compile(r"\bwhat is (?:its |the |the [A-Za-z]+[’']s )?final kinetic energy\?\Z",re.I)
_IMP_UNIT=r"(?:N[·⋅* ]s|kg[·⋅* ]m/s)"
_IMP_DIR=r"(?:east|west|north|south|left|right)"
_IMP_NET=re.compile(rf"\bnet impulse(?:[ ]+(?:of|is|was))?[ ]+[“\"]?({_AVG_N})[ ]+({_IMP_UNIT})(?:[ ]+(?:to the[ ]+|towards? )?({_IMP_DIR}))?",re.I)
_IMP_MEAS=re.compile(rf"(?<![\w/])({_AVG_N})[ ]+({_IMP_UNIT})")
_IMP_MOVING=re.compile(rf"\b(?:initially[ ]+)?(?:moves|moved|moving|rolls|rolling|travels|traveling|travelling|slides|sliding)[ ]+(?:({_IMP_DIR})[ ]+)?at[ ]+({_AVG_N})[ ]*({_AVG_U})(?:[ ]+(?:to the[ ]+|towards? )?({_IMP_DIR}))?",re.I)
_IMP_AXIS=re.compile(rf"\b(?:with[ ]+|take[ ]+)?({_IMP_DIR})[ ]+(?:is[ ]+|was[ ]+|defined[ ]+as[ ]+|as[ ]+)?positive\b",re.I)
_IMP_OPPOSITE={"east":"west","west":"east","north":"south","south":"north","left":"right","right":"left"}
_IMP_BASIS={"east":"east","west":"east","north":"north","south":"north","left":"right","right":"right"}

def scoped_net_impulse_energy(text):
    from fractions import Fraction
    from unit_relation import report_number
    if not isinstance(text,str) or len(text)>390 or "\n" in text or "\r" in text:
        return None
    q=text.strip()
    if not _IMP_ASK.search(q) or q.count("?")!=1 or not re.search(r"\bimpulse\b",q,re.I):
        return None
    masses=[m for m in _KE_MASS.finditer(q) if not re.match(r"\s*(?:[·⋅*/]|m/s\b)",q[m.end():])]
    if not masses:
        return None
    candidates=list(_IMP_NET.finditer(q))
    if len(candidates)!=1:
        return "focus_missing","Give one net impulse. An applied impulse does not include friction or other forces."
    if len(masses)!=1 or _KE_CROSS.search(q):
        return "focus_missing","Give one mass and its net impulse for the same object and interval."
    if len(list(_IMP_MEAS.finditer(q)))!=1:
        return "focus_missing","Which single net impulse should I use? I won’t choose among the stated values."
    imp=candidates[0]
    raw_mass,mass_u=masses[0].groups()
    f=lambda a:Fraction(a.replace("−","-"))
    mass=f(raw_mass)*(Fraction(1,1000) if mass_u=="g" else 1)
    if mass<=0:return "focus_missing","Give a positive mass."
    j=f(imp[1])
    # Check actual unit spelling; N and kg·m/s are not interchangeable with a
    # lowercase algebra symbol. Their dimensions are identical in this calculation.
    if not re.fullmatch(_IMP_UNIT,imp[2]):
        return "focus_missing","Use N·s or kg·m/s for the net impulse."
    impulse_dir=(imp[3] or "").casefold()
    before=q[:imp.start()]
    rest=bool(_KE_REST.search(before) or re.search(r"\b(?:starts? at rest|begins? from rest)\b",before,re.I))
    moving=list(_IMP_MOVING.finditer(before))
    if (not rest and len(moving)!=1) or (rest and moving):
        return "focus_missing","Give the signed initial velocity or initial momentum, or confirm that the object started at rest."
    if moving and re.search(r"\b(?:whether|not recorded|unknown heading|initial direction (?:is )?unknown)\b",before,re.I):
        return "focus_missing","Give the initial travel direction or a signed initial velocity on the same axis as the impulse."
    v=Fraction(0);raw_v=None;velocity_dir=""
    if moving:
        v_pre,raw_v,vel_unit,v_post=moving[0].groups()
        if v_pre and v_post and v_pre.casefold()!=v_post.casefold():
            return "focus_missing","The two stated directions for the initial motion conflict."
        velocity_dir=(v_pre or v_post or "").casefold()
        tol={"m/s":Fraction(1),"km/h":Fraction(5,18),"cm/s":Fraction(1,100)}
        v=f(raw_v)*tol[vel_unit.lower()]
    axis_match=_IMP_AXIS.search(q)
    chosen=axis_match[1].casefold() if axis_match else ""
    incoming=[d for d in [impulse_dir,velocity_dir,chosen] if d]
    if len({_IMP_BASIS[d] for d in incoming})>1:
        return "focus_missing","The directions do not lie on one stated axis. Give the initial velocity and impulse components."
    if moving and not chosen and (not impulse_dir or not velocity_dir):
        return "focus_missing","Give the signed initial velocity and net impulse on the same stated axis, or name both directions."
    if not chosen and incoming:
        if (impulse_dir and imp[1].startswith(("+","-","−"))) or (moving and velocity_dir and raw_v.startswith(("+","-","−"))):
            return "focus_missing","Give the positive-axis convention so I can check the signs against the stated directions."
        chosen=_IMP_BASIS[incoming[0]]
    for direction,num,raw in [(impulse_dir,j,imp[1]),(velocity_dir,v,raw_v or "")]:
        if not direction or num==0 or not raw.startswith(("+","-","−")):
            continue
        expected=1 if direction==chosen else -1
        if (num>0)!=(expected>0):
            return "focus_missing","The stated sign disagrees with the direction on that axis. Confirm which is correct."
    if impulse_dir:j=abs(j)*(1 if impulse_dir==chosen else -1)
    if velocity_dir:v=abs(v)*(1 if velocity_dir==chosen else -1)
    p0=mass*v;pf=p0+j
    energy=pf**2/(2*mass)
    axis=f" With {chosen} positive." if chosen else ""
    fmt=report_number
    return "offline_applied_physics",f"Final kinetic energy: {fmt(energy)} J.{axis} p₀ = {fmt(p0)} kg·m/s and the net impulse is {fmt(j)} N·s, so p_f = {fmt(pf)} kg·m/s. Then K = p_f²/(2m) with m = {fmt(mass)} kg."


_VEC_IMP_START=re.compile(r"^vector impulse worksheet[ ]*:[ ]*",re.I)
_VEC_IMP_END=re.compile(r"\.[ ]*Find[ ]*:[ ]*final kinetic energy in (?P<out>J|mJ)[.]?\Z",re.I)
_VEC_MASS=re.compile(rf"({_AVG_N})[ ]*(kg|g)")
_VEC_PAIR=re.compile(rf"\([ ]*({_AVG_N})[ ]*,[ ]*({_AVG_N})[ ]*\)[ ]+(.{{1,18}})")
_VEC_V={"m/s":Q(1),"cm/s":Q(1,100),"km/h":Q(5,18)}
_VEC_J={"N·s":Q(1),"N⋅s":Q(1),"N*s":Q(1),"N s":Q(1),"kg·m/s":Q(1),"kg*m/s":Q(1),"mN·s":Q(1,1000),"mN*s":Q(1,1000)}

def vector_impulse_worksheet(q):
    from unit_relation import report_number
    if not isinstance(q,str) or len(q)>550 or "\n" in q or "\r" in q:
        return None
    q=q.strip()
    h=_VEC_IMP_START.match(q)
    if not h:
        return None
    target=_VEC_IMP_END.search(q)
    if not target or target["out"] not in ("J","mJ"):
        return "focus_missing","End with “Find: final kinetic energy in J.” or choose mJ."
    parts=q[h.end():target.start()].split(";")
    fields={}
    for part in parts:
        k,sep,v=part.strip().partition("=")
        key=k.strip().casefold()
        if key.startswith("applied impulse"):
            return "focus_missing","Give the two-component net impulse. Applied impulse alone does not include other impulses."
        if not sep or key not in ("mass","initial velocity","net impulse") or key in fields:
            return "focus_missing","Use one mass, one initial-velocity pair and one net-impulse pair, separated by semicolons."
        fields[key]=v.strip()
    for key in ("mass","initial velocity","net impulse"):
        if key not in fields:
            return "focus_missing",f"Give the {key} in this worksheet."
    mass=_VEC_MASS.fullmatch(fields["mass"])
    if not mass:
        return "focus_missing","Give the mass in kg or g."
    z=lambda x:Q(x.replace("−","-"))
    m=z(mass[1])*(Q(1,1000) if mass[2]=="g" else 1)
    if m<=0:return "focus_missing","The mass must be positive."
    v=_VEC_PAIR.fullmatch(fields["initial velocity"])
    if not v:
        return "focus_missing","Give exactly two initial velocity components and their common unit."
    j=_VEC_PAIR.fullmatch(fields["net impulse"])
    if not j:
        return "focus_missing","Give exactly two net impulse components in the same axis order as the velocity."
    if v[3] not in _VEC_V:
        return "focus_missing","Use m/s, cm/s or km/h for the initial velocity pair."
    if j[3] not in _VEC_J:
        return "focus_missing","Use impulse units such as N·s or kg·m/s. N alone is force."
    start=tuple(m*z(v[i])*_VEC_V[v[3]] for i in (1,2))
    force_impulse=tuple(z(j[i])*_VEC_J[j[3]] for i in (1,2))
    end=tuple(a+b for a,b in zip(start,force_impulse))
    energy=sum(x*x for x in end)/(2*m)
    out=target["out"]
    show=lambda vals:"("+", ".join(report_number(x) for x in vals)+")"
    return "offline_applied_physics",f"Final kinetic energy: {report_number(energy*(1000 if out=='mJ' else 1))} {out}. With both vectors in the supplied axis order, p₀ = {show(start)} kg·m/s and J = {show(force_impulse)} N·s. Final momentum = {show(end)} kg·m/s. Use K = (pₓ² + pᵧ²)/(2m)."


_COM_KE_HEAD=re.compile(r"^kinetic energy worksheet[ ]*:[ ]*",re.I)
_COM_KE_TAIL=re.compile(r"\.[ ]*Find[ ]*:[ ]*total kinetic energy in (?P<out>J|mJ)[.]?\Z",re.I)
_COM_INERTIA=re.compile(rf"({_AVG_N})[ ]+(.{{1,26}})")
_COM_OMEGA=re.compile(rf"({_AVG_N})[ ]+rad/s")
_COM_ALIASES={"center velocity":"centre velocity","center-of-mass inertia":"centre-of-mass inertia"}
def combined_kinetic_worksheet(q):
    from unit_relation import report_number
    from typed_formula import parse_qty
    from dimension_check import tidy
    if not isinstance(q,str) or len(q)>620 or "\n" in q or "\r" in q:
        return None
    q=q.strip()
    h=_COM_KE_HEAD.match(q)
    if not h:return None
    tail=_COM_KE_TAIL.search(q)
    if not tail or tail["out"] not in ("J","mJ"):
        return "focus_missing","End with “Find: total kinetic energy in J.” or choose mJ."
    out=tail["out"]
    d={}
    for raw in q[h.end():tail.start()].split(";"):
        a,b,c=raw.strip().partition("=")
        key=a.strip().casefold()
        key=_COM_ALIASES.get(key,key)
        allowed=("mass","centre velocity","centre-of-mass inertia","angular speed","angular velocity","offset-pivot inertia","pivot inertia")
        if not b or key not in allowed or key in d:
            return "focus_missing","Supply one mass, centre velocity, centre-of-mass inertia and angular speed or velocity."
        d[key]=c.strip()
    m=_VEC_MASS.fullmatch(d.get("mass",""))
    v=_VEC_PAIR.fullmatch(d.get("centre velocity",""))
    if not m:
        return "focus_missing","Give a positive mass in g or kg."
    if not v or v[3] not in _VEC_V:
        return "focus_missing","Give two centre-of-mass velocity components with one velocity unit."
    f=lambda n:Q(n.replace("−","-"))
    mass=f(m[1])*(Q(1,1000) if m[2]=="g" else 1)
    if mass<=0:return "focus_missing","Mass must be positive."
    trans=mass*sum((f(v[i])*_VEC_V[v[3]])**2 for i in (1,2))/2
    scale=1000 if out=="mJ" else 1
    text=f"Translation: {report_number(trans*scale)} {out}. "
    def no(msg):return "focus_missing",text+msg+" The total isn’t determined."
    if "offset-pivot inertia" in d or "pivot inertia" in d:
        return no("Give the inertia about the corresponding axis through the centre of mass, not an offset pivot.")
    ii=_COM_INERTIA.fullmatch(d.get("centre-of-mass inertia",""))
    if not ii:return no("Give the moment of inertia about the corresponding axis through the centre of mass.")
    try:
        inertia=parse_qty(ii[1].replace("−","-")+" "+tidy(ii[2]),explicit_given=True)
        if inertia.dim!=parse_qty("1 kg*m^2").dim or inertia.n<0:raise ValueError
    except (ValueError,ArithmeticError):
        return no("Use a nonnegative centre-of-mass inertia with mass×length² units, such as kg*m^2.")
    keys=[k for k in ("angular speed","angular velocity") if k in d]
    if len(keys)!=1:
        return no("Give one angular speed or signed angular velocity in rad/s.")
    w=_COM_OMEGA.fullmatch(d[keys[0]])
    if not w:return no("Give the angular value in rad/s. Don’t substitute zero for missing rotation or read rpm as rad/s.")
    omega=f(w[1])
    if keys[0]=="angular speed" and omega<0:
        return no("Angular speed is nonnegative. Label a signed value as angular velocity.")
    rot=inertia.n*omega*omega/2
    full=trans+rot
    return "offline_applied_physics",text+f"Rotation: {report_number(rot*scale)} {out}. Total: {report_number(full*scale)} {out}. Use ½m(vₓ²+vᵧ²) + ½I₍COM₎ω²."
def lookup(q):
    if len(q)>290 or '\n' in q: return None
    q=q.replace('−','-')
    if duration:=circuit_duration(q): return duration
    ask=ASK.search(q)
    if not ask: return None
    facts=q[:ask.start()]; request=q[ask.start():]
    if energy:=energy_inverse(facts,request): return energy
    if energy:=gravity_transfer(facts,request): return energy
    if motion:=observed_motion(facts,request): return motion
    if re.search(r"\b(?:cart|block|object|sled|train|bike|cyclist)\b",facts,re.I) and re.search(r"\b(?:accelerat\w*|initial velocity)\b",facts,re.I):
        targets=[name for name,pattern in (
            ('v',r'\b(?:final velocity|velocity at the end)\b'),('speed',r'\bfinal speed\b'),
            ('s',r'\bdisplacement\b'),('d',r'\b(?:total distance|distance travel(?:ed|led))\b'),
            ('K',r'\bkinetic energy\b'),('F',r'\bnet force\b'),('p',r'\b(?:final )?momentum\b'),
        ) if re.search(pattern,request,re.I)]
        if not targets: return None
        givens={'u':scaled(VELOCITY,re.split(r'\bthen\b',facts,maxsplit=1,flags=re.I)[0],{'km/h':Q(5,18)}),
                'a':scaled(ACCEL,facts,{'cm/s':Q(1,100)}),
                't':scaled(DURATION,facts,{'min':60,'minute':60,'minutes':60}),
                'm':scaled(MASS,facts,{'g':Q(1,1000)})}
        if REST.search(re.split(r"\bthen\b",facts,maxsplit=1,flags=re.I)[0]):
            givens['u']=Q(0) if givens['u'] in (None,Q(0)) else UNKNOWN
        if phase_solution:=solve_phases(facts,request,targets,givens):
            return phase_solution
        if re.search(r"\b(?:starts? braking|changing acceleration|decelerating later|after coasting|variable acceleration)\b",q,re.I):
            return 'missing','This needs separate motion intervals. Give the initial velocity, acceleration and duration for each interval.'
        after=scaled(AFTER,request,{'min':60,'minute':60,'minutes':60})
        if (re.search(r'\b(?:coast\w*|afterward|then)\b',facts,re.I) and after is None) or (after is not None and (givens['t'] is None or after!=givens['t'])):
            return 'missing','The requested time is not the stated acceleration interval. Give the motion up to the requested time.'
        if givens['t'] not in (None,UNKNOWN) and givens['t']<0 or givens['m'] not in (None,UNKNOWN) and givens['m']<=0:
            return 'missing','Use a nonnegative elapsed time and a positive mass.'
        speed=Rule('speed',('v',),'speed = |v|',abs)
        return outcome(targets,givens,{**MOTION,'speed':speed},'Assume constant acceleration in one dimension over the stated interval.')
    if re.search(r"\bresistor\b",facts,re.I) and re.search(r"\b(?:across|voltage|potential difference)\b",facts,re.I):
        targets=[name for name,pattern in (
            ('I',r'\bcurrent\b'),('P',r'\bpower\b'),('E',r'\benergy(?: dissipated)?\b'),('Q',r'\bcharge\b'),
            ('R',r'\bresistance\b'),
        ) if re.search(pattern,request,re.I)]
        if not targets: return None
        if re.search(r"\b(?:two|three|series|parallel|alternating|AC|RMS)\b",facts,re.I):
            return 'missing','This route models one resistor at constant voltage. Give the voltage across that resistor and its resistance.'
        givens={'V':scaled(VOLTAGE,facts,{'mv':Q(1,1000)}),
                'R':scaled(RESIST,facts,{'kω':1000,'kilohm':1000,'kilohms':1000}),
                't':scaled(DURATION,facts,{'min':60,'minute':60,'minutes':60})}
        current=scaled(CURRENT,facts,{'ma':Q(1,1000)})
        if current is not None:
            givens['I']=current
        elif givens['R'] is None:
            # No known current and no known resistance: do not form R <-> I.
            if 'R' in targets: return 'missing','Give a measured current as well as voltage to infer an unknown resistance.'
            return outcome(targets,givens,{k:v for k,v in CIRCUIT.items() if k!='R'},'Assume a single ideal resistor at constant voltage.')
        if current is UNKNOWN and 'R' in targets:
            return 'missing','Give one unambiguous measurement of the current through the resistor.'
        if current==0 and givens['V'] not in (None,UNKNOWN,Q(0)):
            return 'missing','Nonzero voltage and zero current do not describe a single finite ideal resistor. Check for an open circuit or clarify the measurement.'
        if givens['R'] is None and current==0 and 'R' in targets:
            return 'missing','A zero current cannot determine a finite resistance by R = V/I; check the circuit or measurements.'
        if current not in (None,UNKNOWN) and givens['V'] not in (None,UNKNOWN):
            if givens['V']*current<0:
                return 'missing','For this passive resistor, voltage and current must use a consistent sign convention.'
            if givens['R'] not in (None,UNKNOWN) and givens['V']!=givens['R']*current:
                return 'missing','The stated voltage, current, and resistance disagree with V = IR. Which value should I use?'
        if givens['R'] not in (None,UNKNOWN) and givens['R']<=0:
            return 'missing','A zero or negative resistance cannot be used in I = V/R for this resistor model. Check the resistance and circuit.'
        if givens['t'] not in (None,UNKNOWN) and givens['t']<0:
            return 'missing','The elapsed time cannot be negative.'
        return outcome(targets,givens,CIRCUIT,'Assume a single ideal resistor at constant voltage.')
    return None

LABEL['speed']=('final speed','m/s')


# Bounded handoff: physical units, axis, time, and requested outputs must all bind.
_DIRECTION=r"east|west|north|south"
_SPEED_NUMBER=r"[0-9]{1,5}(?:\.[0-9]{1,6})?(?:/[1-9][0-9]{0,4})?"
_SPEED_UNIT=r"(?:km\s*/\s*h|cm\s*/\s*s|m\s*/\s*s)"
_SPEED=re.compile(rf"(?<![\w.+−-])(?P<n>{_SPEED_NUMBER})\s*(?P<u>{_SPEED_UNIT})(?![\w²³^/])",re.I)
_RAW_SPEED=re.compile(rf"(?<![\w.])[+−-]?{_SPEED_NUMBER}\s*{_SPEED_UNIT}(?![\w²³^/])",re.I)
_PRE_DIRECTION=re.compile(rf"\b(?P<dir>{_DIRECTION})(?:wards?)? +at\s*$",re.I)
_POST_DIRECTION=re.compile(rf"^\s*(?:toward(?:s)? +)?(?P<dir>{_DIRECTION})(?:wards?)?\b",re.I)
_MOTION_REQUEST=re.compile(r"\b(?:find|calculate|determine|give|what(?:'s|’s| +is| +are))\s+(?:me\s+)?(?:the\s+)?(?P<asks>[^.!?]{1,130})[.!?]?\s*$",re.I)
_OUTPUT_LABELS={'signed net force':'net force','signed acceleration':'acceleration','signed displacement':'displacement','total distance':'distance','distance traveled':'distance','distance travelled':'distance',
                'displacement':'displacement','distance':'distance','net force':'net force','acceleration':'acceleration'}
_TIME_WORDS=dict(zip("one two three four five six seven eight nine ten eleven twelve".split(),range(1,13)))
_T_VALUE=rf"(?:{_SPEED_NUMBER}|{'|'.join(_TIME_WORDS)})"
_TIME_VALUE=rf"(?P<t>{_T_VALUE})\s*(?P<unit>milliseconds?|ms|seconds?|secs?|s|minutes?|min)"
_TIME_SCAN=re.compile(rf"(?<![\w.\-/+−]){_TIME_VALUE}\b",re.I)
_MASS_BIND=re.compile(rf"(?<![\w.\-/+−])(?P<n>{_SPEED_NUMBER})\s*(?P<u>kg|g)\b(?!\s*[/^])",re.I)
_AXIS_SIGN={'east':('east',1),'west':('east',-1),'north':('north',1),'south':('north',-1)}
_MOTION_CONTEXT=re.compile(r"\b(?:cart|sled|runner|bicycle|bike|cyclist|tram|skater|trolley|train|car)\b",re.I)
_AMBIGUOUS_MOTION=re.compile(r"\b(?:may|quoted|not|isn't|isn’t|wasn't|wasn’t|unless|maybe|uncertain|either|or|versus|example|ignoring|except|second cart|another|respectively)\b",re.I)

def directional_motion(query):
    if type(query) is not str or not 36<=len(query)<=500 or any(c in query for c in '\r\n"“”'):
        return None
    if not _MOTION_CONTEXT.search(query) or not re.search(r"\bconstant acceleration\b|\bacceleration (?:is|was|stays|remains) constant\b",query,re.I):
        return None
    if _AMBIGUOUS_MOTION.search(query) or not (m:=_MOTION_REQUEST.search(query)):
        return None
    raw=tuple(' '.join(piece.lower().removeprefix('the ').split()) for piece in re.split(r",\s*(?:and\s+)?|\s+and\s+",m['asks']))
    if not raw or any(goal not in _OUTPUT_LABELS for goal in raw):
        return None
    wants=tuple(_OUTPUT_LABELS[goal] for goal in raw)
    if len(set(wants))!=len(wants):
        return None
    text=query[:m.start()]
    # Require a clear chronology and a single direction adjacent to each unsigned speed.
    candidates=list(_SPEED.finditer(text))
    if len(candidates)!=2 or len(list(_RAW_SPEED.finditer(text)))!=2:
        return None
    v0,v1=candidates
    if len(list(_MOTION_CONTEXT.finditer(text)))!=1:
        return 'missing','Which one moving object has both listed velocities? I won’t combine data from separate objects.'
    if re.search(r"\b(?:mph|knots?|ft\s*/\s*s|miles?\s+per\s+hour|feet\s+per\s+second)\b",text,re.I):
        return 'missing','There is an additional or unsupported speed. Give only the initial and final velocities in m/s, cm/s, or km/h.'
    lead=text[max(0,v0.start()-54):v0.start()]
    bridge=text[v0.end():v1.start()]
    if not re.search(r"\b(?:then|later|ends?|finishes?|becomes?|after|finally)\b",bridge,re.I) and not (
            re.search(r"\b(?:from|initially|starts?|initial)\b",lead,re.I) and re.search(r"\b(?:to|final(?:ly)?)\b",bridge,re.I)) and not re.search(r"\blater\b",text[v1.end():],re.I):
        return None
    directions=[]
    for speed in candidates:
        before=_PRE_DIRECTION.search(text[:speed.start()])
        after=_POST_DIRECTION.match(text[speed.end():])
        if not (before or after) or before and after and before['dir'].lower()!=after['dir'].lower():
            return None
        directions.append((before or after)['dir'].lower())
    (axis,a),(axis2,b)=map(_AXIS_SIGN.get,directions)
    if axis!=axis2:
        return 'missing','These velocities point along different axes. I won’t treat this as straight-line motion; give vector components if that’s the intended model.'
    if any(ch in text for ch in '=') or re.search(r"\b(?:positive|negative|axis)\b",text,re.I):
        axes=re.findall(r"\b(east|west|north|south)\s+is\s+positive\b",text,re.I)
        if len(axes)!=1 or _AXIS_SIGN[axes[0].lower()][0]!=axis or text.count('='):
            return 'missing','Please use signed initial and final velocities with your chosen axis. I won’t override a sign convention.'
        axis=axes[0].lower()
        if axis in ('west','south'):
            a,b=-a,-b
    if re.search(r"(?:[0-9]|\s)(?:km|cm|m)\s*/\s*s\s*(?:²|\^\s*2)",text,re.I):
        return 'missing','There is also a stated acceleration. Confirm whether to calculate it from the velocities and time or use the stated value.'
    times=list(_TIME_SCAN.finditer(text))
    if len(times)!=1:
        return None
    elapsed=times[0]
    if elapsed.start()<=v0.end():
        return 'missing','Is that time measured between the two velocities? Give the elapsed time for that interval.'
    if not (re.search(r"\b(?:after|over|in|for)\s*$",text[:elapsed.start()],re.I) or re.match(r"\s+(?:later|elapsed)\b",text[elapsed.end():],re.I)):
        return None
    t=elapsed['t'].lower()
    unit=elapsed['unit'].lower()
    suffix='ms' if unit.startswith('milli') or unit=='ms' else 'min' if unit.startswith('min') else 's'
    u0=''.join(v0['u'].lower().split()); u1=''.join(v1['u'].lower().split())
    typed=(f"Motion setup: initial velocity={'-' if a<0 else ''}{v0['n']} {u0}; "
           f"final velocity={'-' if b<0 else ''}{v1['n']} {u1}; "
           f"elapsed time={_TIME_WORDS.get(t,t)} {suffix}")
    masses=list(_MASS_BIND.finditer(text))
    if 'net force' in wants and len(masses)!=1:
        return 'missing','For net force, give one confirmed mass for this cart, as well as the two velocities and elapsed time.'
    if masses and len(masses)==1:
        typed+=f"; mass={masses[0]['n']} {masses[0]['u'].lower()}"
    answer=motion_setup(typed+'. Find: '+', '.join(wants)+'.')
    if answer and answer[0]=='worked':
        return answer[0],f"Taking {axis} as positive. "+answer[1]
    return answer

_WRONG_UNIT_SUBST=re.compile(r"(?m)^[ \t]*(?:Step [0-9]{1,2}:[ \t]*(?:Hark, I did the maths, fam:[ \t]*)?)?(?:[−+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*)?(?:km|cm|m)\s*/\s*(?:h|s)(?:[²³]|\^[23])?\s+at\s+(?:km|cm|m|h|s)\s*=",re.I)
_PHYSICAL_QUANTITY=re.compile(rf"(?<!\w)[+−-]?{_SPEED_NUMBER}\s*(?:km|cm|m)\s*/\s*(?:h|s)(?:[²³]|\^[23])?\b",re.I)
_PHYSICAL_INTENT=re.compile(r"\b(?:acceleration|velocity|speed|distance|displacement|runner|cart|sled|ball|net force|thrown|from rest|speeds up)\b",re.I)

def reject_unit_substitution(query,view,packet):
    if (type(query) is not str or len(query)>520 or type(view) is not dict or view.get('mode')!='native'
            or type(view.get('text')) is not str or type(packet) is not dict or packet.get('schema')!=1
            or packet.get('safety_blocked') is not False or packet.get('producer') in {'safety','support','parser_limit'}
            or type(packet.get('context')) is not dict or packet['context'].get('quiz_pending') is not False
            or not _PHYSICAL_QUANTITY.search(query)
            or (not _PHYSICAL_INTENT.search(query) and len(_PHYSICAL_QUANTITY.findall(query))<2)
            or not _WRONG_UNIT_SUBST.search(view['text'])
            or re.search(r"\b(?:m|s|km|cm|h)\s*=",query,re.I)):
        return None
    if re.search(r"\baverage speed\b",query,re.I):
        return ("I couldn’t bind the trip measurements. Average speed is total distance divided by total elapsed time, including any stops. "
                "Give a distance and speed or elapsed time for each leg, plus any stop duration.")
    return ("I couldn’t verify that physics calculation. The units are not algebra variables. "
            "For straight-line constant acceleration, specify the starting and ending velocities with directions and the elapsed time. "
            "For a time at a position, give the initial velocity, signed acceleration, and signed displacement.")

# Overdetermined constant acceleration: an independent displacement must agree
# with the time implied by velocity and acceleration, not be discarded.
_CONSISTENCY_FIELDS={
    "initial velocity":("u","m/s"),"final velocity":("v","m/s"),
    "acceleration":("a","m/s^2"),"displacement":("d","m"),
}
_CONSISTENCY_HELP=("Use “Check motion: initial velocity=0 m/s; final velocity=12 m/s; "
                   "acceleration=2 m/s^2; displacement=36 m. Find elapsed time.” Give signed inputs on one axis.")
_CHECK_MOTION=re.compile(r"^check motion\s*:\s*(?P<fields>.+?)\.\s*(?:find|check)\s+(?:the\s+)?elapsed time[.?!]?$",re.I)
_REST_TIME_ASK=re.compile(r"\b(?:how long (?:did|does|would) (?:this|that|it) take|find (?:the )?(?:elapsed )?time|what (?:is|was) (?:the )?elapsed time)[.?!]?\s*$",re.I)
_REST_ACCEL_VALUE=re.compile(rf"(?<![\w.+−-])(?P<n>{_SPEED_NUMBER})\s*(?P<u>cm|m)\s*/\s*s\s*(?:²|\^\s*2)\b",re.I)
_REST_PATH=re.compile(rf"\b(?:travel(?:l)?ed|travel(?:l)?ing|travels|covers|covering|cover(?:ed)?|goes|going)\s+(?P<n>{_SPEED_NUMBER})\s*(?P<u>km|cm|m)\b(?!\s*[/^])",re.I)
_REST_OBJECT=re.compile(r"\b(?:cart|trolley|scooter|cyclist|skater|sled|runner|bicycle)\b",re.I)
_REST_UNIFORM=re.compile(r"\b(?:uniformly|constant acceleration|acceleration (?:is|was|remains) constant)\b",re.I)
_REST_GOAL=re.compile(r"\b(?:reaches|attains|ends at|gets to)\s*$",re.I)

def consistent_motion_time(u,v,a,d):
    if a:
        t=(v-u)/a
        implied=(u+v)*t/2
        if t<0:
            return 'missing','The given velocities and acceleration imply a time before the stated start. Check which signs and readings belong to this interval.'
        if implied!=d:
            return 'missing',(f'The motion givens conflict: the velocities and acceleration imply {num(implied)} m of signed displacement, not {num(d)} m. '
                              'Check the readings; there is no elapsed time satisfying all four givens.')
        return 'worked',(f'Elapsed time = {num(t)} s.\n'
                         f'1. Use v = u + at: ({num(v)} − ({num(u)})) / ({num(a)}) = {num(t)} s.\n'
                         f'2. Check the independent displacement: (u + v)t/2 = {num(implied)} m, matching the given value.')
    if u!=v:
        return 'missing','Zero acceleration requires equal initial and final velocities. Check the readings; there is no elapsed time satisfying them all.'
    if not u:
        return ('missing','With zero velocity throughout, the object cannot have nonzero displacement.' if d else
                'A stationary object with zero displacement does not determine an elapsed time.')
    t=d/u
    if t<0:
        return 'missing','The signed displacement opposes the constant velocity. Check the directions before using a time.'
    return 'worked',f'Elapsed time = {num(t)} s. With zero acceleration and matching velocities, t = Δx/u = ({num(d)} m)/({num(u)} m/s).'

def motion_consistency(query):
    if type(query) is not str or len(query)>440 or '\n' in query:
        return None
    if re.match(r"^check motion\b",query.strip(),re.I):
        if not (m:=_CHECK_MOTION.fullmatch(query.strip())):
            return 'missing',_CONSISTENCY_HELP
        givens={}
        for segment in m['fields'].split(';'):
            name,sep,value=segment.partition('=')
            key=_CONSISTENCY_FIELDS.get(' '.join(name.lower().split()))
            if not sep or not key or key[0] in givens:
                return 'missing',_CONSISTENCY_HELP
            try:
                q=parse_qty(value.strip().replace('−','-'))
                if q.dim!=parse_qty('1 '+key[1]).dim:
                    return 'missing',f"Use units compatible with {key[1]} for {name.strip()}."
            except (ValueError,SyntaxError,ArithmeticError):
                return 'missing',_CONSISTENCY_HELP
            givens[key[0]]=q.n
        if len(givens)!=4:
            return 'missing',_CONSISTENCY_HELP
        return consistent_motion_time(**givens)
    if (any(ch in query for ch in '"“”') or _AMBIGUOUS_MOTION.search(query) or len(_REST_OBJECT.findall(query))!=1
            or not REST.search(query) or not _REST_UNIFORM.search(query) or not _REST_TIME_ASK.search(query)
            or not re.search(r"\b(?:speeds up|accelerates|picks up speed)\b",query,re.I)):
        return None
    velocities=list(_RAW_SPEED.finditer(query))
    if len(velocities)!=1:
        return None
    vmatch=velocities[0]
    if not _REST_GOAL.search(query[:vmatch.start()]):
        return None
    aa=list(_REST_ACCEL_VALUE.finditer(query))
    dd=list(_REST_PATH.finditer(query))
    if len(aa)!=1 or len(dd)!=1 or re.search(r"\b(?:north|south|east|west|reverse|backtrack|opposite|second interval)\b",query,re.I):
        return None
    try:
        final=parse_qty(vmatch[0]).n
        accel=parse_qty(aa[0]['n']+' '+aa[0]['u']+'/s^2').n
        distance=parse_qty(dd[0]['n']+' '+dd[0]['u']).n
    except (ValueError,SyntaxError,ArithmeticError):
        return None
    if final<=0 or accel<=0:
        return None
    return consistent_motion_time(Q(0),final,accel,distance)

# When a user explicitly says what quantity to convert, treat the final
# sentence as a dimensioned calculation rather than reinterpreting the prose.
_CONVERT_UNIT=r"(?:kg|g|km|cm|m|ms|min|s|h)(?:\s*/\s*(?:ms|min|s|h)(?:\s*(?:²|\^\s*2))?)?"
_CONTEXTUAL_CONVERT=re.compile(rf"(?:^|[.!?]\s+)convert\s+(?P<n>[+-]?{_SPEED_NUMBER})\s*(?P<source>{_CONVERT_UNIT})\s+(?:to|into)\s+(?P<target>{_CONVERT_UNIT})[.?]?\s*$",re.I)
_NON_COMMAND_CONVERT=re.compile(r"\b(?:not|example|quote|if|should i|don.t|do not|without|hypothetical)\b",re.I)

def contextual_mechanical_conversion(query):
    if type(query) is not str or not 30<=len(query)<=480 or any(x in query for x in '\n\r"“”'):
        return None
    if not (m:=_CONTEXTUAL_CONVERT.search(query.replace('−','-'))) or not m.start():
        # Preserve the original standalone conversion route and its presentation.
        return named_mechanical_conversion(query)
    context=query[:m.start()]
    if _NON_COMMAND_CONVERT.search(context):
        return None
    unit=lambda s:''.join(s.lower().replace('²','^2').split())
    source=unit(m['source']); target=unit(m['target'])
    try:
        n=parse_qty(m['n']+' '+source)
        per=parse_qty('1 '+target)
    except (ValueError,SyntaxError,ArithmeticError):
        return None
    if n.dim!=per.dim:
        return 'missing',f'{source} and {target} do not measure the same dimension. Confirm the target unit.'
    out=n.n/per.n
    return 'worked',f"{num(Q(m['n']))} {source} = {num(out)} {target}.\nConvert both units to their SI scale, then divide the source quantity by the size of one {target}."

# Explicit worksheet. Parsing supplies typed givens; the solver uses one model,
# with signed quantities and a single constant-acceleration interval.
_WORK_MOTION=re.compile(r"^motion worksheet\s*:\s*(.+?)\.\s*find\s+(?:the\s+)?([a-z ]+?)[.?!]?$",re.I)
_WORK_SYMBOLS={name:key for key,(name,_) in LABEL.items() if key in ('u','v','a','s','t')}
_WORK_HELP=("Use signed measurements on one axis with constant acceleration. Example: “Motion worksheet: "
            "initial velocity=0 m/s; final velocity=12 m/s; displacement=36 m. Find elapsed time.” "
            "If solving for something other than time, include the elapsed time.")
_CONFLICT='The givens are inconsistent for one interval of constant acceleration.'
_MOTION_LAWS='Use v = u + at and Δx = ut + at²/2 for constant acceleration on one signed axis.'


def _worksheet_time(g):
    from math import isqrt
    u,v,a,x=(g.get(key) for key in ('u','v','a','s'))
    if len(g)<3:
        return 'missing','Elapsed time is not unique from those givens. Supply at least three independent signed measurements.'
    equations=[]
    if { 'u','v','a' } <= g.keys():
        equations.append(((u-v,a,Q(0)),'v = u + at'))
    if { 'u','v','s' } <= g.keys():
        equations.append(((-2*x,u+v,Q(0)),'2Δx = (u + v)t'))
    if { 'u','a','s' } <= g.keys():
        equations.append(((-x,u,a/2),'Δx = ut + at²/2'))
    if { 'v','a','s' } <= g.keys():
        equations.append(((-x,v,-a/2),'Δx = vt − at²/2'))
    active=[(p,label) for p,label in equations if any(p)]
    if not active:
        return 'missing','Elapsed time is not unique. The given motion equations hold for every positive time.'
    (c,b,h),label=min(active,key=lambda pair: 2 if pair[0][2] else (1 if pair[0][1] else 0))
    detail=f"{label} gives ({num(h)})t² + ({num(b)})t + ({num(c)}) = 0 in SI units."
    roots=[]
    if h:
        if h<0: c,b,h=-c,-b,-h
        delta=b*b-4*h*c
        if delta<0:
            return 'missing',f'There is no real time for these givens. {detail} Its discriminant is {num(delta)}.'
        nr,dr=isqrt(delta.numerator),isqrt(delta.denominator)
        if nr*nr==delta.numerator and dr*dr==delta.denominator:
            r=Q(nr,dr)
            roots=[(-b-r)/(2*h),(-b+r)/(2*h)]
        elif all(p[0]*h==c*p[2] and p[1]*h==b*p[2] for p,_ in active):
            # An irreducible rational quadratic shares an irrational root with a
            # polynomial of degree <=2 only when the latter is proportional.
            shown=[]
            if b<0 and b*b>delta:
                shown.append(f'({num(-b)} − √({num(delta)}))/{num(2*h)} s')
            if b<=0 or delta>b*b:
                shown.append(f'({num(-b)} + √({num(delta)}))/{num(2*h)} s')
            if shown:
                return 'worked',_worksheet_time_text(shown,detail)
    elif b:
        roots=[-c/b]
    valid=[]
    for t in sorted(set(roots)):
        if t<0 or not all(p[0]+p[1]*t+p[2]*t*t==0 for p,_ in equations):
            continue
        if t==0 and ((u is not None and v is not None and u!=v) or (x is not None and x!=0)):
            continue
        valid.append(f'{num(t)} s')
    if not valid:
        return 'missing',f'{_CONFLICT} No nonnegative time satisfies every given measurement. {detail}'
    return 'worked',_worksheet_time_text(valid,detail)


def _worksheet_time_text(roots,detail):
    if len(roots)==1:
        return f'Elapsed time = {roots[0]}.\n1. {detail}\n2. Keep the nonnegative solution that satisfies all givens.'
    return f'Elapsed time can be {" or ".join(roots)}.\n1. {detail}\n2. Both times satisfy the givens. Specify which encounter you mean to select one.'


def solve_motion_worksheet(g,target):
    if target in g:
        return 'missing','That quantity is already given. Choose a different quantity to solve for.'
    if target=='t':
        return _worksheet_time(g)
    if 't' not in g:
        return 'missing','Give the elapsed time to solve for that quantity in this worksheet, or ask it to find elapsed time first.'
    t=g['t']
    if t<0:
        return 'missing','Elapsed time cannot be negative.'
    rows={'u':(Q(1),Q(0)),'v':(Q(1),t),'a':(Q(0),Q(1)),'s':(t,t*t/2)}
    constraints=[(*rows[k],g[k],k) for k in rows if k in g]
    for i,j,w,_ in constraints:
        if not (i or j) and w:
            return 'missing',_CONFLICT+' A zero elapsed time requires zero displacement.'
    p,q=rows[target]
    for i,j,w,k in constraints:
        for l,m,z,k2 in constraints:
            det=i*m-j*l
            if not det: continue
            u,a=(w*m-j*z)/det,(i*z-w*l)/det
            if not all(I*u+J*a==W for I,J,W,_ in constraints):
                return 'missing',_CONFLICT+f' Solving from {LABEL[k][0]} and {LABEL[k2][0]} disagrees with another reading.'
            value=p*u+q*a
            name,unit=LABEL[target]
            expr={'u':'u','v':'u + at','a':'a','s':'ut + at²/2'}[target]
            return 'worked',(f'{name.capitalize()} = {num(value)} {unit}.\n1. {_MOTION_LAWS}\n'
                    f'2. At t = {num(t)} s, use {LABEL[k][0]} and {LABEL[k2][0]} to get '
                    f'u = {num(u)} m/s and a = {num(a)} m/s².\n3. Evaluate {expr}; check against every supplied measurement.')
    nonzero=[(i,j,w) for i,j,w,_ in constraints if i or j]
    if nonzero:
        i,j,w=nonzero[0]
        if any((I*w!=i*W if i else J*w!=j*W) for I,J,W in nonzero):
            return 'missing',_CONFLICT
        if p*j==q*i:
            val=(p/i if i else q/j)*w
            name,unit=LABEL[target]
            return 'worked',f'{name.capitalize()} = {num(val)} {unit}.\n{_MOTION_LAWS} Substitute t = {num(t)} s into the given relation.'
    if not (p or q):
        return 'worked',f'{LABEL[target][0].capitalize()} = 0 {LABEL[target][1]}.\nAt t = 0 s, the displacement terms are both zero.'
    return 'missing',f'The {LABEL[target][0]} is not unique from those givens. At t = {num(t)} s, supply an independent measurement.'


def motion_worksheet(query):
    if type(query) is not str or not re.match(r"^motion worksheet\b",query.strip(),re.I):
        return None
    if len(query)>480 or '\n' in query or '\r' in query or not (match:=_WORK_MOTION.fullmatch(query.strip())):
        return 'missing',_WORK_HELP
    fields,target=match.groups()
    target=_WORK_SYMBOLS.get(' '.join(target.lower().split()))
    if not target:
        return 'missing',_WORK_HELP
    givens={}
    for field in fields.split(';'):
        key,sep,text=field.partition('=')
        name=' '.join(key.lower().split())
        if not sep or not (key:=_WORK_SYMBOLS.get(name)) or key in givens:
            return 'missing',_WORK_HELP
        unit=LABEL[key][1].replace('²','^2')
        try:
            value=parse_qty(text.strip().replace('−','-').replace('²','^2'))
            if value.dim!=parse_qty('1 '+unit).dim:
                return 'missing',f'Use units compatible with {unit} for {name}.'
        except (ValueError,ArithmeticError):
            return 'missing',_WORK_HELP
        givens[key]=value.n
    return solve_motion_worksheet(givens,target)


_NATIVE_DISTANCE_SPEED_TIME=re.compile(r"^Time\s*=\s*distance\s*÷\s*speed\s*=",re.I)
_CHANGED_SPEED=re.compile(r"\b(?:speeds? up|speeding up|slows? (?:down|to)|slowing|accelerat(?:es?|ed|ing|ion)|decelerat(?:es?|ed|ing|ion)|(?:increased|decreased|increases|decreases) (?:its |the )?speed|(?:final|ending) (?:speed|velocity))\b",re.I)
_CHANGE_NEGATED=re.compile(r"\b(?:not|never|without|no|doesn.t|didn.t|isn.t|is not)\b[^,.;?!]{0,20}$",re.I)
_AVG_GIVEN=re.compile(rf"\b(?:average|mean) speed\b(?: (?:over|for)\b[^,.;?!]{{1,45}})?\s*(?:was|is|of|=|:)\s*{_SPEED_NUMBER}\s*(?:km/h|m/s|cm/s)\b",re.I)
_FINAL_ROLE=re.compile(r"\b(?:reach(?:es|ed)?|attains?|ends at|gets to|speeds up to)\s+(?:(?:a|the|its)\s+(?:final\s+)?(?:speed|velocity)\s+of\s+)?$",re.I)
_FROM_REST_UNIFORM=re.compile(r"\b(?:speeds? up at a constant rate|accelerates? at a constant rate|speeds? up uniformly)\b",re.I)
_SINGLE_INTERVAL=re.compile(r"\b(?:unless|suppos(?:e|ing)|what if|compare|hypothetical|perhaps|maybe|each|another|second run|two runs|two legs|two stages|turns|reverse[sd]?|reversing|backtracks?|returns?|bends?|curved)\b",re.I)

def check_speed_model(query,view,packet):
    if (type(query) is not str or not 10<=len(query)<=520 or type(view) is not dict or view.get("mode")!="native"
            or type(view.get("text")) is not str or not _NATIVE_DISTANCE_SPEED_TIME.match(view["text"])
            or type(packet) is not dict or packet.get("schema")!=1 or packet.get("safety_blocked") is not False
            or packet.get("producer") in {"safety","support","parser_limit"}
            or type(packet.get("context")) is not dict or packet["context"].get("quiz_pending") is not False
            or '\n' in query or any(c in query for c in '"“”')):
        return None
    if average:=explicit_average_duration(query):
        return average
    if _AVG_GIVEN.search(query):
        return None
    if not any(not _CHANGE_NEGATED.search(query[max(0,m.start()-26):m.start()]) for m in _CHANGED_SPEED.finditer(query)):
        return None
    velocities=list(_RAW_SPEED.finditer(query))
    distances=list(_REST_PATH.finditer(query))
    rests=list(REST.finditer(query))
    numbers=re.findall(r"(?<!\w)[+−-]?\d+(?:\.\d+)?\b",query)
    if (len(rests)==1 and not _CHANGE_NEGATED.search(query[max(0,rests[0].start()-26):rests[0].start()])
            and (_REST_UNIFORM.search(query) or _FROM_REST_UNIFORM.search(query))
            and len(_REST_OBJECT.findall(query))==1 and len(velocities)==len(distances)==1
            and len(numbers)==2 and not _SINGLE_INTERVAL.search(query)):
        v,d=velocities[0],distances[0]
        if _FINAL_ROLE.search(query[:v.start()]) and not re.search(r"\b(?:west|east|north|south|opposite|towards|away)\b",query,re.I):
            try:
                final=parse_qty(v[0]).n
                displacement=parse_qty(d["n"]+" "+d["u"]).n
            except (ValueError,ArithmeticError):
                pass
            else:
                if final>0 and displacement>0:
                    outcome=solve_motion_worksheet({"u":Q(0),"v":final,"s":displacement},"t")
                    if outcome[0]=="worked":
                        return "offline_applied_physics",outcome[1]+"\nThe final speed is not the average speed."
    return ("focus_missing","Distance ÷ speed gives elapsed time only if that speed is the average for the whole interval. "
            "If the object sped up or slowed down, give its average speed, or confirm constant acceleration and "
            "enter the measured initial velocity, final velocity, and signed displacement in the Motion worksheet.")


# Explicit final-clause conversion, separate from extraction of event facts.
# It does not guess an antecedent from similar measurements elsewhere.
_SPOKEN_UNIT_PATTERNS=(
    (r"(?:m/s(?:\^2|²)|met(?:er|re)s? per second squared)","m/s^2"),
    (r"(?:cm/s(?:\^2|²)|centimet(?:er|re)s? per second squared)","cm/s^2"),
    (r"(?:km/h|kilomet(?:er|re)s? per hour)","km/h"),
    (r"(?:m/s|met(?:er|re)s? per second)","m/s"),
    (r"(?:cm/s|centimet(?:er|re)s? per second)","cm/s"),
    (r"(?:newtons?|n)","N"),
    (r"(?:cm|centimet(?:er|re)s?)","cm"),
    (r"(?:km|kilomet(?:er|re)s?)","km"),
    (r"(?:m|met(?:er|re)s?)","m"),
)
_SPOKEN_UNITS="(?:"+"|".join(p for p,_ in _SPOKEN_UNIT_PATTERNS)+")"
_NAME_CONVERT=re.compile(r"(?:[.?!]\s+)(?:using [^,.?!;]{1,76},\s+)?(?:please\s+)?convert\s+(?P<from>.+?)\s+(?:to|into)\s+(?P<to>"+_SPOKEN_UNITS+r")[.?!]?\s*$",re.I)
_EXPLICIT_UNIT_VALUE=re.compile(rf"^(?:(?:this|that)\s+)?(?P<qty>[+−-]?{_SPEED_NUMBER})\s*(?P<unit>{_SPOKEN_UNITS})(?:\s+(?:speed|velocity|acceleration|force))?$",re.I)
_REFER_UNIT_VALUE=re.compile(r"^(?:the|this|that)\s+(?:speed|velocity|acceleration|force|reading|value)$",re.I)

def _spoken_unit(unit):
    return next(code for pattern,code in _SPOKEN_UNIT_PATTERNS if re.fullmatch(pattern,unit,re.I))

def named_mechanical_conversion(query):
    if not (m:=_NAME_CONVERT.search(query)):
        return None
    if re.search(r"\b(?:pretend|hypothetical|for example|sample prompt|quote|should i ask)\b",query[:m.start()],re.I):
        return None
    target=_spoken_unit(m['to'])
    source=m['from'].strip()
    if _REFER_UNIT_VALUE.fullmatch(source):
        if source.casefold().endswith('acceleration') and target=='N':
            return 'missing','Acceleration and force are different quantities. To calculate net force in newtons, use F = ma with the object’s mass and acceleration.'
        return 'missing','Give the exact number and unit to convert; I won’t pick a measurement from the surrounding story.'
    if not (heard:=_EXPLICIT_UNIT_VALUE.fullmatch(source)):
        return None
    unit=_spoken_unit(heard['unit'])
    try:
        qty=parse_qty(heard['qty'].replace('−','-')+' '+unit)
        size=parse_qty('1 '+target)
    except (ValueError,ArithmeticError):
        return None
    if qty.dim!=size.dim:
        return 'missing',f'{unit} and {target} measure different quantities; they do not convert directly.'
    out=qty.n/size.n
    return 'worked',f"{num(Q(heard['qty'].replace('−','-')))} {unit} = {num(out)} {target}.\nDo the unit conversion on the explicitly named quantity, not on a different reading from the story."


_AVERAGE_TRIP=re.compile(
    rf"\b(?:average|mean) speed for (?:the )?(?:whole|entire) "
    rf"(?P<d>{_SPEED_NUMBER})\s*(?P<du>cm|m|km)\s+(?:trip|journey|interval|route|run)"
    rf"\s*(?:was|is|=|:)\s*(?P<v>{_SPEED_NUMBER})\s*(?P<vu>cm/s|m/s|km/h)\b(?!\s*\^|²)",re.I)
_SECONDS_REQUEST=re.compile(r"\b(?:how long|how much time|elapsed time|duration)\b",re.I)

def explicit_average_duration(query):
    if not _SECONDS_REQUEST.search(query) or not (m:=_AVERAGE_TRIP.search(query)):
        return None
    if re.search(r"\b(?:suppose|if|not|hypothetical|estimated|maybe|two (?:trips|routes)|compare)\b",query,re.I):
        return None
    try:
        d=parse_qty(m['d']+' '+m['du'].lower()).n
        v=parse_qty(m['v']+' '+m['vu'].lower()).n
    except (ValueError,ArithmeticError):
        return None
    if not (d>0 and v>0):
        return None
    seconds=d/v
    return ("offline_applied_physics",
            f"Elapsed time = {num(seconds)} s.\nThe stated average speed covers the whole trip, so "
            f"t = distance ÷ average speed = ({num(d)} m) ÷ ({num(v)} m/s) = {num(seconds)} s.")
