from __future__ import annotations
"""Work through user-supplied acyclic formulas with bounded, exact unit arithmetic."""
import ast
from dataclasses import dataclass
from fractions import Fraction as Q
import re

FORM=re.compile(r"^(?:use (?:these |the following )?equations|solve with equations)\s*:\s*(.+?)\.\s*given\s*:\s*(.+?)\.\s*(?:find|solve for)\s*:\s*([A-Za-z0-9_Ω, */^+()-]+)[.?!]?$",re.I)
NAME=re.compile(r"[A-Za-z][A-Za-z0-9_]{0,13}")
QTY_UNIT=r"\s*([A-Za-zΩ/*·^()0-9 -]{0,28})"
NUM=re.compile(r"([+-]?\d{1,8}(?: */ *\d{1,8}|(?:\.\d{1,8})?(?:[eE][+-]?\d{1,2})?))" + QTY_UNIT)
LEADING_DOT_NUM=re.compile(r"([+-]?\.[0-9]{1,8}(?:[eE][+-]?[0-9]{1,2})?)(?!\d)" + QTY_UNIT)
DIMENSION_UNITS=("kg","m","s","A","K")
EMPTY=(0,0,0,0,0)

@dataclass(frozen=True)
class Qty:
    n:Q
    dim:tuple[int,int,int,int,int]=EMPTY
    def add(self,b,sign=1):
        if self.dim!=b.dim: raise ValueError("cannot add or subtract quantities with different units")
        return Qty(self.n+sign*b.n,self.dim)
    def mult(self,b,sign=1):
        return bounded(Qty(self.n*b.n if sign==1 else self.n/b.n,tuple(a+sign*v for a,v in zip(self.dim,b.dim))))
    def power(self,p):
        if not -4<=p<=4: raise ValueError("power must be a small integer from −4 to 4")
        return bounded(Qty(self.n**p,tuple(p*d for d in self.dim)))

def bounded(q):
    if q.n.numerator.bit_length()>160 or q.n.denominator.bit_length()>160 or any(abs(d)>16 for d in q.dim):
        raise ValueError("result exceeds the supported numeric or unit bounds")
    return q

UNITS={
 "1":Qty(Q(1)), "rad":Qty(Q(1)), "K":Qty(Q(1),(0,0,0,0,1)), "kg":Qty(Q(1),(1,0,0,0,0)), "g":Qty(Q(1,1000),(1,0,0,0,0)),
 "m":Qty(Q(1),(0,1,0,0,0)), "cm":Qty(Q(1,100),(0,1,0,0,0)), "km":Qty(Q(1000),(0,1,0,0,0)),
 "ms":Qty(Q(1,1000),(0,0,1,0,0)),
 "s":Qty(Q(1),(0,0,1,0,0)), "min":Qty(Q(60),(0,0,1,0,0)), "h":Qty(Q(3600),(0,0,1,0,0)),
 "A":Qty(Q(1),(0,0,0,1,0)), "mA":Qty(Q(1,1000),(0,0,0,1,0)),
 "N":Qty(Q(1),(1,1,-2,0,0)), "J":Qty(Q(1),(1,2,-2,0,0)), "W":Qty(Q(1),(1,2,-3,0,0)), "mW":Qty(Q(1,1000),(1,2,-3,0,0)),
 "V":Qty(Q(1),(1,2,-3,-1,0)), "mV":Qty(Q(1,1000),(1,2,-3,-1,0)),
 "Ω":Qty(Q(1),(1,2,-3,-2,0)), "kΩ":Qty(Q(1000),(1,2,-3,-2,0)), "C":Qty(Q(1),(0,0,1,1,0)),
 "Pa":Qty(Q(1),(1,-1,-2,0,0)), "kPa":Qty(Q(1000),(1,-1,-2,0,0)), "MPa":Qty(Q(1000000),(1,-1,-2,0,0)),
 "Hz":Qty(Q(1),(0,0,-1,0,0)), "kHz":Qty(Q(1000),(0,0,-1,0,0)), "MHz":Qty(Q(1000000),(0,0,-1,0,0)),
 "mm":Qty(Q(1,1000),(0,1,0,0,0)),
 "kJ":Qty(Q(1000),(1,2,-2,0,0)), "mJ":Qty(Q(1,1000),(1,2,-2,0,0)), "kW":Qty(Q(1000),(1,2,-3,0,0)),
}
BASE={"kg","m","s","A","N","J","W","V","Ω","C","Pa","K"}
PREFERRED={q.dim:k for k,q in UNITS.items() if k in BASE}
PREFERRED.update({(0,1,-1,0,0):"m/s",(0,1,-2,0,0):"m/s²",
                  (1,2,-2,0,-1):"J/K",(0,2,-2,0,-1):"J/(kg*K)"})
UNIT_TOKEN=re.compile(r"([A-Za-zΩ]+|1)(?:\^([+-]?[1-4]))?")
TRANSLATE=str.maketrans({"−":"-","×":"*","·":"*","²":"^2","³":"^3","⁻":"-"})

def parse_qty(text, *, explicit_given=False):
    if re.match(r"^[+-]?(?:\d{9}|\d{1,8} */ *\d{9})",text.strip()):
        raise ValueError("use at most eight digits in each part of a supplied fraction or number")
    if explicit_given:
        spelling=text.strip()
        # Unit 1 may follow a real separator, not absorb an oversized digit.
        if re.match(r"^[+-]?\d{0,8}\.\d{9}",spelling):
            raise ValueError("use at most eight fractional digits")
        if re.match(r"^[+-]?(?:\d{1,8}(?:\.\d{1,8})?|\.\d{1,8})[eE][+-]?\d{3}",spelling):
            raise ValueError("use at most two exponent digits")
    m=NUM.fullmatch(text.strip())
    if m is None and explicit_given:
        m=LEADING_DOT_NUM.fullmatch(text.strip())
    if not m: raise ValueError("write supplied values as a number followed by its unit")
    n,u=m.groups()
    try:
        if ex:=re.search(r"[eE]([+-]?\d+)$",n):
            if abs(int(ex[1]))>30:
                raise ValueError("use a scientific-notation exponent from −30 to 30")
        q=bounded(Qty(Q(n.replace(" ",""))))
    except ZeroDivisionError as exc:
        raise ValueError("a supplied fraction has a zero denominator") from exc
    u=u.strip().replace(" ","")
    if not u: return q
    group=re.fullmatch(r"([^()/]+)/\(([^()/]+)\)",u)
    if group:
        u=group[1]+"/"+group[2]
    if u.count("/")>1: raise ValueError("write compound units with one division sign")
    for i,part in enumerate(u.split("/")):
        for atom in part.split("*"):
            token=UNIT_TOKEN.fullmatch(atom)
            if not token or token[1] not in UNITS: raise ValueError("unsupported unit: "+atom)
            q=q.mult(UNITS[token[1]].power(int(token[2] or 1)),1 if i==0 else -1)
    return q

def fmt(q):
    unit=PREFERRED.get(q.dim)
    if unit is None:
        unit="·".join(k+(f"^{d}" if d!=1 else "") for k,d in zip(DIMENSION_UNITS,q.dim) if d)
    return str(q.n).replace("-","−")+(" "+unit if unit else "")

def assignments(text,parser):
    parts=text.split(";")
    if not 1<=len(parts)<=12: raise ValueError("use one to twelve semicolon-separated definitions")
    out={}
    for part in parts:
        if part.count("=")!=1: raise ValueError("each definition needs one equals sign")
        key,expr=map(str.strip,part.split("="))
        if not NAME.fullmatch(key): raise ValueError("invalid variable name: "+key)
        if key in out: raise ValueError("more than one definition for "+key)
        out[key]=parser(expr)
    return out

def expression(text):
    if not 1<=len(text)<=100 or not re.fullmatch(r"[A-Za-z0-9_Ω .^+*/()-]+",text):
        raise ValueError("formula uses syntax outside arithmetic")
    literals={}
    unit_alts="|".join(map(re.escape,sorted((k for k in UNITS if k!="1"),key=len,reverse=True)))
    # A spaced unit after a numeric literal is a quantity, not implicit
    # multiplication. Use an explicit * when multiplying by a variable.
    numeric_unit=re.compile(rf"(?<![\w.])([0-9]{{1,8}}(?:\.[0-9]{{1,8}})?) +((?:{unit_alts})(?:\^[+-]?[1-4])?(?:[*/](?:{unit_alts})(?:\^[+-]?[1-4])?){{0,4}})(?!\w)")
    def substitute(m):
        key=f"__qty_{len(literals)}"
        literals[key]=parse_qty(f"{m[1]} {m[2]}")
        return key
    s=numeric_unit.sub(substitute,text).replace("^","**")
    n=ast.parse(s,mode="eval").body
    if sum(1 for _ in ast.walk(n))>50: raise ValueError("formula is too large")
    return text,s,n,literals

def solve(q):
    if not 1<=len(q)<=620 or "\n" in q: return None
    m=FORM.fullmatch(q.strip().translate(TRANSLATE))
    if not m: return None
    try:
        rules=assignments(m[1],expression)
        values=assignments(m[2],lambda text: parse_qty(text,explicit_given=True))
        overlap=rules.keys() & values.keys()
        if overlap: raise ValueError("both a formula and a given value were supplied for "+", ".join(sorted(overlap)))
        requested={}
        for target in re.split(r",\s*(?:and\s+)?|\s+and\s+",m[3].strip(),flags=re.I):
            match=re.fullmatch(r"([A-Za-z][A-Za-z0-9_]{0,13})(?: (?:in|to) +([A-Za-zΩ0-9*/^+-]+))?",target.strip(),re.I)
            if not match: raise ValueError("list up to six variable names, optionally with output units")
            key,unit=match.groups()
            if key in requested: raise ValueError("more than one request for "+key)
            requested[key]=(parse_qty("1 "+unit),unit) if unit else None
        if len(requested)>6: raise ValueError("list up to six variable names")
        trace=[]
        def get(k,path=()):
            if k in values: return values[k]
            if k in path: raise ValueError("circular dependency: "+" → ".join((*path,k)))
            if k not in rules: raise ValueError("need a value or formula for "+k)
            label,source,node,literals=rules[k]
            deps={}
            def walk(n):
                if type(n) is ast.Name:
                    if n.id in literals: return literals[n.id]
                    dep=deps[n.id]=get(n.id,(*path,k))
                    return dep
                if type(n) is ast.Constant and type(n.value) in (int,float):
                    raw=ast.get_source_segment(source,n)
                    if not re.fullmatch(r"\d{0,8}(?:\.\d{0,8})?",raw) or raw=='.': raise ValueError("unsupported numeric constant")
                    return Qty(Q(raw))
                if type(n) is ast.UnaryOp and type(n.op) in (ast.UAdd,ast.USub):
                    value=walk(n.operand)
                    return Qty(-value.n,value.dim) if type(n.op) is ast.USub else value
                if type(n) is ast.BinOp:
                    a,b=walk(n.left),walk(n.right)
                    if type(n.op) is ast.Add: return bounded(a.add(b))
                    if type(n.op) is ast.Sub: return bounded(a.add(b,-1))
                    if type(n.op) is ast.Mult: return a.mult(b)
                    if type(n.op) is ast.Div: return a.mult(b,-1)
                    if type(n.op) is ast.Pow and b.dim==EMPTY and b.n.denominator==1: return a.power(int(b.n))
                raise ValueError("only basic arithmetic and small integer powers are supported")
            value=values[k]=walk(node)
            bindings=", ".join(f"{n} = {fmt(v)}" for n,v in deps.items())
            trace.append(f"{k} = {label}."+(f" With {bindings}, {k} = {fmt(value)}." if bindings else f" This gives {k} = {fmt(value)}."))
            return value
        results=[]; issues=[]
        for k,display in requested.items():
            try:
                value=get(k)
                if display:
                    target,unit=display
                    if target.dim!=value.dim:
                        raise ValueError(f"unit mismatch: the formula gives {fmt(value)}, which cannot be expressed in {unit}")
                    results.append(f"{k} = {str(value.n/target.n).replace('-', '−')} {unit}")
                else:
                    results.append(f"{k} = {fmt(value)}")
            except ZeroDivisionError: issues.append(f"{k}: division by zero")
            except ValueError as exc: issues.append(f"{k}: {exc}")
        summary="; ".join(results)
        outputs=([summary+".","Using your equations; the arithmetic and units are checked, not the physical assumptions behind the equations."] if results else [])+trace
        if issues: outputs+=["Couldn’t solve "+"; ".join(issues)+"."]
        return ("worked" if results else "missing"), "\n".join(outputs)
    except (ValueError,SyntaxError) as exc:
        return "missing","I couldn’t check those definitions: "+str(exc)+"."


# Scoped teaching-story helper: reject taking a suffix of a physical number.
# Callers determine whether the story belongs to their solver and supply its literal grammar.
def malformed_story_quantity(text, units, literal):
    # Unit names may have punctuation, so look at the surrounding glyphs instead of using \b.
    number=r"(?<![\w.,/+−×*^–—-])([+−-]*(?:[0-9]+[ \t]*/[ \t]*[0-9]+|[0-9.,][0-9.,/]*(?:[eExX×*^–—-][+−⁻-]?[0-9.,/⁰¹²³⁴⁵⁶⁷⁸⁹]+)*))"
    for m in re.finditer(rf"{number}\s*(?:{units})(?![\w/²³^])",text,re.I):
        prefix=text[:m.start(1)]
        if not re.fullmatch(literal,m[1]) or re.search(
            r"(?:[0-9](?:[eExX×*^–—][+−-]?|[ \t]*/)?|(?<!\w)[+−-])[ \t\u202f\xa0]+[+−-]?$",
            prefix,
        ):
            return True
    return False


_EXPLICIT_EVAL=re.compile(r"^(?:evaluate|calculate|compute|find the value of)\s*:?\s+([A-Za-z0-9_. +*/^()−-]+?)\s+(?:with|when|where|given)\s+(.+?)[.!?]?\s*$",re.I)
_NUMERIC_BINDING=re.compile(rf"({NAME.pattern})\s*=\s*([+−-]?(?:[0-9]{{1,8}}(?:\s*/\s*[0-9]{{1,8}}|\.[0-9]{{1,8}})?|\.[0-9]{{1,8}})(?:[eE][+−-]?[0-9]{{1,2}})?)")
_VARIABLE_ROLE=re.compile(r"\s*\.\s*Here\s+(.+?)\s+are\s+(?:two |three |four )?(?:named )?(?:algebra )?(?:variables|symbols),?\s+not\s+units[.!?]?\s*$",re.I)

def explicit_bound_variables(q):
    if type(q) is not str or not 14<=len(q)<=280 or '\n' in q or '\r' in q:
        return None
    role=_VARIABLE_ROLE.search(q)
    named_role=None
    if role:
        named_role=[t for t in re.split(r",\s*(?:and\s+)?|\s+and\s+",role[1].strip()) if t]
        if not all(NAME.fullmatch(t) for t in named_role):
            return None
        q=q[:role.start()]
    h=_EXPLICIT_EVAL.fullmatch(q)
    if not h:
        return None
    expr=h[1].strip().translate(TRANSLATE)
    binds=[]
    for item in re.split(r",\s*(?:and\s+)?|;|\s+and\s+",h[2]):
        m=_NUMERIC_BINDING.fullmatch(item.strip())
        if not m:
            return None
        binds.append((m[1],m[2].translate(TRANSLATE)))
    keys={k for k,_ in binds}
    try:
        _,_,tree,literals=expression(expr)
    except (ValueError,SyntaxError):
        return None
    names={n.id for n in ast.walk(tree) if type(n) is ast.Name}
    if (literals or not 2<=len(names)<=6 or len(binds)>8 or
        not any(len(n)>1 for n in names) or
        (named_role is not None and set(named_role)!=names)):
        return None
    if any(type(x) not in (ast.Name,ast.Load,ast.Constant,ast.UnaryOp,ast.BinOp,
                          ast.UAdd,ast.USub,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow)
           for x in ast.walk(tree)):
        return None
    if len(binds)!=len(keys):
        return 'missing','Give one numeric assignment for each named algebra variable.'
    if names-keys:
        return 'missing','I still need a numeric value for '+', '.join(sorted(names-keys))+'.'
    if keys-names:
        return 'missing','This expression does not use '+', '.join(sorted(keys-names))+'. Check the expression and its variable assignments.'
    dest=next(k for k in ['value','value1','value2','value3','value4','value5','value6'] if k not in names)
    eq='; '.join(f"{k}={v}" for k,v in binds)
    return solve(f'Use these equations: {dest}={expr}. Given: {eq}. Find: {dest}.')
