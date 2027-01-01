from __future__ import annotations
"""Small exact polynomial teaching solver. Never evaluates Python source."""
import ast
from fractions import Fraction
import re
import operator
from average_elementary import average_elementary, exact_power, _POW
from average_exp_exact import solve as average_exp_exact

MAX_DEGREE=10
MAX_MAGNITUDE=10**9

def clean(terms):
    result={k:Fraction(v) for k,v in terms.items() if v}
    if len(result)>MAX_DEGREE+1 or any(
        k>MAX_DEGREE or abs(v.numerator)>MAX_MAGNITUDE or v.denominator>MAX_MAGNITUDE
        for k,v in result.items()
    ):
        raise ValueError("Outside polynomial teaching bounds")
    return result

def add(a,b,sign=1):
    out=a.copy()
    for k,v in b.items():
        out[k]=out.get(k,0)+sign*v
    return clean(out)

def mul(a,b):
    out={}
    for i,v in a.items():
        for j,w in b.items():
            out[i+j]=out.get(i+j,0)+v*w
    return clean(out)

def walk(n):
    if type(n) is ast.Constant and type(n.value) in (int,float):
        return clean({0:Fraction(str(n.value))})
    if type(n) is ast.Name and n.id=='x':
        return {1:Fraction(1)}
    if type(n) is ast.UnaryOp and type(n.op) in (ast.UAdd,ast.USub):
        out=walk(n.operand)
        return out if type(n.op) is ast.UAdd else clean({k:-v for k,v in out.items()})
    if type(n) is not ast.BinOp:
        raise ValueError("Polynomial syntax only")
    a,b=walk(n.left),walk(n.right)
    if type(n.op) is ast.Add:
        return add(a,b)
    if type(n.op) is ast.Sub:
        return add(a,b,-1)
    if type(n.op) is ast.Mult:
        return mul(a,b)
    if type(n.op) is ast.Div and b.keys()=={0}:
        return clean({k:v/b[0] for k,v in a.items()})
    if type(n.op) is ast.Pow and type(n.right) is ast.Constant and type(n.right.value) is int and 0<=n.right.value<=MAX_DEGREE:
        out={0:Fraction(1)}
        for _ in range(n.right.value):
            out=mul(out,a)
        return out
    raise ValueError("Only bounded polynomial arithmetic")

def parse(expr):
    if len(expr)>110 or not re.fullmatch(r"[\d.x^()+*/ \-−×²³]+",expr):
        raise ValueError("Outside polynomial syntax")
    tx=expr.replace("−","-").replace("×","*").replace("²","^2").replace("³","^3").replace("^","**")
    tx=re.sub(r"(?<=[0-9x)])\s*(?=[x(])","*",tx)
    tx=re.sub(r"(?<=\))\s*(?=[0-9])","*",tx)
    n=ast.parse(tx.strip(),mode='eval').body
    if sum(1 for _ in ast.walk(n))>70:
        raise ValueError("Expression too long")
    return n,walk(n)

def derivative(p):
    return clean({k-1:k*v for k,v in p.items() if k})

def integral(p):
    return {k+1:v/(k+1) for k,v in p.items()}

def value(p,x):
    return sum((v*x**k for k,v in p.items()),Fraction(0))

def show(p):
    out=[]
    for k,v in sorted(p.items(),reverse=True):
        weight='' if k and abs(v)==1 else str(abs(v))
        term=weight+('' if not k else 'x' if k==1 else 'x^'+str(k))
        out.append(((' − ' if v<0 else ' + ') if out else ('−' if v<0 else ''))+term)
    return ''.join(out) or '0'

def average(expr,a,b):
    if a==b:
        raise ValueError("Average requires a nonzero interval")
    _,p=parse(expr)
    f=integral(p)
    diff=value(f,b)-value(f,a)
    width=b-a
    return [
        f"Average value: {diff/width}.",
        f"1. Average value is the integral from {a} to {b} divided by the interval length, {width}.",
        f"2. An antiderivative of {show(p)} is F(x) = {show(f)}.",
        f"3. F({b}) − F({a}) = {value(f,b)} − ({value(f,a)}) = {diff}. Divide by {width}: {diff/width}."
    ]

def differentiate(expr,*,require_product=False):
    n,p=parse(expr)
    result=show(derivative(p))
    if type(n) is ast.BinOp and type(n.op) is ast.Mult:
        u,v=walk(n.left),walk(n.right)
        du,dv=derivative(u),derivative(v)
        assert add(mul(du,v),mul(u,dv))==derivative(p)
        return [f"Derivative: {result}.",f"1. Let u = {show(u)} and v = {show(v)}. Then u′ = {show(du)} and v′ = {show(dv)}.",
                f"2. Product rule: u′v + uv′ = ({show(du)})({show(v)}) + ({show(u)})({show(dv)}).",
                f"3. Expand and collect like terms: {result}."]
    if require_product:
        raise ValueError("No top-level product to differentiate")
    return [f"Derivative: {result}.",f"Apply d(x^n)/dx = n × x^(n−1) to each term of {show(p)}. Constants differentiate to 0."]

_BOUND=r"[+-]?(?:[0-9]{1,4}(?:\.[0-9]{1,5})?|[0-9]{1,4}/[1-9][0-9]{0,3})"
_ASK=r"(?:(?:now|and) +)?(?:(?:please|can you|could you) +)?(?:(?:find|calculate|compute|work out|determine|what is) +(?:the +)?)?"
_TRAILING_WORK=re.compile(r"(?:[.?!] +|[,;] +| +and +)(?:please +)?(?:show|explain|walk (?:me )?through) (?:your |the |each )?(?:steps?|work(?:ing)?|product rule|integration|integral)(?: and (?:simplify|give the exact answer|where the division by the interval length comes from))?[.?!]?$",re.I)
_AVERAGE_OF=re.compile(
    rf"^{_ASK}(?:average|mean) +value +of +(?:(?:f\(x\)|y) *= *)?(?P<expr>.+?) +"
    rf"(?:from +(?:x *= *)?(?P<a>{_BOUND}) +to +(?:x *= *)?(?P<b>{_BOUND})"
    rf"|(?:on|over) +\[ *(?P<left>{_BOUND}) *, *(?P<right>{_BOUND}) *\])$",re.I)
_LOG_ENDPOINT=rf"(?:{_BOUND}|ln *(?:\( *{_BOUND} *\)| +{_BOUND}))"
_EXP_MEAN=re.compile(rf"^{_ASK}(?:average|mean) +value +of +(?:(?:f\(x\)|y) *= *)?(?P<expr>.+?) +(on|over) +\[ *(?P<a>{_LOG_ENDPOINT}) *, *(?P<b>{_LOG_ENDPOINT}) *\](?:[.?!] +give the exact value and a decimal)?[.?!]?$",re.I)
_DERIVATIVE_OF=re.compile(
    rf"^(?:{_ASK}(?:first +)?derivative +of +|(?:please +)?differentiate +)"
    rf"(?:(?:f\(x\)|y) *= *)?(?P<expr>[\d.x^()+*/ \-−×²³]{{1,110}})"
    rf"(?: +(with respect to|in) +x)?$",re.I)

_NEGATIVE_AVERAGE_METHOD=re.compile(r"[.?!] +(?:not|do not use) +(?:the +)?(?:average rate of change|mean of (?:the )?endpoints)[.?!]?$",re.I)
_PRODUCT_METHOD=re.compile(r" +(?:with|using|by) +(?:the +)?product rule(?: +only)?(?: *[;,] *(?:do not|don’t|don't) +expand first)?$",re.I)
_RECIPROCAL=re.compile(r"(?P<num>[+-]?[0-9]+(?:/[1-9][0-9]*)?) */ *x")
_ARITHMETIC=re.compile(r"^(?:(?:what is|calculate|compute|work out|evaluate) +)?(?P<expr>[0-9.+*/()^ ×−²³-]{3,100})$",re.I)
_SYMBOLS={ast.Add:"+",ast.Sub:"−",ast.Mult:"×",ast.Div:"÷",ast.Pow:"^"}

def arithmetic(expr):
    node,p=parse(expr)
    if p.keys()-{0} or not isinstance(node,ast.BinOp):
        return None
    def exact(n):
        return walk(n).get(0,Fraction(0))
    a,b=exact(node.left),exact(node.right)
    total=exact(node)
    if (type(node.op) is ast.Mult and type(node.left) is ast.Constant
            and type(node.right) is ast.Constant and a.denominator==b.denominator==1
            and 1<=a<=999 and 10<=b<=99 and b%10):
        tens=int(b)//10*10
        return f"Answer: {total}.\nSplit {b} into {tens} + {b-tens}: {a} × {tens} = {a*tens}, and {a} × {b-tens} = {a*(b-tens)}. Add those: {a*tens} + {a*(b-tens)} = {total}."
    steps=[]
    def show_steps(n):
        if not isinstance(n,ast.BinOp):
            if isinstance(n,ast.UnaryOp):
                show_steps(n.operand)
            return
        show_steps(n.left);show_steps(n.right)
        x,y=exact(n.left),exact(n.right)
        steps.append(f"{len(steps)+1}. ({x}) {_SYMBOLS[type(n.op)]} ({y}) = {exact(n)}")
    show_steps(node)
    return "\n".join([f"Answer: {total}.",*steps])


_CHECK_STEPS=re.compile(
    r"^(?P<problem>.+?)[.?!] +(?:my (?:work|steps)|i (?:did|wrote)) *: *(?P<steps>.+?)(?:[.] *(?:grade|check) (?:it|this|my (?:work|steps)))[.!?]?$",re.I)

def numeric_tree(n):
    if isinstance(n,ast.BinOp):
        return (type(n.op),numeric_tree(n.left),numeric_tree(n.right))
    if isinstance(n,ast.UnaryOp) and isinstance(n.operand,ast.BinOp):
        return (type(n.op),numeric_tree(n.operand))
    return walk(n).get(0,Fraction(0))

_OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
      ast.Div:operator.truediv,ast.Pow:operator.pow,ast.UAdd:operator.pos,ast.USub:operator.neg}

def tree_value(tree):
    if isinstance(tree,tuple):
        return _OPS[tree[0]](*(tree_value(c) for c in tree[1:]))
    return tree

def replace_one(tree,target,value):
    if not isinstance(tree,tuple):
        return tree,False
    if tree==target or (tree[0]==target[0] and tuple(map(tree_value,tree[1:]))==tuple(map(tree_value,target[1:]))):
        return value,True
    for i in range(1,len(tree)):
        child,did_replace=replace_one(tree[i],target,value)
        if did_replace:
            return tree[:i]+(child,)+tree[i+1:],True
    return tree,False

def grade_arithmetic(match):
    problem=_ARITHMETIC.fullmatch(match["problem"])
    if problem is None:
        return None
    expression=problem["expr"]
    root,correct=parse(expression)
    if not isinstance(root,ast.BinOp):
        return None
    tree=numeric_tree(root)
    expected=correct.get(0,Fraction(0))
    rows=[x.strip() for x in match["steps"].split(";")]
    if not 1<=len(rows)<=8:
        return None
    grades=[]
    for row in rows:
        if row.count("=")!=1:
            return None
        lhs,rhs=map(str.strip,row.split("="))
        if not re.fullmatch(_BOUND,rhs):
            return None
        node,terms=parse(lhs)
        if not isinstance(node,ast.BinOp):
            return None
        stated=Fraction(rhs)
        if stated!=terms.get(0,Fraction(0)):
            grades.append(f"• {lhs} = {rhs}: the arithmetic should give {terms.get(0,Fraction(0))}.")
            continue
        reduced,did_reduce=replace_one(tree,numeric_tree(node),stated)
        if did_reduce:
            grades.append(f"• {lhs} = {rhs}: valid reduction.")
            tree=reduced
        else:
            grades.append(f"• {lhs} = {rhs}: true on its own, but that operation isn’t a subexpression you can reduce at this point.")
    solution=arithmetic(expression)
    verdict=f"Correct final value: {expected}."
    if Fraction(rows[-1].split("=")[1].strip())!=expected:
        verdict=f"The final value should be {expected}, not {rows[-1].split('=')[1].strip()}."
    return verdict+"\n"+"\n".join(grades)+"\n\nOne valid order:\n"+solution.partition("\n")[2]

_NEW_INTERVAL=re.compile(rf"^(?:(?:okay|ok),? *)?(?:(?:then +)?use|(?:now|instead) +(?:use|on)|(?:what|how) about) +\[ *(?P<a>{_LOG_ENDPOINT}) *, *(?P<b>{_LOG_ENDPOINT}) *\][.?!]?$",re.I)

_EMBEDDED_MEAN=re.compile(rf"\b(?:average|mean) +value +of +(?:f\(x\) *= *)?(?P<expr>[\w^()/* +.√×−-]{{1,85}}?) +(?:on|over) +\[ *(?P<a>{_BOUND}) *, *(?P<b>{_BOUND}) *\]",re.I)
def framed_average(q):
    m=list(_EMBEDDED_MEAN.finditer(q))
    if len(m)!=1 or not re.search(r"\?|\b(?:find|calculate|compute|wants?|give)\b",q,re.I): return None
    m=m[0]
    outside=q[:m.start()]+" "+q[m.end():]
    if re.search(r"\b(?:what if|instead|versus|compare|differentiate|mean of|not the average)\b|[\[\]]",outside,re.I):
        return None
    # Only return a well-bounded supported elementary expression, never an inferred function.
    return m if re.fullmatch(r"x\s*\^\s*\(\s*\d{1,2}\s*/\s*[1-9]\d?\s*\)",m["expr"],re.I) else None

def capture_rational_mean(query):
    trimmed=_NEGATIVE_AVERAGE_METHOD.sub("",_TRAILING_WORK.sub("",query.strip().replace("−","-"))).rstrip(".?!")
    m=_AVERAGE_OF.fullmatch(trimmed) or framed_average(trimmed)
    if not m or not (power:=_POW.fullmatch(m["expr"].strip().lower())): return None
    a,b=(m["a"],m["b"]) if m["a"] else (m["left"],m["right"])
    a,b=sorted((Fraction(a),Fraction(b)))
    r=Fraction(int(power["p"]),int(power["q"]))
    if a==b or r<=0 or r.denominator>9 or r.numerator>10 or max(abs(a),abs(b))>100 or a<0 and r.denominator%2==0:
        return None
    fa,fb=exact_power(a,1+r),exact_power(b,1+r)
    if fa is None or fb is None: return None
    return m["expr"],a,b,r,(fb-fa)/((1+r)*(b-a))

_LEVEL_AT_MEAN=re.compile(r"^(?:now +|then +)?(?:find|give|solve for) +(?:the +)?(?:value(?:s)? +of +)?(?:c|x)(?: +in +(?:that|the|this) +interval)? +(?:where|such that|for which) +f\((?:c|x)\) +(?:equals|is|=) +(?:that|the|its) +(?:average(?: value)?|mean(?: value)?)[.?!]?$",re.I)
def at_mean(prior,query):
    if not _LEVEL_AT_MEAN.fullmatch(query.strip()): return None
    if prior is None: return "Which function and interval should I use? I don’t have an active average-value calculation."
    expr,a,b,r,mean=prior
    power=abs(mean)**r.denominator
    def test_bound(bound,sign):
        if sign>0: return (-1 if bound<0 else (bound**r.numerator>power)-(bound**r.numerator<power))
        if bound>=0: return 1
        z=abs(bound)**r.numerator
        return (z<power)-(z>power)
    if not mean:
        signs=[0] if a<=0<=b else []
    elif mean<0:
        signs=[-1] if r.denominator%2 and r.numerator%2 else []
    else:
        signs=[-1,1] if r.denominator%2 and r.numerator%2==0 else [1]
    if mean: signs=[sgn for sgn in signs if test_bound(a,sgn)<=0<=test_bound(b,sgn)]
    magnitude=float(abs(mean))**float(1/r)
    exact_mag=exact_power(abs(mean),1/r)
    representation=str(exact_mag) if exact_mag is not None else f"({abs(mean)})^({1/r})"
    def show_root(sgn):
        if not sgn: return "0"
        prefix="−" if sgn<0 else ""
        return prefix+representation+(f" ≈ {sgn*magnitude:.8g}" if exact_mag is None else "")
    if not signs: return f"I don’t find a real solution of {expr} = {mean} on [{a}, {b}]."
    return (f"Set {expr} = {mean}. The reciprocal power is {1/r}; check the real branches against [{a}, {b}].\n"
            "Solution"+("s" if len(signs)>1 else "")+" in the interval: "+", ".join(map(show_root,signs))+".")
# Translate only a complete, unambiguous question into the exact solver's syntax.
_SPOKEN_NUMBER={word:i for i,word in enumerate(
    "zero one two three four five six seven eight nine ten".split())}
_SPOKEN_ENDPOINT=r"(?:minus |negative )?(?:"+"|".join(_SPOKEN_NUMBER)+"|"+_BOUND+")"
_SPOKEN_ROOT_AVERAGE=re.compile(
    r"(?:please )?(?:(?:find|calculate|compute) (?:the )?|what is the )?average value of "
    r"(?:the )?square root of x (?:(?:on|over) (?:the interval )?)?from "
    rf"(?P<left>{_SPOKEN_ENDPOINT}) to (?P<right>{_SPOKEN_ENDPOINT})[.?!]?",re.I)

def _spoken_average(query):
    if not (m:=_SPOKEN_ROOT_AVERAGE.fullmatch(query.strip())):
        return query
    def endpoint(value):
        sign=""
        value=value.casefold()
        if value.startswith(("minus ","negative ")):
            sign="-"
            value=value.split(" ",1)[1]
            if value.startswith(("-","+")):
                raise ValueError("repeated sign")
        return sign+str(_SPOKEN_NUMBER.get(value,value))
    try:
        left,right=map(endpoint,(m["left"],m["right"]))
        if any(len(v)>15 for v in (left,right)): return query
        return f"Average value of sqrt(x) on [{left}, {right}]."
    except ValueError:
        return query

def capture_average(query):
    q=_spoken_average(query).strip().translate(str.maketrans({"−":"-","–":"-","÷":"/"}))
    trimmed=_NEGATIVE_AVERAGE_METHOD.sub("",_TRAILING_WORK.sub("",q)).rstrip(".?!")
    if m:=_AVERAGE_OF.fullmatch(trimmed):
        return m["expr"]
    if m:=framed_average(q): return m["expr"]
    if m:=_EXP_MEAN.fullmatch(q):
        if average_exp_exact(m["expr"],m["a"],m["b"]):
            return m["expr"]
    return None

def is_bare_interval_request(query):
    return type(query) is str and len(query)<=140 and bool(_NEW_INTERVAL.fullmatch(query.strip().replace("−","-")))

def follow_average(expr,query):
    if type(query) is not str or len(query)>140 or not expr:
        return None
    q=query.strip().replace("−","-")
    if m:=_NEW_INTERVAL.fullmatch(q):
        expanded=f"Average value of {expr} on [{m['a']}, {m['b']}]."
        return expanded if proposal(expanded) is not None else None
    return None


_INTEGRAL_MEAN_PREFIX=re.compile(
    r"^(?:(?:using|with|by) +(?:definite +)?integrals?|(?:using|by) +integration) *,? +"
    r"(?=(?:(?:find|compute|calculate|determine) +(?:the +)?|what +is +the +)?(?:mean|average) +value +of\b)",re.I)


_RATE_EXPR=r"(?P<expr>[\d.x^()+*/ \-−×²³]{1,110}?)"
_RATE_DEF=r"(?:(?:f\(x\)|y)\s*=\s*)?"
_AVG_RATE=re.compile(rf"^{_ASK}(?:average|mean) rate of change of {_RATE_DEF}{_RATE_EXPR} +(?:(?:on|over) +(?:the interval +)?\[ *(?P<lo>{_BOUND}) *, *(?P<hi>{_BOUND}) *\]|from +(?:x\s*=\s*)?(?P<a>{_BOUND}) +to +(?:x\s*=\s*)?(?P<b>{_BOUND}))$",re.I)
_POINT_RATE=re.compile(rf"^{_ASK}instantaneous rate of change of {_RATE_DEF}{_RATE_EXPR} +at +x\s*=\s*(?P<at>{_BOUND})$",re.I)
_RATE_MISSING=re.compile(r"\binstantaneous rate of change\b.{0,55}\bat x\s*=.*\b(?:have not|haven.t|did not|didn.t)\b.{0,25}\b(?:function|equation|graph)\b",re.I)


_NAMED_DEF=re.compile(r"\b(?P<name>[a-zA-Z])\(\s*(?P<var>[a-z])\s*\)\s*=\s*(?P<expr>[\da-z.^()+*/ \-−×²³]{1,105}?)\s*(?=units?\b|on\s+(?:\[|[+\-]?\d)|[,;!?]|\.(?!\d)|$)")
_NAMED_QUESTION=re.compile(r"(?P<op>average rate of change|average value|mean height|instantaneous rate of change)\s+of\s+(?P<name>[A-Za-z])\b(?:\(\s*(?P<var>[a-z])\s*\))?(?P<bounds>[\s,]+[^?!]+)",re.I)

def named_poly_rate(q):
    matches=list(_NAMED_QUESTION.finditer(q))
    if len(matches)!=1:
        return None
    req=matches[0]
    defs=list(_NAMED_DEF.finditer(q[:req.start()]))
    if not defs:
        return None
    bound=[d for d in defs if d["name"]==req["name"]]
    if len(bound)!=1 or req["var"] is not None and req["var"]!=bound[0]["var"]:
        return "I need one matching definition for the function being asked about."
    defn=bound[0]
    v,name=defn["var"],defn["name"]
    expr=defn["expr"].strip()
    if any(ch.isalpha() and ch!=v for ch in expr):
        return "I can only calculate this from one explicit polynomial in the stated variable."
    if re.search(r"\b(?:hypothetical|previously|used to be|old definition|not the current|piecewise|unless)\b",q[:req.start()],re.I):
        return "Which function definition applies to the entire interval? Confirm it before I calculate."
    qualifier=req["bounds"].strip()
    kind=req["op"].casefold()
    if kind=="mean height" and not re.search(r"meaning its average value\b|i\.e\.\s*its average value\b",qualifier,re.I):
        return None
    if kind=="mean height":
        kind="average value"
        qualifier=re.sub(r"^,?\s*(?:meaning|i\.e\.)\s+its average value\s+","",qualifier,flags=re.I)
    if w:=re.match(r"^with respect to ([a-z])\s+",qualifier,re.I):
        if w[1]!=v:
            return "The requested variable differs from the stated function variable. Which one should I use?"
        qualifier=qualifier[w.end():]
    b=re.sub(r",\s*(?:with|including)\s+units\s*$","",qualifier,flags=re.I).rstrip(".")
    if re.fullmatch(r"(?:over|on)\s+(?:that|the stated|this)\s+interval",b,re.I):
        global_bounds=list(re.finditer(rf"\bon\s+(?:({_BOUND})\s*(?:≤|<=)\s*{re.escape(v)}\s*(?:≤|<=)\s*({_BOUND})|\[\s*({_BOUND})\s*,\s*({_BOUND})\s*\])",q[defn.end():req.start()],re.I))
        if len(global_bounds)!=1:
            return "Give one unambiguous interval for this function."
        points=global_bounds[0].groups()
        lo,hi=points[:2] if points[0] else points[2:]
        b=f"on [{lo}, {hi}]"
    try:
        _,p=parse(expr.replace(v,'x'))
        op=kind
        quantity_unit=" units" if re.match(r"\s*units?\b",q[defn.end():],re.I) else ""
        seconds=bool(re.search(rf"\b{re.escape(v)} (?:is|measured|in|is measured) +(?>in +)?seconds\b",q[:req.start()],re.I))
        derivative_unit=quantity_unit+("/s" if quantity_unit and seconds else "")
        if op=="instantaneous rate of change":
            m=re.fullmatch(rf"at\s+{re.escape(v)}\s*=\s*({_BOUND})",b,re.I)
            if not m:
                return "Give one point using the variable in your function."
            z=Fraction(m[1]); dp=derivative(p)
            return (f"Instantaneous rate of change: {value(dp,z)}{derivative_unit}.\n"
                    f"Differentiate {name}({v}) to get {name}′({v}) = {show(dp).replace('x',v)}, then evaluate at {v} = {z}.")
        m=re.fullmatch(rf"(?:on|over)\s+({_BOUND})\s*(?:≤|<=)\s*{re.escape(v)}\s*(?:≤|<=)\s*({_BOUND})",b,re.I)
        if not m:
            m=re.fullmatch(rf"(?:on|over)\s+\[\s*({_BOUND})\s*,\s*({_BOUND})\s*\]",b,re.I)
        if not m:
            return "Give one closed interval in the same variable as the function."
        a,z=map(Fraction,(m[1],m[2]))
        if a>=z:
            return "Give two different endpoints in increasing order."
        width=z-a
        if op=="average rate of change":
            f0,f1=value(p,a),value(p,z)
            return (f"Average rate of change: {(f1-f0)/width}{derivative_unit}.\n"
                    f"The secant slope is ({name}({z}) − {name}({a})) ÷ {width} = ({f1} − ({f0})) ÷ {width}.")
        primitive=integral(p); area=value(primitive,z)-value(primitive,a)
        return (f"Average value: {area/width}{quantity_unit}.\n"
                f"Integrate {name}({v}) from {a} to {z}, then divide by {width}: signed integral {area} ÷ {width} = {area/width}.")
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        return "I couldn’t verify a polynomial calculation from that function definition."


def rate_of_change(q):
    if named:=named_poly_rate(q):
        return named
    if _RATE_MISSING.search(q):
        return "I need the function or the slope of the tangent there to give an exact instantaneous rate of change."
    a=_AVG_RATE.fullmatch(q)
    i=_POINT_RATE.fullmatch(q)
    if not (a or i):
        return None
    m=a or i
    try:
        _,p=parse(m["expr"])
        if a:
            lo,hi=map(Fraction,(a["lo"],a["hi"]) if a["lo"] else (a["a"],a["b"]))
            if lo==hi:
                return "An average rate of change needs two different endpoints; otherwise the run is zero."
            f0,f1=value(p,lo),value(p,hi)
            return (f"Average rate of change: {(f1-f0)/(hi-lo)}.\n"
                    f"The secant slope is (f({hi}) − f({lo})) ÷ ({hi} − ({lo})) = ({f1} − ({f0})) ÷ ({hi-lo}) = {(f1-f0)/(hi-lo)}. "
                    "This is not the average value of the function.")
        x=Fraction(i["at"])
        dp=derivative(p)
        return f"Instantaneous rate of change: {value(dp,x)}.\nDifferentiate {show(p)} to get f′(x) = {show(dp)}, then evaluate at x = {x}."
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        return "I couldn’t verify that expression with the offline polynomial solver."


def proposal(query):
    if type(query) is not str or not 6 <= len(query) <= 220 or '\n' in query or '\r' in query:
        return None
    normalized=_spoken_average(query).strip().translate(str.maketrans({"−":"-","–":"-","÷":"/"}))
    normalized=_INTEGRAL_MEAN_PREFIX.sub("",normalized,count=1)
    clean=_TRAILING_WORK.sub("",normalized)
    clean=_NEGATIVE_AVERAGE_METHOD.sub("",clean).rstrip(".?!")
    if rate:=rate_of_change(clean):
        return rate
    requested=_PRODUCT_METHOD.search(clean)
    if requested:
        clean=clean[:requested.start()]
    try:
        if exp_request:=_EXP_MEAN.fullmatch(normalized):
            if elementary:=average_exp_exact(exp_request["expr"],exp_request["a"],exp_request["b"],approximate="decimal" in normalized.casefold()):
                if "^(" in exp_request["expr"] or "ln" in normalized.casefold():
                    return elementary
        if grade_request:=_CHECK_STEPS.fullmatch(normalized):
            return grade_arithmetic(grade_request)
        if clean!=query.strip().rstrip(".?!") and (m:=_ARITHMETIC.fullmatch(clean)):
            return arithmetic(m["expr"])
        if m:=_AVERAGE_OF.fullmatch(clean):
            a,b=(m["a"],m["b"]) if m["a"] else (m["left"],m["right"])
            lo,hi=Fraction(a),Fraction(b)
            if lo==hi:
                return "An average value needs an interval with nonzero length; please give two different endpoints."
            if (r:=_RECIPROCAL.fullmatch(m["expr"].strip())) and Fraction(r["num"]) and min(lo,hi)<=0<=max(lo,hi):
                return "The average value is undefined: the interval includes x = 0, where the nonzero reciprocal has a divergent improper integral."
            if elementary:=average_elementary(m["expr"],min(lo,hi),max(lo,hi)):
                return elementary
            return "\n".join(average(m["expr"],lo,hi))
        if m:=framed_average(clean):
            a,b=Fraction(m["a"]),Fraction(m["b"])
            if a==b: return "The interval must have nonzero length for an average value."
            return average_elementary(m["expr"],min(a,b),max(a,b))
        if m:=_DERIVATIVE_OF.fullmatch(clean):
            # Preserve the stock answer for basic bare calculations. This
            # lane only claims explicit teaching requests and product forms.
            if not requested and clean==normalized.rstrip(".?!") and not re.search(r"\)\s*[*×]?\s*\(",m["expr"]):
                return None
            return "\n".join(differentiate(m["expr"],require_product=bool(requested)))
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        if _AVERAGE_OF.fullmatch(clean):
            return "I couldn’t verify that average value with the offline polynomial solver. I won’t substitute the integral for the average."
        if requested:
            return "I can’t verify a product-rule solution for that expression, so I won’t substitute a different operation."
    return None
