from __future__ import annotations
"""Bounded offline comparisons and conversions using exact unit scales."""
import re
from dimension_check import tidy, unit
from typed_formula import parse_qty, UNITS

BASE={"metre":"m","meter":"m","second":"s","kilogram":"kg","centimetre":"cm","centimeter":"cm","minute":"min"}
BASE.update({"millimetre":"mm","millimeter":"mm","kilometre":"km","kilometer":"km",
             "millisecond":"ms","hour":"h","gram":"g","watt":"W","newton":"N","joule":"J",
             "pascal":"Pa","kilopascal":"kPa","ampere":"A","volt":"V","ohm":"Ω"})
SYMBOLS="|".join(map(re.escape,sorted((k for k in UNITS if k!="1"),key=len,reverse=True)))
WORDS="|".join(re.escape(k)+"s?" for k in BASE)
LEXER=re.compile(rf"(?:{SYMBOLS})(?:\^[+-]?[1-4])?(?:[*/](?:{SYMBOLS})(?:\^[+-]?[1-4])?)*")
POWER={"squared":"2","cubed":"3","square":"2","cubic":"3"}
AMOUNT=r"[+-]?(?:[0-9]{1,8}(?:\.[0-9]{1,8})?|\.[0-9]{1,8})(?:[eE][+-]?[0-9]{1,2})?"
CONVERT=re.compile(r"^convert\s+(.+?)\s+(?:to|into)\s+(.+?)[.?!]?$",re.I)
BASE_REQUEST=re.compile(r"^(?:(?:express|write|give)\s+(?:the unit\s+)?(.+?)\s+in\s+(?:base (?:SI )?units|SI base units)|(?:what are the|give the)\s+SI base units\s+of\s+(.+?))[.?!]?$",re.I)
TERM=re.compile(r"(?P<symbol>m|s|kg|cm|min|ms|km)(?:\^(?P<symbol_power>[23]))?|(?P<name>metres?|meters?|seconds?|kilograms?|centimetres?|centimeters?|minutes?)(?: (?P<word_power>squared|cubed))?")
QUESTION=re.compile(r"\s*(?:is|are)\s+(?P<left>.+?)\s+(?:the same as|dimensionally equivalent to)\s+(?P<right>[^?!]+)[?!]?\s*",re.I)
def normalize(text):
    text=tidy(text).strip()
    text=re.sub(r"^(?:a|an)\s+","",text,flags=re.I)
    compact=re.sub(r"\s*([*/])\s*",r"\1",text)
    if LEXER.fullmatch(compact):
        return compact
    def written(part):
        m=re.fullmatch(rf"(?:(square|cubic) +)?({WORDS})(?: +(squared|cubed))?",part,re.I)
        if not m or (m[1] and m[3]):
            return None
        base=BASE[m[2].casefold().rstrip("s")]
        pow_=POWER.get((m[1] or m[3] or "").casefold())
        return base+("^"+pow_ if pow_ else "")
    pieces=re.split(r"\s+per\s+|\s*/\s*",text)
    units=[]
    if len(pieces) not in (1,2):
        return None
    for piece in pieces:
        m=TERM.fullmatch(piece)
        if not m:
            v=written(piece)
            if v is None:
                return None
            units.append(v)
            continue
        if m['symbol']:
            symbol,power=m['symbol'],m['symbol_power']
        else:
            symbol,power=BASE[m['name'].rstrip('s')],{'squared':'2','cubed':'3',None:None}[m['word_power']]
        units.append(symbol+('^'+power if power else ''))
    return "/".join(units)

def quantity(text):
    text=tidy(text)
    text=re.sub(r"([0-9])\s*\*\s*10\^([+-]?[0-9]{1,2})(?=\s|$)",r"\1e\2",text)
    m=re.fullmatch(rf"\s*({AMOUNT})\s+(.+?)\s*",text)
    symbol=normalize(m[2]) if m else normalize(text)
    if symbol is None: return None
    try: data=parse_qty((m[1] if m else "1")+" "+symbol)
    except ValueError: return None
    return data,symbol,bool(m)


_EXPLAIN_NAMES={"m":"metre","mm":"millimetre","cm":"centimetre","km":"kilometre","s":"second","ms":"millisecond","min":"minute","h":"hour","g":"gram","kg":"kilogram","N":"newton","J":"joule","V":"volt","A":"ampere","Pa":"pascal","W":"watt","mV":"millivolt"}
_EX_NAMES="|".join(re.escape(x) for x in sorted(_EXPLAIN_NAMES,key=len,reverse=True))
_EX_FACTOR=rf"(?:{_EX_NAMES})(?:\^[+-]?[1-4])?"
_EX_TERM=rf"{_EX_FACTOR}(?:[*/]{_EX_FACTOR})*"
_EX_EXPR=re.compile(rf"(?<![\w.^*/-])({_EX_TERM})(?![\w^*/-]|\.[0-9])")
_EX_DIRECT=re.compile(rf"(?i:what does(?: the unit)?)[ ]+`?({_EX_TERM})`?[ ]+(?i:mean(?: as a unit)?|stand for as a unit)[?.]",re.ASCII)
_EX_META=re.compile(r"\b(?:what(?: is)? (?:squared|cubed)|what does (?:the )?(?:squared|cubed|negative exponent|exponent|power)|which is area|meaning of the (?:exponent|square|cube))\b",re.I)
_EX_SCOPE=re.compile(r"\b(?:units?|worksheet|table|labels?|density|velocity|acceleration|notation|area|length per time|notes write)\b",re.I)
_EX_UNCLEAR=re.compile(r"\b(?:variables?|no heading|without a heading|loose scratch(?: line)?|algebraic expression)\b|\bor[ ]+[A-Z][ ]+divided[ ]+by\b",re.I)

def explain_compound_units(q):
    if not isinstance(q,str) or not 10<=len(q)<=230 or "\n" in q or "\r" in q:
        return None
    clean=tidy(q.strip())
    words=[x[1] for x in _EX_EXPR.finditer(clean) if any(ch in x[1] for ch in "^/*")]
    terms=list(dict.fromkeys(words))
    if not terms:
        return None
    if _EX_UNCLEAR.search(q) and True and "?" in q:
        return "focus_missing","Is that written as a unit or as an algebraic expression? Share the surrounding equation or table heading."
    direct=_EX_DIRECT.fullmatch(clean)
    if direct is None and not (True and _EX_META.search(q) and _EX_SCOPE.search(q) and q.count("?")==1):
        return None
    if direct is not None:
        terms=[direct[1]]
    if len(terms)==2 and re.search(r"which is area and which is length per time",q,re.I):
        dims=[parse_qty("1 "+u).dim for u in terms]
        area=(0,2,0,0,0);rate=(0,1,-1,0,0)
        if sorted(dims)==sorted([area,rate]):
            a=terms[dims.index(area)];b=terms[dims.index(rate)]
            return "focus_help",f"{a} is area (length squared). {b} is length per time."
    if len(terms)!=1:
        return None
    expr=terms[0]
    num=[];den=[];details=[]
    slashed=False
    for part in re.split(r"([*/])",expr):
        if part=="/":
            slashed=True
            continue
        if part=="*":
            # Match the actual simple grammar; no guessing of grouping.
            if slashed:return None
            continue
        pair=part.split("^");symbol=pair[0];rawpower=int(pair[1]) if len(pair)>1 else 1
        k=-rawpower if slashed else rawpower
        target=num if k>0 else den
        name=_EXPLAIN_NAMES[symbol]
        n=abs(k)
        intro={1:"",2:"square ",3:"cubic "}.get(n,"")
        if symbol in ("s","ms","min","h") and n in (2,3):
            target.append(name+("s" if target is num else "")+(" squared" if n==2 else " cubed"))
        else:
            target.append(intro+name+("s" if target is num else "")+(f" to the power {n}" if n>3 else ""))
        if rawpower<0:
            reciprocal=f"1/{symbol}" if rawpower==-1 else f"1/({symbol}^{-rawpower})"
            details.append(f"{symbol}^{rawpower} is {reciprocal}; a negative exponent means reciprocal, not a negative value.")
        elif rawpower in (2,3):
            power="squared" if rawpower==2 else "cubed"
            details.append(f"{symbol} is {power} {'in the denominator' if slashed else 'in the numerator'}; the exponent applies to {symbol}, not the whole unit.")
    description=(" times ".join(num) or "one")+(" per "+" times ".join(den) if den else "")
    if parse_qty("1 "+expr).dim==(0,1,-2,0,0):
        details.append("For acceleration, this is a change in velocity per second: (length per second) per second.")
    return "focus_help",f"{expr} means {description}."+(" "+" ".join(details) if details else "")

def report_number(q):
    t=f"{float(q):.10f}".rstrip("0").rstrip(".")
    from fractions import Fraction
    return t if t and Fraction(t)==q else str(q)


# An exact, finite shorthand: the complete query must name one amount and both unit slots.
_SHORT_NUM=r"[+−-]?(?:[0-9]{1,8}(?:\.[0-9]{1,8}|/[1-9][0-9]{0,7})?|\.[0-9]{1,8})"
_SHORT_U=r"[A-Za-zΩµμ°][A-Za-zΩµμ°0-9/^²³·*()+− -]{0,30}?"
_SHORT_CONVERT=re.compile(rf"({_SHORT_NUM})[ ]+({_SHORT_U})[ ]+(?:to|into)[ ]+({_SHORT_U})[?.]?",re.I)

_SHORT_RANGE=re.compile(rf"({_SHORT_NUM})[ ]*([–-])[ ]*({_SHORT_NUM})[ ]+({_SHORT_U})[ ]+(?:to|into)[ ]+({_SHORT_U})[?.]?",re.I)
_SHORT_CHOICE=re.compile(rf"({_SHORT_NUM})[ ]+({_SHORT_U})[ ]+(?:to|into)[ ]+({_SHORT_U})[ ]+or[ ]+({_SHORT_U})[?.]?",re.I)
_SHORT_TWO_AMOUNTS=re.compile(rf"({_SHORT_NUM})[ ]+({_SHORT_U})[ ]+(?:to|into)[ ]+({_SHORT_NUM})[ ]+({_SHORT_U})[?.]?",re.I)

def _short_unit(text):
    if text.casefold() in ("mins","secs","hrs"):
        return {"mins":"min","secs":"s","hrs":"h"}[text.casefold()]
    return normalize(text)

def _short_range_or_clarify(q):
    if m:=_SHORT_RANGE.fullmatch(q):
        a,b=_short_unit(m[4]),_short_unit(m[5])
        if not a or not b or "K" in (a,b):
            return None
        if m[2]=="-":
            return "I can’t tell whether the hyphen means subtraction or a range. Write an en dash for a range, or state the subtraction explicitly."
        try:
            x,y=(parse_qty(m[i].replace("−","-")+" "+a,explicit_given=True) for i in (1,3))
            dst=parse_qty("1 "+b)
        except (ValueError,ArithmeticError):
            return None
        if x.dim!=dst.dim:
            return f"Cannot convert: different dimensions ({unit(x.dim)} vs {unit(dst.dim)})."
        if x.n>y.n:
            return "I can’t tell which bound comes first. Give the range from lower to higher."
        return f"{m[1]} to {m[3]} {a} = {report_number(x.n/dst.n)} to {report_number(y.n/dst.n)} {b}."
    if m:=_SHORT_CHOICE.fullmatch(q):
        left,one,two=(_short_unit(m[i]) for i in (2,3,4))
        if left and (one or two) and all(len(m[i])<=20 for i in (3,4)):
            return "Which destination unit should I use? Give one unit, or ask for both explicitly."
    if m:=_SHORT_TWO_AMOUNTS.fullmatch(q):
        if _short_unit(m[2]) and _short_unit(m[4]):
            return "I see two quantities. Do you want to compare them, or convert one quantity to a unit?"
    return None


_ADD_TWO=re.compile(rf"(?:find[ ]+the[ ]+)?(?P<op>sum of|difference between)[ ]+(?P<x>{_SHORT_NUM})[ ]+(?P<a>{_SHORT_U})[ ]+and[ ]+(?P<y>{_SHORT_NUM})[ ]+(?P<b>{_SHORT_U}),[ ]+in[ ]+(?P<c>{_SHORT_U})[?.]?",re.I)
_SUBTRACT_TWO=re.compile(rf"subtract[ ]+(?P<y>{_SHORT_NUM})[ ]+(?P<b>{_SHORT_U})[ ]+from[ ]+(?P<x>{_SHORT_NUM})[ ]+(?P<a>{_SHORT_U}),[ ]+in[ ]+(?P<c>{_SHORT_U})[?.]?",re.I)

def _arithmetic_unit(text):
    if text in ("L","mL"):return text
    words={"litre":"L","liter":"L","litres":"L","liters":"L",
           "millilitre":"mL","milliliter":"mL","millilitres":"mL","milliliters":"mL"}
    return words.get(text.casefold()) or _short_unit(text)

def _arithmetic_value(n,unit_symbol):
    if unit_symbol in ("L","mL"):
        from fractions import Fraction
        from typed_formula import Qty
        f=Fraction(1,1000 if unit_symbol=="L" else 1000000)
        return Qty(Fraction(n)*f,parse_qty("1 m^3").dim)
    return parse_qty(n+" "+unit_symbol,explicit_given=True)

def explicit_quantity_arithmetic(q):
    if not isinstance(q,str) or not 12<=len(q)<=170 or "\r" in q or "\n" in q:
        return None
    q=q.strip(" ")
    matched=_ADD_TWO.fullmatch(q)
    if matched:
        mode=matched["op"].casefold()
    elif matched:=_SUBTRACT_TWO.fullmatch(q):
        mode="subtract"
    else:
        return None
    a,b,c=(_arithmetic_unit(matched[i]) for i in "abc")
    if not all((a,b,c)):
        return None
    if "K" in (a,b,c):
        return "focus_missing","Are those temperature readings or temperature changes? I won’t combine them without that distinction."
    try:
        x=_arithmetic_value(matched["x"].replace("−","-"),a)
        y=_arithmetic_value(matched["y"].replace("−","-"),b)
        target=_arithmetic_value("1",c)
    except (ValueError,ArithmeticError):
        return None
    if not x.dim==y.dim==target.dim:
        return "focus_missing",f"The units don’t have the same dimensions ({unit(x.dim)}, {unit(y.dim)}, and {unit(target.dim)})."
    if mode=="difference between" and x.n<y.n:
        return "focus_missing","Do you want the first quantity minus the second, or the positive difference between them?"
    plus=mode=="sum of"
    sign="+" if plus else "−"
    lhs=report_number(x.n/target.n);rhs=report_number(y.n/target.n)
    if rhs.startswith("-"):rhs="("+rhs+")"
    answer=report_number((x.n+y.n if plus else x.n-y.n)/target.n)
    return "worked_polynomial",f"{answer} {c}. In the requested unit, {lhs} {sign} {rhs} = {answer}."
def shorthand_conversion(q):
    if not isinstance(q,str) or not 7<=len(q)<=90 or "\n" in q or "\r" in q:
        return None
    q=q.strip(" ")
    scope=re.sub(r"^convert[ ]+","",q,count=1,flags=re.I)
    if special:=_short_range_or_clarify(scope):
        return special
    m=_SHORT_CONVERT.fullmatch(q)
    if not m:
        return None
    n=m[1].replace("−","-")
    a,b=_short_unit(m[2]),_short_unit(m[3])
    if not a or not b:
        if True and a and re.fullmatch(r"[A-Za-z]{1,18}",m[3]):
            return f"I can read {m[1]} {a}, but I don’t recognize the target unit {m[3]}. Which unit did you mean?"
        if True and b and re.fullmatch(r"[A-Za-z]{1,18}",m[2]):
            return f"I can read the target unit {b}, but I don’t recognize the source unit {m[2]}. Which unit did you mean?"
        return None
    # Named offsets are intentionally omitted; compare_dimensions handles existing explicit conversions.
    if any(x in ("K","°C") for x in (a,b)):
        return None
    try:
        lhs=parse_qty(n+" "+a,explicit_given=True)
        src=parse_qty("1 "+a)
        dst=parse_qty("1 "+b)
    except (ValueError,ArithmeticError):
        return None
    if lhs.dim!=dst.dim:
        return f"Cannot convert: different dimensions ({unit(lhs.dim)} vs {unit(dst.dim)})."
    return f"{report_number(lhs.n/src.n)} {a} = {report_number(lhs.n/dst.n)} {b}. The factor from {a} to {b} is {src.n/dst.n}."

def compare_dimensions(q):
    if not isinstance(q,str) or not 10<len(q)<=180:
        return None
    if m:=CONVERT.fullmatch(q.strip()):
        left,right=quantity(m[1]),quantity(m[2])
        if not left or not right or not left[2] or right[2]:
            return None
        u,a,_=left; v,b,_=right
        if u.dim!=v.dim:
            return f"Cannot convert: different dimensions ({unit(u.dim)} vs {unit(v.dim)})."
        a_unit=parse_qty("1 "+a)
        return f"{report_number(u.n/a_unit.n)} {a} = {report_number(u.n/v.n)} {b}. The factor from {a} to {b} is {a_unit.n/v.n}."
    if m:=BASE_REQUEST.fullmatch(q.strip()):
        datum=quantity(m[1] or m[2])
        if not datum or datum[2]:
            return None
        u,a,_=datum
        return f"1 {a} = {report_number(u.n)} {unit(u.dim)} in SI base units."
    if not (m:=QUESTION.fullmatch(q)):
        return None
    left,right=quantity(m['left']),quantity(m['right'])
    if not left or not right or left[2]!=right[2]:
        return None
    u,a,has_amount=left
    v,b,_=right
    if u.dim != v.dim:
        return f"Different dimensions: {a} is {unit(u.dim)}, but {b} is {unit(v.dim)}."
    if has_amount:
        right_base=parse_qty("1 "+b)
        if u.n == v.n:
            return f"Equal quantities: both are {report_number(v.n/right_base.n)} {b}."
        return f"Same dimensions ({unit(u.dim)}), but unequal values: first is {report_number(u.n/right_base.n)} {b}; second is {report_number(v.n/right_base.n)} {b}."
    if u.n == v.n:
        return f"Same units: {a} and {b} have equal scale and dimensions ({unit(u.dim)})."
    return f"Same dimensions ({unit(u.dim)}), but different scales: 1 {a} = {u.n/v.n} {b}."
