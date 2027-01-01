from __future__ import annotations
"""Bounded worked solutions with exact sign checks for one square root or modulus."""
from fractions import Fraction
from math import isqrt
import re

from worked_polynomial import add, mul, parse, show, value

# Accept only explicitly worked prompts. Refuse to reinterpret restrictions,
# chained equations, or a different variable as part of the real-domain task.
REQUEST = re.compile(
    r"solve\s+(.+?)(?:\s+over the real numbers)?[.!]\s+"
    r"(?:show the two cases|show (?:the )?work|show (?:your )?steps|"
    r"show the excluded domain value and check any solution|"
    r"check (?:any candidate|each candidate|the solutions) in the original equation)[.!]?",
    re.I,
)

def sign(x):
    return (x > 0) - (x < 0)

def surd_sign(a,b,d):
    if not b or not d: return sign(a)
    if not a or sign(a) == sign(b): return sign(b)
    return sign(a) * sign(a*a-b*b*d)

def label(a,b,d):
    if not b:
        return str(a).replace('-', '−')
    coefficient = '' if abs(b) == 1 else f'{abs(b)}·'
    return ((str(a).replace('-', '−') + (' − ' if b < 0 else ' + ')) if a
            else ('−' if b < 0 else '')) + f'{coefficient}√({d})'

def roots(p):
    if not p: return None
    if max(p) > 2: raise ValueError('Degree too high')
    a,b,c=(p.get(i,Fraction(0)) for i in (2,1,0))
    if not a:
        return [(-c/b,0,0)] if b else []
    d=b*b-4*a*c
    if d < 0: return []
    n,m=isqrt(d.numerator),isqrt(d.denominator)
    if n*n == d.numerator and m*m == d.denominator:
        r=Fraction(n,m)
        return [(x,0,0) for x in sorted({(-b-r)/(2*a),(-b+r)/(2*a)})]
    scale=abs(Fraction(1)/(2*a))
    return [(-b/(2*a),-scale,d),(-b/(2*a),scale,d)]

def check(p,x):
    a,b,d=x
    if not b:
        return sign(value(p,a))
    p0,p1,p2=(p.get(i,0) for i in range(3))
    return surd_sign(p0+p1*a+p2*(a*a+b*b*d), p1*b+2*p2*a*b, d)

def fraction_terms(text):
    depth=0
    cut=None
    for i,c in enumerate(text):
        if c=='(': depth+=1
        elif c==')': depth-=1
        elif c=='/' and depth==0:
            if cut is not None: return None
            cut=i
        if depth<0: return None
    if depth or cut is None: return None
    pos=text[:cut].strip()
    den=text[cut+1:].strip()
    # a/b+c is not the fraction a/(b+c); require parentheses on
    # either side whenever the operand is more than a single atom.
    atom=r"(?:[+-]?(?:[0-9]+(?:\.[0-9]+)?x?|x)(?:\^[012])?|\([^()]+\))"
    if not re.fullmatch(atom,pos) or not re.fullmatch(atom,den): return None
    return parse(pos)[1],parse(den)[1]

def rational(left,right):
    ratio=fraction_terms(left)
    if ratio is None:
        ratio=fraction_terms(right)
        if ratio is None: return None
        right=left
    p,q=ratio
    _,c=parse(right)
    if max(c,default=0)>0 or max(q,default=0)>2: return None
    if not q:
        return 'No real solutions. The denominator is identically zero, so the original expression is never defined.'
    reduced=add(p,mul(c,q),-1)
    if max(reduced,default=0)>2: return None
    forbidden=roots(q)
    banned=', '.join('x = '+label(*r) for r in forbidden)
    domain=f'Denominator restriction: {show(q)} ≠ 0.'
    domain+=(' Exclude '+banned+'.') if banned else ' The denominator has no real zeros.'
    steps=[domain, f'On that domain, multiply by the denominator to get {show(reduced)} = 0.']
    candidates=roots(reduced)
    if candidates is None:
        return 'All real x in the original domain solve the equation.\n'+'\n'.join(steps)
    valid=[]
    for r in candidates:
        name='x = '+label(*r)
        if check(q,r)==0:
            steps.append(name+' is excluded: it makes the original denominator zero.')
        elif check(reduced,r)==0:
            valid.append(name)
            steps.append(name+' checks: the denominator is nonzero and the numerator equals the right side times the denominator.')
        else:
            raise ArithmeticError('candidate mismatch')
    if not candidates: steps.append('The resulting equation has no real roots.')
    answer=('Solution' + ('s' if len(valid)>1 else '') + ': ' + ', '.join(valid)+'.'
            if valid else 'No real solutions.')
    return answer+'\n'+'\n'.join(steps)

RATIONAL_DOMAIN = re.compile(
    r"(?:for\s+x\s*(?P<bound_op>>=|<=|>|<|≥|≤)\s*(?P<bound>[+-]?\d{1,8}(?:\.\d{1,8}|/\d{1,8})?)\s*,\s*)?solve\s+(?P<eq>[0-9.xX^²³()+*/ −×-]{2,150}=[0-9.xX^²³()+*/ −×-]{1,150}?)(?:\s+over the (?:real numbers|reals))?"
    r"(?:[.!]\s*|\s+and\s+)(?:"
    r"show (?:your |the )?work and (?:state|give|list) the excluded values|"
    r"check the (?:original )?domain|"
    r"explain whether the equality is an identity,? and check x\s*=\s*(?P<point>[+-]?\d{1,8}(?:\.\d{1,8}|/\d{1,8})?))"
    r"[.!?]?",re.I,
)

def separate_terms(side):
    depth=0
    last=0
    result=[]
    for index,char in enumerate(side):
        if char=='(': depth+=1
        elif char==')': depth-=1
        elif char in '+-−' and not depth and side[last:index].strip() and side[:index].rstrip()[-1] not in '*/^+-−':
            result.append(side[last:index].strip())
            last=index
    result.append(side[last:].strip())
    if depth or len(result)>6:
        raise ValueError('outside bounded rational sum')
    return result


def domain_operands(expr):
    depth=0
    slash=None
    for i,char in enumerate(expr):
        if char=='(': depth+=1
        elif char==')': depth-=1
        elif char=='/' and depth==0:
            if slash is not None: return None
            slash=i
    if depth or slash is None: return None
    left,right=(segment.strip() for segment in (expr[:slash],expr[slash+1:]))
    def grouped(segment):
        if re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?x?|x)(?:\^[012]|²)?",segment):
            return True
        depth=0
        for i,char in enumerate(segment):
            if char=='(': depth+=1
            elif char==')': depth-=1
            if depth<=0 and i<len(segment)-1: return False
        return segment.startswith('(') and segment.endswith(')') and depth==0
    if not grouped(left) or not grouped(right):
        return None
    return parse(left)[1],parse(right)[1]

def exact_quotient(numerator,denominator):
    # Bounded exact polynomial division for classroom expression cleanup.
    # A nonzero remainder means this product is not a common denominator.
    remainder=numerator
    quotient={}
    degree=max(denominator)
    while remainder and max(remainder)>=degree:
        top=max(remainder)
        term={top-degree:remainder[top]/denominator[degree]}
        quotient=add(quotient,term)
        remainder=add(remainder,mul(term,denominator),-1)
    return None if remainder else quotient

def rational_terms(side):
    terms=[]
    for signed in separate_terms(side):
        factor=-1 if signed.startswith(('-', '−')) else 1
        pos=signed[1:].strip() if signed.startswith(('+','-','−')) else signed
        parts=domain_operands(pos)
        if parts is None:
            if '/' in pos:
                raise ValueError('Outside bounded rational expression syntax')
            parts=(parse(pos)[1],{0:Fraction(1)})
        num,den=parts
        if max(den,default=0)>2:
            raise ValueError('Outside bounded denominator degree')
        terms.append((factor,num,den))
    return terms


def rational_domain(request):
    left,right=(part.strip().casefold() for part in request['eq'].split('='))
    terms=[(polarity*factor,num,den)
           for polarity,side in ((1,left),(-1,right))
           for factor,num,den in rational_terms(side)]
    if any(not den for _,_,den in terms):
        return 'No real solutions. An original denominator is identically zero, so the expression is never defined.'
    denominator_factors=list({tuple(sorted(den.items())):den for _,_,den in terms}.values())
    domain=[den for den in denominator_factors if max(den)>0]
    if not domain:
        return None
    # Keep every original denominator as a restriction, even when factors
    # cancel from either side after multiplying through.
    forbidden=list({x for d in domain for x in roots(d)})
    forbidden.sort(key=lambda x:(float(x[0])+float(x[1])*float(x[2])**.5,str(x)))
    common={0:Fraction(1)}
    for den in sorted(denominator_factors,key=lambda p:max(p),reverse=True):
        if exact_quotient(common,den) is None:
            common=mul(common,den)
    reduced={}
    for polarity,num,own_denominator in terms:
        quotient=exact_quotient(common,own_denominator)
        if quotient is None: raise ArithmeticError('common denominator did not verify')
        reduced=add(reduced,mul(num,quotient),polarity)
    if max(reduced,default=0)>2:
        return None
    restriction='Original domain: '+('exclude '+', '.join('x = '+label(*x) for x in forbidden) if forbidden else 'no real excluded values')+'.'
    bound=Fraction(request['bound']) if request['bound'] is not None else None
    op=request['bound_op']
    passes=lambda x: True if bound is None else {
        '>':lambda n:n>0,'≥':lambda n:n>=0,'>=':lambda n:n>=0,
        '<':lambda n:n<0,'≤':lambda n:n<=0,'<=':lambda n:n<=0,
    }[op](check({1:Fraction(1),0:-bound},x))
    if bound is not None:
        restriction+=f' Also require x {op} {bound}.'
    work='On that domain, clearing the original denominators gives '+show(reduced)+' = 0.'
    candidates=roots(reduced)
    if candidates is None:
        answer='The equation is an identity on its original domain. Every allowed real x is a solution.'
        accepted=[]
    else:
        accepted=[x for x in candidates if all(check(d,x)!=0 for d in domain) and passes(x)]
        answer=('Solutions: '+', '.join('x = '+label(*x) for x in accepted)+'.' if accepted else 'No real solutions.')
    lines=[answer,restriction,work]
    if candidates is not None and len(candidates)>len(accepted):
        for x in candidates:
            if x in accepted: continue
            reason='the original expression is undefined there' if any(check(d,x)==0 for d in domain) else 'it violates the stated domain restriction'
            lines.append('Reject x = '+label(*x)+' because '+reason+'.')
    if request['point'] is not None:
        point=Fraction(request['point'])
        shown=str(point).replace('-','−')
        if any(value(d,point)==0 for d in domain):
            lines.append(f'x = {shown} is not a solution: an original denominator is zero.')
        elif not passes((point,0,0)):
            lines.append(f'x = {shown} violates the stated domain restriction.')
        elif value(reduced,point)==0:
            lines.append(f'x = {shown} is in the original domain and satisfies the equation.')
        else:
            lines.append(f'x = {shown} is in the original domain but does not satisfy the equation.')
    return '\n'.join(lines)

# These forms are deliberately whole-input matches: do not drop a second
# candidate/equation, qualifier, or trailing equality from the user's question.
POINT=r"(?P<point>[+−-]?[0-9]{1,8}(?:\.[0-9]{1,8}|/[0-9]{1,8})?)"
RAT_EXPR=r"[0-9.x^²³()+*/ −×-]{1,110}?"
RAT_EQ=rf"(?P<eq>{RAT_EXPR}={RAT_EXPR})"
CHECK_POINT=tuple(re.compile(prefix+RAT_EQ+suffix+r"[.!?]?",re.I) for prefix,suffix in (
    (rf"is\s+x\s*=\s*{POINT}\s+a\s+solution\s+(?:to|of)\s+",r""),
    (rf"(?:check\s+whether\s+|verify\s+that\s+)x\s*=\s*{POINT}\s+(?:solves|satisfies)\s+",r""),
    (rf"does\s+x\s*=\s*{POINT}\s+satisfy\s+",r""),
    (rf"check\s+x\s*=\s*{POINT}\s+in\s+",r""),
    (rf"is\s+(?:x\s*=\s*)?{POINT}\s+(?:a\s+)?(?:legit|valid|correct)\s+(?:answer|solution)\s+(?:for|to)\s+",r""),
    (rf"can\s+x\s*=\s*{POINT}\s+make\s+",r"\s+true"),
))
EXCLUDE_IN_SOLVE=re.compile(
    r"solve\s+"+RAT_EQ+r"(?:\.\s+|\s+and\s+)"
    r"(?:exclude any undefined (?:x|values)|(?:include|state|list) (?:the )?(?:domain restrictions|excluded values))[.!?]?",re.I)
EXCLUDE_FROM=re.compile(
    r"what (?:x |real )?values are excluded from\s+(?P<expr>"+RAT_EXPR+r")[.!?]?",re.I)

IDENTITY_QUESTION=re.compile(
    r"(?:my friend says\s+|is\s+)"+RAT_EQ+
    r"(?:\s+is)?\s+true for (?:every (?:real )?(?:number|x)|all (?:real )?(?:numbers|x))"
    r"(?:[.!]\s+is (?:she|he|that|this) right)?[.!?]?",re.I)
PROPOSED_WORK=re.compile(
    r"(?:(?:ok\s+so\s+)?i have\s+|solve\s+)?"+RAT_EQ+r"\.\s*"
    r"(?:"
    r"cancel the (?:bottoms|denominators)\s+and\s+x\s*=\s*"+POINT+r",?\s*(?:done(?:\s+right)?|right)"
    r"|i (?:canceled|cancelled) the "+RAT_EXPR+r" and got\s+x\s*=\s*(?P<canceled>[+−-]?[0-9]{1,8}(?:\.[0-9]{1,8}|/[0-9]{1,8})?)[.!]\s*(?:good|right|is that right)"
    r"|cross[- ]multiplying gave me\s+x\s*=\s*(?P<crossed>[+−-]?[0-9]{1,8}(?:\.[0-9]{1,8}|/[0-9]{1,8})?)[.!]\s*can a fraction be right"
    r"|i multiplied (?:everything|both sides) by "+RAT_EXPR+
    r"|i got\s+x\s*=\s*(?P<first>[+−-]?[0-9]{1,8}(?:\.[0-9]{1,8}|/[0-9]{1,8})?)"
    r"\s+and\s+x\s*=\s*(?P<second>[+−-]?[0-9]{1,8}(?:\.[0-9]{1,8}|/[0-9]{1,8})?)[.!]\s*why does my teacher want a check"
    r")[.!?]?",re.I)


def check_rational_point(equation, raw, include_domain=True):
    if '/' not in equation:
        return None
    point=Fraction(raw.replace('−','-'))
    left,right=[rational_terms(part.strip().casefold()) for part in equation.split('=')]
    if not any(not den or max(den)>0 for side in (left,right) for _,_,den in side):
        # Leave non-rational equations to the existing route.
        return None
    shown=str(point).replace('-','−')
    exclusions={x for side in (left,right) for _,_,den in side if den for x in roots(den)}
    domain='\nOriginal domain: exclude '+', '.join('x = '+x for x in [label(*r) for r in sorted(exclusions)])+'.' if exclusions and include_domain else ''
    for side in (left,right):
        for _,_,den in side:
            if value(den,point)==0:
                return (f'No. x = {shown} is not a solution: the original equation is undefined there.\n'
                        f'Substituting x = {shown} into the original denominator {show(den)} gives 0. '
                        'Canceling a factor does not restore an excluded value.'+domain)
    a,b=[sum((factor*value(num,point)/value(den,point) for factor,num,den in side),Fraction(0)) for side in (left,right)]
    verdict=f'Yes. x = {shown} satisfies the original equation.' if a==b else f'No. x = {shown} does not satisfy the original equation.'
    return (verdict+'\n'+f'All original denominators are nonzero. At x = {shown}, '
            f'the left side is {str(a).replace("-","−")}; the right side is {str(b).replace("-","−")}.'+domain)

# Do not let the native chained fallback choose an implicit grouping
# when a school problem also asks to apply it to missing source material.
UNSUPPLIED_CHAIN = re.compile(
    r"solve\s+"+RAT_EQ+r",?\s+then\s+.+\b(?:the other one|my other equation|the previous problem)\b[^=]*[.!?]?",re.I)
UNCLEAR_GROUPING=re.compile(r"(?P<num>[0-9x]+)\s*/\s*(?P<den>x[+−-][0-9]+)(?![0-9.])",re.I)

def unresolved_rational_chain(query):
    chain=UNSUPPLIED_CHAIN.fullmatch(query)
    if not chain:
        return None
    if unclear:=UNCLEAR_GROUPING.search(chain['eq']):
        num,den=unclear['num'],unclear['den']
        return (f'I need one rational equation with the denominator in parentheses. '
                f'Did you mean {num}/({den}) or ({num}/{den[0]}){den[1:]}? '
                'Please also paste the other equation so I can check both in order.')
    return None


def plain_rational_request(query):
    if clarification:=unresolved_rational_chain(query):
        return clarification
    for pattern in CHECK_POINT:
        if m:=pattern.fullmatch(query):
            return check_rational_point(m['eq'],m['point'])
    if m:=IDENTITY_QUESTION.fullmatch(query):
        if '/' in m['eq']:
            return rational_domain({'eq':m['eq'],'bound':None,'bound_op':None,'point':None})
    if m:=PROPOSED_WORK.fullmatch(query):
        solved=rational_domain({'eq':m['eq'],'bound':None,'bound_op':None,'point':None}) if '/' in m['eq'] else None
        if not solved:
            return None
        points=[m[k] for k in ('point','canceled','crossed','first','second') if m[k] is not None]
        checked=[check_rational_point(m['eq'],x,include_domain=False) for x in points]
        return '\n'.join([solved]+[x for x in checked if x])
    if m:=EXCLUDE_IN_SOLVE.fullmatch(query):
        if '/' in m['eq']:
            return rational_domain({'eq':m['eq'],'bound':None,'bound_op':None,'point':None})
    if m:=EXCLUDE_FROM.fullmatch(query):
        if '/' not in m['expr']:
            return None
        denoms=[den for _,_,den in rational_terms(m['expr'].strip().casefold())]
        if any(not den for den in denoms):
            return 'The original expression is never defined: a denominator is identically zero.'
        excluded={label(*x) for den in denoms for x in roots(den)}
        if not excluded:
            return 'There are no excluded real values; none of the original denominators can be zero.'
        return ('Exclude '+', '.join('x = '+x for x in sorted(excluded))+'. '
                'Each makes an original denominator zero, even if a factor can be canceled.')
    return None


def solve(query):
    if len(query)>360 or '\n' in query: return None
    if domain:=RATIONAL_DOMAIN.fullmatch(query.strip()):
        try:
            return rational_domain(domain)
        except (ArithmeticError, ValueError, SyntaxError):
            return None
    request=REQUEST.fullmatch(query.strip())
    if not request:
        try: return plain_rational_request(query.strip())
        except (ArithmeticError, ValueError, SyntaxError): return None
    equation=request[1]
    if equation.count('=') != 1: return None
    left,right=map(str.strip,equation.split('='))
    if re.fullmatch(r'(?:sqrt\s*|√)\(.+\)|\|[^|]+\|',right):
        left,right=right,left
    try:
        absolute=re.fullmatch(r'\|([^|]+)\|',left)
        if absolute:
            _,p=parse(absolute[1])
            _,r=parse(right)
            if max(p,default=0)>1 or max(r,default=0)>0: return None
            target=r.get(0,Fraction(0))
            if target < 0:
                return 'No real solutions. An absolute value is never negative.'
            if not p.get(1):
                return ('Every real x is a solution.' if abs(p.get(0,0))==target
                        else 'No real solutions.') + f' The left side is the constant {abs(p.get(0,0))}.'
            lines=[f'|{show(p)}| = {target} means {show(p)} = {target}'
                   + (f' or {show(p)} = {-target}.' if target else '.')]
            seen=[]
            for t in dict.fromkeys((target,-target)):
                x=(t-p.get(0,0))/p[1]
                if abs(value(p,x)) != target: raise ArithmeticError('candidate mismatch')
                seen.append(str(x))
                lines.append(f'{show(p)} = {t} gives x = {x}. Check: |{value(p,x)}| = {target}.')
            return 'Solution' + ('s' if len(seen)>1 else '') + ': ' + ', '.join('x = '+x for x in seen) + '.\n' + '\n'.join(lines)
        radical=re.fullmatch(r'(?:sqrt\s*|√)\((.+)\)',left,re.I)
        if not radical: return rational(left,right)
        _,p=parse(radical[1])
        _,q=parse(right)
        if max(p,default=0)>2 or max(q,default=0)>1: return None
        reduced=add(mul(q,q),p,-1)
        candidates=roots(reduced)
        if candidates is None:
            return (f'Squaring leaves an identity, but the original equation is true only where '
                    f'{show(q)} ≥ 0. There the radicand equals ({show(q)})². The solutions are exactly '
                    f'all real x satisfying {show(q)} ≥ 0.')
        explanation=[f'Require {show(p)} ≥ 0 and {show(q)} ≥ 0 before squaring.',
                     f'Squaring gives {show(p)} = ({show(q)})², or {show(reduced)} = 0.']
        accepted=[]
        for root in candidates:
            candidate=label(*root)
            if check(q,root)<0 or check(p,root)<0:
                explanation.append(f'x = {candidate} is rejected: it fails the original sign conditions.')
            elif check(reduced,root)==0:
                accepted.append(candidate)
                explanation.append(f'x = {candidate} checks: the right side is nonnegative and its square equals the radicand.')
            else:
                raise ArithmeticError('candidate mismatch')
        if not candidates:
            explanation.append('The squared equation has no real roots.')
        answer=('Solution' + ('s' if len(accepted)>1 else '') + ': ' +
                ', '.join('x = '+x for x in accepted) + '.' if accepted else 'No real solutions.')
        return answer + '\n' + '\n'.join(explanation)
    except (ArithmeticError, ValueError, SyntaxError):
        return None
