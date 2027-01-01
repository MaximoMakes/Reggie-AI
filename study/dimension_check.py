from __future__ import annotations
"""Check classroom equation dimensions without guessing values or assuming an equation is true."""
import ast
from dataclasses import dataclass
from fractions import Fraction
import re

from typed_formula import DIMENSION_UNITS, EMPTY, TRANSLATE, assignments, expression, parse_qty

FORMAT=re.compile(r"^(?:check (?:the )?(?:dimensions|units)(?: of)?:|is (?:this equation )?dimensionally consistent\s*:)\s*(.*?)\s*\.\s*units\s*:\s*(.*?)\s*[.!?]?$",re.I)
INTENT=re.compile(r"^(?:check (?:the )?(?:dimensions|units)|is (?:this equation )?dimensionally consistent)\s*[:?]",re.I)
SUPERSCRIPT=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺','0123456789-+')
REFERENCE='https://openstax.org/books/university-physics-volume-1/pages/1-4-dimensional-analysis'
CONCEPT=re.compile(r"(?:what (?:is|does) dimensional analysis(?: check)?|what is dimensional consistency|explain dimensional analysis|does dimensional consistency prove an equation is correct)[.?!]?",re.I)

@dataclass(frozen=True)
class Measure:
    dim:tuple[int,int,int,int,int]
    bare_zero:bool=False

class Mismatch(ValueError):
    pass

def unit(d):
    return '·'.join(x if k==1 else f'{x}^{k}' for x,k in zip(DIMENSION_UNITS,d) if k) or 'dimensionless'

def tidy(s):
    s=re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+',lambda m:'^'+m[0].translate(SUPERSCRIPT),s)
    return s.translate(TRANSLATE)

def parse_unit(s):
    s=re.sub(r'\bohms?\b','Ω',s,flags=re.I)
    return parse_qty('1 '+s).dim

def report_equation(row, supplied):
    lhs, rhs=map(str.strip,row.split('='))
    applied={}
    trail=[]
    def measure(formula):
        _,src,root,literals=expression(formula)
        def text(n):
            return (ast.get_source_segment(src,n) or '').replace('**','^')
        def expand(n):
            s=text(n)
            return re.sub(r'__qty_\d+',lambda m:'('+unit(literals[m[0]].dim)+' quantity)',s)
        def record(n,d):
            if len(trail)<10:
                step=f'{expand(n)} has dimensions {unit(d)}.'
                if step not in trail: trail.append(step)
        def bound(dim):
            if any(abs(x)>24 for x in dim):
                raise ValueError('the dimension exponents exceed this checker’s supported range')
            return dim
        def calc(n):
            if isinstance(n,ast.Name):
                if n.id in literals:
                    return Measure(literals[n.id].dim)
                if n.id not in supplied:
                    raise ValueError('give the unit of '+n.id)
                d=applied[n.id]=supplied[n.id]
                return Measure(d)
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):
                raw=text(n)
                if not re.fullmatch(r'\d{0,8}(?:\.\d{1,8})?',raw):
                    raise ValueError('use a plain decimal or fraction for numeric constants')
                return Measure(EMPTY,not Fraction(raw))
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                return calc(n.operand)
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and len(n.args)==1 and not n.keywords:
                name=n.func.id
                a=calc(n.args[0])
                if name in ('sin','cos','tan','exp','ln','log','log10'):
                    if a.dim!=EMPTY:
                        raise Mismatch(f'{name} needs a dimensionless argument, but {expand(n.args[0])} has dimensions {unit(a.dim)}.')
                    record(n,EMPTY)
                    return Measure(EMPTY)
                if name=='abs':
                    record(n,a.dim)
                    return a
                if name=='sqrt':
                    if any(k%2 for k in a.dim):
                        raise ValueError('this square root requires fractional dimension exponents, beyond this checker’s supported units')
                    d=tuple(k//2 for k in a.dim)
                    record(n,d)
                    return Measure(d,a.bare_zero)
            if isinstance(n,ast.BinOp):
                a=calc(n.left)
                if isinstance(n.op,ast.Pow):
                    power=text(n.right)
                    if not re.fullmatch(r'[+-]?[0-4]',power):
                        raise ValueError('write powers as fixed small integer exponents; variable exponents are not supported')
                    k=int(power)
                    if a.bare_zero and k<=0:
                        raise ValueError('zero to a nonpositive power is not checked by this model')
                    d=bound(tuple(k*x for x in a.dim))
                    record(n,d)
                    return Measure(d,a.bare_zero)
                b=calc(n.right)
                if isinstance(n.op,(ast.Add,ast.Sub)):
                    if a.bare_zero or b.bare_zero:
                        nonzero=b if a.bare_zero else a
                        record(n,nonzero.dim)
                        return nonzero
                    if a.dim!=b.dim:
                        op='add' if isinstance(n.op,ast.Add) else 'subtract'
                        raise Mismatch(f'Cannot {op} {expand(n.left)} ({unit(a.dim)}) and {expand(n.right)} ({unit(b.dim)}).')
                    record(n,a.dim)
                    return a
                if isinstance(n.op,(ast.Mult,ast.Div)):
                    k=1 if isinstance(n.op,ast.Mult) else -1
                    if k<0 and b.bare_zero:
                        raise ValueError('division by an explicit zero is undefined')
                    d=bound(tuple(x+k*y for x,y in zip(a.dim,b.dim)))
                    record(n,d)
                    return Measure(d)
            raise ValueError('only variables, numbers, parentheses, and basic arithmetic are supported')
        return calc(root)
    try:
        a,b=measure(lhs),measure(rhs)
    except Mismatch as exc:
        return 'worked','Dimensionally inconsistent. '+str(exc)+(('\n'+'\n'.join(trail)) if trail else '')
    notes=['Given dimensions: '+ '; '.join(f'{k}: {unit(d)}' for k,d in applied.items())+'.'] if applied else []
    if a.bare_zero or b.bare_zero:
        label=unit(b.dim if a.bare_zero else a.dim)
        summary=f'Dimensionally consistent when the bare zero means zero in the other side’s units ({label}).'
    else:
        same=a.dim==b.dim
        summary=('Dimensionally consistent.' if same else 'Dimensionally inconsistent.')+f' Left: {unit(a.dim)}. Right: {unit(b.dim)}.'
    return 'worked','\n'.join([summary,*notes,*trail,'Matching dimensions do not prove the equation, its coefficients, or its assumptions are correct.'])

def solve(q):
    if type(q) is not str or len(q)>570 or '\n' in q or '\r' in q:
        return None
    if CONCEPT.fullmatch(q.strip()):
        return 'concept',('Dimensional analysis checks whether the quantities in an equation can be combined and whether both sides have the same dimensions. For example, velocity × time gives length, so it can be compared with displacement. Kilometres and metres have the same dimensions but different scales. The check can catch mistakes but cannot prove a formula, its coefficients, or the assumptions behind it.\nReference: OpenStax University Physics, Dimensional Analysis: '+REFERENCE)
    normalized=tidy(q.strip())
    m=FORMAT.fullmatch(normalized)
    if not m:
        if INTENT.match(normalized):
            return 'missing','Use “Check dimensions: left side = right side. Units: x=m; t=s.” List units for every symbol; use 1 for dimensionless quantities.'
        return None
    if m[1].count('=')!=1:
        return 'missing','Give one equality for this check.'
    try:
        supplied=assignments(m[2],parse_unit)
        return report_equation(m[1],supplied)
    except (ValueError,SyntaxError,ZeroDivisionError) as exc:
        return 'missing',f'I couldn’t check the dimensions: {exc}. Use 1 for dimensionless quantities.'
