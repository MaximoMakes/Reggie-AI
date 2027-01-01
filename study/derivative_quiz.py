from __future__ import annotations
"""Generated polynomial practice with exact expression-based grading."""
from dataclasses import dataclass, replace
import re
from worked_polynomial import parse, differentiate, derivative, show

_START=re.compile(r"^(?:please +)?quiz me on (?:basic +)?(?:polynomial +)?derivatives?(?:[, ]+one question at a time)?(?:[.?!] +don.t tell me the answer yet)?[.?!]?$",re.I)
_ANSWER=re.compile(r"^(?:(?:f[′']\(x\)|y[′']|(?:the |my )?answer|(?:the )?derivative)\s*(?:=|is|:)\s*)?(?P<expr>[0-9.x^()+*/ \-−×²³]{1,90})[?!]?$",re.I)
_NEXT=re.compile(r"^(?:next(?: question)?|ask me (?:one more|another|a different) question|give me a similar one)[.?!]?$",re.I)
_REVEAL=re.compile(r"^(?:answer|what is the answer|reveal(?: the answer)?)[.?!]?$",re.I)
_EXPLAIN=re.compile(r"^(?:explain why|why)(?P<then>,? then ask (?:me )?(?:another|a different) question)?[.?!]?$",re.I)
_PICK=re.compile(r"^(?:harder one|try this one|next problem|ask me about) *:? *f\(x\) *= *(?P<expr>.+?)[.!?]?$",re.I)
_START_CUSTOM=re.compile(r"^(?P<intro>quiz me on (?:basic +)?(?:polynomial +)?derivatives?)(?:[, ]+one question at a time)?[.?!] +(?:start with|ask me about) +f\(x\) *= *(?P<expr>.+?)[.!?]?$",re.I)
_START_USING=re.compile(r"^(?:please +)?quiz me on (?:basic +)?(?:polynomial +)?derivatives? +(?:using|with) +(?:f\(x\) *= *)?(?P<expr>[0-9.x^()+*/ \-−×²³]{1,110})[.!?]?$",re.I)
_PAUSE=re.compile(r"^(?:pause(?: the quiz)?|hold the quiz)[.?!]?$",re.I)
_RESUME=re.compile(r"^(?:resume(?: the quiz)?|continue the quiz)[.?!]?$",re.I)
_SKIP=re.compile(r"^(?:skip(?: this question)?)[.?!]?$",re.I)
_NOTE=re.compile(r"^(?:note|study note) *: *(?P<tip>[^\n]{2,140})$",re.I)
_STOP=re.compile(r"^(?:stop(?: the quiz)?|end (?:the )?quiz)[.?!]?$",re.I)

@dataclass(frozen=True)
class Session:
    index:int=0
    awaiting:bool=True
    expression:str|None=None
    paused:bool=False
    tips:tuple[str,...]=()

def exercise(index):
    n=2+index%3
    a=1+index%5
    b=(2*index)%9
    c=(3*index+4)%11
    return (f"{a}*" if a>1 else "")+f"x^{n}"+(f" + {b}*x" if b else "")+f" + {c}"

def ask(s):
    expr=s.expression or exercise(s.index)
    return f"Question {s.index+1}: What is the derivative of f(x) = {expr.replace('*','·')}?"

def reply(text):
    return {"mode":"offline_derivative_quiz","source":"deterministic","text":text}

def next_item(state):
    power=max(parse(state.expression or exercise(state.index))[1],default=2)
    index=state.index+1
    a=index%4+2
    b=index%5+1
    custom=(f"{a}*x^{power} - {b}*x^2 + 3" if power>=3
            else f"{a}*x^2 - {b}*x + 3") if state.expression else None
    if custom and parse(custom)[1]==parse(state.expression)[1]:
        custom=custom+" + 1"
    return Session(index,expression=custom,tips=state.tips)

def custom_polynomial(value):
    s=value.strip().rstrip(".?! ")
    try:
        _,terms=parse(s)
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        return None
    return s if terms and max(terms)<=6 else None

def propose(state,query):
    if type(query) is not str or not 1<=len(query)<=180 or "\n" in query:
        return None
    q=query.strip()
    if m:=(_START_CUSTOM.fullmatch(q) or _START_USING.fullmatch(q)):
        if expression:=custom_polynomial(m["expr"]):
            picked=Session(expression=expression)
            return picked,reply(ask(picked))
        return state,reply("I can quiz you on a bounded polynomial you provide, but I couldn’t verify that expression.")
    if _START.fullmatch(q):
        state=Session()
        return state,reply(ask(state))
    if state is None:
        return None
    if re.fullmatch(r"(?:ok(?:ay)?[, ]+(?:got it[. ]+)?)?(?:where were we|back to (?:the|my) quiz|repeat (?:the|my) question)[.?!]?",q,re.I):
        if state.paused:
            return state,reply("The quiz is paused. Say “resume” to reopen it.")
        return state,reply(ask(state) if state.awaiting else "You finished that question. Say “next” for another one.")
    if re.fullmatch(r"(?:wait[, ]+(?:quick question(?: first)?[. ]+)?)?what (?:does (?:[‘’'“”\"])?(?:a )?derivative(?:[‘’'“”\"])? (?:actually )?measure|is a derivative)[.?!]?",q,re.I):
        return state,reply("A derivative measures the instantaneous rate of change of a function. On a graph, it is the slope of the tangent line at that point.")
    if _STOP.fullmatch(q):
        return None,reply("Derivative quiz stopped.")
    if _PAUSE.fullmatch(q):
        return replace(state,paused=True),reply("Quiz paused. I’ll keep this question until you say “resume”.")
    if _RESUME.fullmatch(q):
        return replace(state,paused=False),reply(ask(state) if state.awaiting else "Quiz resumed. Say “next” for a new question.")
    if m:=_NOTE.fullmatch(q):
        if len(state.tips)>=8:
            return state,reply("This quiz already has eight study notes. I didn’t add another.")
        return replace(state,tips=(*state.tips,m["tip"])),reply("Saved that study note for this quiz. It wasn’t graded.")
    if q.lower().rstrip(".?!") in ("show my study notes","show quiz notes"):
        return state,reply("\n".join(state.tips) if state.tips else "There are no study notes for this quiz yet.")
    if state.paused:
        return None
    if m:=_PICK.fullmatch(q):
        if expression:=custom_polynomial(m["expr"]):
            picked=Session(state.index+1,expression=expression,tips=state.tips)
            return picked,reply(ask(picked))
        return state,reply("I couldn’t verify that polynomial for the next question.")
    expr=state.expression or exercise(state.index)
    if _SKIP.fullmatch(q):
        if not state.awaiting:
            return state,reply("That question is already finished. Say “next” for a different one.")
        return replace(state,awaiting=False),reply("Skipped, not graded. "+"\n".join(differentiate(expr))+"\n\nSay “next” for another question.")
    if _NEXT.fullmatch(q):
        if state.awaiting:
            return state,reply("This question is still open. You can answer it, or say “answer” to reveal it.\n\n"+ask(state))
        n=next_item(state)
        return n,reply(ask(n))
    if m:=_EXPLAIN.fullmatch(q):
        if state.awaiting:
            return state,reply("Try the power rule on each term. I’ll keep the answer hidden until you finish or ask for it.")
        explanation="\n".join(differentiate(expr))
        if m["then"]:
            n=next_item(state)
            return n,reply(explanation+"\n\n"+ask(n))
        return state,reply(explanation)
    if state.awaiting and _REVEAL.fullmatch(q):
        return replace(state,awaiting=False),reply("\n".join(differentiate(expr))+"\n\nSay “next” for a different question.")
    if state.awaiting and (m:=_ANSWER.fullmatch(q)):
        try:
            actual=parse(m["expr"].rstrip(". "))[1]
        except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
            return state,reply("That doesn’t look like a polynomial answer I can check. Try an expression in x.")
        expected=derivative(parse(expr)[1])
        verdict="Correct." if actual==expected else f"Not quite. The derivative is {show(expected)}."
        if actual!=expected and state.expression is not None:
            _,original=parse(expr)
            differences=[]
            for degree in sorted(expected.keys()|actual.keys(),reverse=True):
                if actual.get(degree,0)==expected.get(degree,0):
                    continue
                if degree+1 in original:
                    differences.append(f"The term {show({degree+1:original[degree+1]})} differentiates to {show({degree:expected[degree]})}.")
                else:
                    differences.append(f"There is no {show({degree:1})} term in the derivative.")
            verdict+="\n"+" ".join(differences)
        return replace(state,awaiting=False),reply(verdict+" Say “why” for the steps or “next” for another question.")
    return None
