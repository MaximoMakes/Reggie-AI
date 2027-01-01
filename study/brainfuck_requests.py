from __future__ import annotations
"""Explicit, offline Brainfuck commands; unrelated languages fall through."""
import json
from math import gcd
import re
from byte_ops import propose as typed_byte_recipe
from byte_permutations import propose as permutation_recipe
from brainfuck_core import BrainfuckError, SOURCE_LIMIT, STEP_LIMIT, TAPE_LENGTH, compile_program, display, run_program

_REQUEST=re.compile(
    r"^(?:(?:please )?(?P<verb>run|execute|compile|validate|check) +(?:this +|the following +)?brainfuck(?: +(?:program|code))?(?: +offline)?"
    r"(?: +and +(?:tell|show) +me +(?:the +)?(?:exact +)?output)?"
    r"|(?P<traceverb>trace) +(?:this +|the following +)?brainfuck(?: +(?:program|code))?"
    r"|(?:what (?:does|will) +(?:this +|the following +)?brainfuck +(?:program|code) +(?:output|print)\??)"
    r"(?: +show +(?:me +)?(?:the +)?(?:small +)?(?:loop +)?(?P<trace>trace))?)[ :]*:\s*(?P<body>.+)$",re.I|re.S)
_FENCE=re.compile(r"^```(?:brainfuck|bf)?[ \t]*\r?\n(?P<body>.*?)\r?\n```[ \t]*$",re.I|re.S)
_INPUT=re.compile(r'(?im)^Input:[ \t]*(?P<data>"(?:[^"\\\r\n]|\\.)*")[ \t]*$')
_LITERAL=re.compile(r'^(?:compile +brainfuck|write +(?:a +)?brainfuck(?: +program)?) +to +print +(?P<data>"(?:[^"\\\r\n]|\\.)*")[.!]?$',re.I)
_ECHO=re.compile(r'^(?:compile +brainfuck\s*:\s*|(?:compile +brainfuck|write +(?:a +)?brainfuck(?: +program)?) +to +)echo +(?P<n>[0-9]{1,2}) +(?:input +)?bytes?[.!]?$',re.I)

_RAW_INPUT=re.compile(r"(?im)^Input[ \t]+bytes[ \t]*:[ \t]*(?P<data>[^\r\n]*)$")
_RAW_LIMIT=128

def raw_input(body):
    matches=list(_RAW_INPUT.finditer(body))
    if not matches:
        return None
    if len(matches)!=1 or _INPUT.search(body) or matches[0].end()!=len(body):
        raise BrainfuckError("Put exactly one Input bytes: [0, 255] line after the code, not both text and bytes.")
    match=matches[0]
    data=match["data"].strip()
    if len(data)>_RAW_LIMIT*6+2:
        raise BrainfuckError(f"Raw input is limited to {_RAW_LIMIT} byte values.")
    # Validate token type and size before converting; JSON booleans, strings,
    # floats and nested arrays are not bytes.
    if not re.fullmatch(r"\[ *(?:[0-9]{1,3} *(?:, *[0-9]{1,3} *)*)?\]",data):
        raise BrainfuckError("Input bytes must be a list of whole numbers from 0 to 255, for example [0, 255].")
    try:
        vals=json.loads(data)
    except json.JSONDecodeError as exc:
        raise BrainfuckError("Use a JSON list of decimal bytes without leading zeros.") from exc
    if len(vals)>_RAW_LIMIT:
        raise BrainfuckError(f"Raw input is limited to {_RAW_LIMIT} byte values.")
    if any(not 0<=x<=255 for x in vals):
        raise BrainfuckError("Input bytes must be whole numbers from 0 to 255.")
    return body[:match.start()].rstrip(),bytes(vals)

def display_raw(outcome):
    # VM output is already bounded; preserve every byte for exact replay.
    _, _, tail=display(outcome).partition("\n")
    return f"Brainfuck output bytes: {list(outcome.output)}\n{tail}"

def compile_literal(data:bytes)->str:
    """Emit byte-producing source and let the independent VM verify it."""
    if len(data)>60:
        raise BrainfuckError("Print target is limited to 60 UTF-8 bytes.")
    src=[];current=0
    for byte in data:
        delta=(byte-current)%256
        src.append(('+'*delta if delta<=128 else '-'*(256-delta))+'.')
        current=byte
    source=''.join(src)
    if run_program(source).output != data:
        raise BrainfuckError("Generated program did not reproduce the requested bytes.")
    return source

def compile_echo(n:int)->str:
    if not 1<=n<=64:
        raise BrainfuckError("Echo compiler supports 1 to 64 input bytes.")
    source=',.'*n
    fixture=bytes((31+73*i)%256 for i in range(n))
    if run_program(source,fixture).output != fixture:
        raise BrainfuckError("Generated program failed the offline check.")
    return source

_EXPLAIN_SOURCE=re.compile(r"^(?:please +)?(?:explain|describe) +(?:this +)?brainfuck(?: +(?:program|code))?\s*:\s*(.+)$",re.I|re.S)
_EXPLAIN_LOOP=re.compile(r"^(?:please +)?(?:explain how|explain why|how does) +the loop in +([\[\],.+<>-]{3,240}) +[a-z][^\r\n]{3,110}$",re.I)
_ZERO_ECHO=re.compile(r"^(?:please +)?(?:write|compile|generate) +(?:a +)?brainfuck(?: +(?:program|code))? +(?:that|to) +echo(?:es)? +(?:input +)?bytes +(?:until|up to but not including) +(?:it reads? +)?(?:the first +|a +)?(?:zero|0)(?: +is read| +byte)?[.!]?$",re.I)
_ECHO_SOURCE=',[.,]'

def _straight_effect(block, pointer, cells, output):
    """Compose fixed displacements and modulo-cell offsets, recording observations."""
    if any(ins.op not in "><+-." for ins in block):
        return None
    for ins in block:
        op=ins.op
        if op in "><":
            pointer+=1 if op==">" else -1
            if not 0<=pointer<TAPE_LENGTH:
                return None
        elif op in "+-":
            cells[pointer]=(cells.get(pointer,0)+(1 if op=="+" else -1))%256
        else:
            output.append(cells.get(pointer,0))
    return pointer


def _closed_proof(code):
    """A straight sequence or one affine loop. Never call the VM or unroll loops."""
    if not code or any(ins.op=="," for ins in code):
        return None
    cells,output={},[]
    loops=[(i,ins.target) for i,ins in enumerate(code) if ins.op=="["]
    if not loops:
        pointer=_straight_effect(code,0,cells,output)
        if pointer is None:
            return None
        reasoning='There is no loop or input; fixed cell changes compose modulo 256, and each dot reports the cell at its position.'
    elif len(loops)==1:
        a,b=loops[0]
        guard=_straight_effect(code[:a],0,cells,output)
        if guard is None:
            return None
        offsets={}
        cursor=guard
        for ins in code[a+1:b]:
            op=ins.op
            if op in "><":
                cursor+=1 if op==">" else -1
                if not 0<=cursor<TAPE_LENGTH:
                    return None
            elif op in "+-":
                offsets[cursor]=offsets.get(cursor,0)+(1 if op=="+" else -1)
            else:
                return None
        if cursor!=guard:
            return None
        start=cells.get(guard,0)
        step=offsets.get(guard,0)
        if step==-1:
            n=start
        else:
            # The only loop-exit predicate observes one wrapping byte.
            # Enumerate its 256 possible residues, not program iterations,
            # output, or the rest of the tape.
            state=start
            seen=set()
            while state!=0 and state not in seen:
                seen.add(state)
                state=(state+step)%256
            if state:
                divisor=gcd(abs(step),256)
                return (f"Static proof (zero-initialized 8-bit tape; pointer starts at cell 0). "
                        f"The loop returns to cell {guard}, which starts at byte {start} and changes by {step:+d} per pass modulo 256. "
                        f"Its remainder modulo {divisor} stays {start % divisor}; zero has remainder 0. "
                        f"The guard repeats after {len(seen)} pass(es) without reaching zero, so the loop does not terminate. "
                        f"Output bytes before the loop: {output}. Nothing after the loop is reached. I did not run the program.")
            n=len(seen)
        if a+1+(b-a)*n+len(code)-b-1>STEP_LIMIT:
            return None
        for cell,delta in offsets.items():
            cells[cell]=(cells.get(cell,0)+n*delta)%256
        pointer=_straight_effect(code[b+1:],guard,cells,output)
        if pointer is None:
            return None
        effects=', '.join(f'cell {i}: {d:+d} per pass' for i,d in sorted(offsets.items()) if i!=guard and d)
        if step==-1:
            reasoning=(f'The loop starts at cell {guard} with byte {n}, returns to that cell, and subtracts one per pass. '
                       f'It runs {n} pass(es) and clears cell {guard}.')
        else:
            reasoning=(f'The loop starts at cell {guard} with byte {start}, returns to that cell, and changes it by {step:+d} per pass modulo 256. '
                       f'The first zero is reached after {n} pass(es).')
        if effects:
            reasoning+=f' Other changes are modulo 256 ({effects}).'
    else:
        return None
    return (f'Static proof (zero-initialized 8-bit tape; pointer starts at cell 0). {reasoning} '
            f'Predicted output bytes: {output}. Final pointer: cell {pointer}. I did not run the program.')


def _sequential_proof(code):
    """Compose up to four closed affine loops, with no nesting or I/O in a loop."""
    loops=[(i,ins.target) for i,ins in enumerate(code) if ins.op=="["]
    if not 2<=len(loops)<=4 or any(ins.op=="," for ins in code):
        return None
    if any(left[1]>=right[0] for left,right in zip(loops,loops[1:])):
        return None
    # Validate every loop body up front, even later unreachable loops.
    for a,b in loops:
        if any(ins.op not in "><+-" for ins in code[a+1:b]):
            return None
        if sum(1 if ins.op==">" else -1 if ins.op=="<" else 0 for ins in code[a+1:b]):
            return None
    cells,output={},[]
    pointer,cursor,spent=0,0,0
    reasons=[]
    for ordinal,(a,b) in enumerate(loops,1):
        pointer=_straight_effect(code[cursor:a],pointer,cells,output)
        if pointer is None:
            return None
        spent+=a-cursor+1
        if spent>STEP_LIMIT:
            return None
        at=pointer
        offsets={}
        for ins in code[a+1:b]:
            op=ins.op
            if op in "><":
                at+=1 if op==">" else -1
                if not 0<=at<TAPE_LENGTH:
                    return None
            else:
                offsets[at]=offsets.get(at,0)+(1 if op=="+" else -1)
        assert at==pointer
        initial=cells.get(pointer,0)
        residue=initial
        delta=offsets.get(pointer,0)
        seen=set()
        while residue and residue not in seen:
            seen.add(residue)
            residue=(residue+delta)%256
        if residue:
            divisor=gcd(abs(delta),256)
            reasons.append(f"Loop {ordinal}: cell {pointer} starts at {initial}, changes by {delta:+d} per pass, "
                           f"and repeats its nonzero guard after {len(seen)} pass(es). Its remainder modulo "
                           f"{divisor} stays {initial%divisor}, so it cannot reach zero.")
            return ("Sequential static proof (zero-initialized 8-bit tape). "+ " ".join(reasons)+
                    f" Output bytes before loop {ordinal}: {output}. Nothing after it is reached. I did not run the program.")
        count=len(seen)
        spent+=(b-a)*count
        if spent>STEP_LIMIT:
            return None
        for cell,change in offsets.items():
            cells[cell]=(cells.get(cell,0)+count*change)%256
        changes=", ".join(f"cell {cell} = {cells[cell]}" for cell in sorted(offsets) if cell!=pointer)
        reasons.append(f"Loop {ordinal}: cell {pointer} starts at {initial}, changes by {delta:+d} per pass, "
                       f"and reaches zero after {count} pass(es)."+(f" Other effects: {changes}." if changes else ""))
        cursor=b+1
    pointer=_straight_effect(code[cursor:],pointer,cells,output)
    if pointer is None or spent+len(code)-cursor>STEP_LIMIT:
        return None
    return ("Sequential static proof (zero-initialized 8-bit tape). "+" ".join(reasons)+
            f" Predicted output bytes: {output}. Final pointer: cell {pointer}. I did not run the program.")



_INLINE_CODE=re.compile(r"`([\[\]<>+.,\- ]{1,180})`")
_STATIC_LEAD=re.compile(r"^(?:please[ ]+|can you[ ]+|could you[ ]+)?(?:explain\b|describe\b|what (?:does|would|happens)\b|in[ ]+<code>,?[ ]+which[ ]+cell\b)",re.I)
_EXEC_LEAD=re.compile(r"^(?:please[ ]+|can you[ ]+|could you[ ]+)?(?:run|execute|trace|compile|validate)\b",re.I)
_NO_RUN=re.compile(r"(?:don't|don’t|do not|never)[ ]+(?:run|execute)|without[ ]+(?:running|executing)|from[ ]+the[ ]+text[ ]+alone",re.I)
_OUTPUT_AMBIGUOUS=re.compile(r"\bwhat[ ]+(?:byte|value)[^?]{0,75}\boutput",re.I)
def static_inline_request(q):
    if not isinstance(q,str) or len(q)>260 or "\n" in q or "\r" in q:
        return None
    spans=list(_INLINE_CODE.finditer(q))
    if not spans or q.count("`")!=2*len(spans):
        return None
    words=_INLINE_CODE.sub("<code>",q).strip()
    if (_EXEC_LEAD.match(words) or re.search(r"\b(?:no (?:explanation|explanations) needed|and (?:run|execute) it)\b",words,re.I)
            or "?" not in words and not _STATIC_LEAD.match(words)):
        return None
    if not _STATIC_LEAD.match(words) and not _NO_RUN.search(words) and not (len(spans)==2 and _OUTPUT_AMBIGUOUS.search(words)):
        return None
    if len(spans)>1:
        return "Which quoted snippet should I explain? Send one at a time. I didn’t run either program." if len(spans)==2 and (_OUTPUT_AMBIGUOUS.search(words) or re.search(r"\bbrainfuck\b",words,re.I)) else None
    code=spans[0][1]
    sbf=bool(re.search(r"\bbrainfuck\b",words,re.I))
    distinctive=True and len(code.strip())>=4 and bool(re.search(r"[\[\]<>]",code)) and bool(re.search(r"[+\-.]",code))
    if not sbf and not distinctive:
        return None
    return code

def tutor(query):
    """Analyze source without running it, or return one checked input pattern."""
    if not isinstance(query,str) or not 12<=len(query)<=430:
        return None
    q=query.strip()
    if _ZERO_ECHO.fullmatch(q):
        witness=run_program(_ECHO_SOURCE,bytes(range(1,256))+b'\0\xff')
        if witness.output!=bytes(range(1,256)) or witness.input_consumed!=256:
            return 'I couldn’t verify the zero-terminated echo program.'
        fence=chr(96)*3
        return ('This checked Brainfuck program echoes input bytes until the first zero or end of input. '
                'It does not output the zero or any bytes after it.\n\n'
                +fence+'brainfuck\n'+_ECHO_SOURCE+'\n'+fence)
    match=_EXPLAIN_SOURCE.fullmatch(q) or _EXPLAIN_LOOP.fullmatch(q)
    inline=None if match else static_inline_request(q)
    if not match and not inline:
        return None
    if inline and inline.startswith("Which quoted snippet"):
        return inline
    body=(match[1] if match else inline).strip()
    if fence:=_FENCE.fullmatch(body):
        body=fence['body']
    if len(body)>240:
        return 'For a static explanation, paste up to 240 source characters.'
    try:
        code=compile_program(body)
    except BrainfuckError as exc:
        return f'Brainfuck: {exc} I did not execute the program.'
    source=''.join(x.op for x in code)
    if source==_ECHO_SOURCE:
        return ('The first comma reads a byte into the current cell. “[” checks that cell; a zero skips the loop. '
                'Inside, “.” outputs the byte and “,” reads the next one. “]” repeats if that new byte is nonzero. '
                'The first zero byte or end of input stops the loop without printing the zero. I did not execute it.')
    if source=='[-]':
        return 'Each pass subtracts one until the current cell is zero. This clears the cell without moving the pointer or emitting a byte. I did not execute it.'
    if source=='[+]':
        return 'With wrapping 8-bit cells, this loop adds one repeatedly until the current cell wraps to zero (or skips if it is already zero). It does not move the pointer or emit a byte. I did not execute it.'
    if source=='[->+<]':
        return ('Each pass subtracts one from the starting cell, adds one to the cell on its right, and then returns. '
                'If that right cell exists, the loop clears the starting cell and adds its old value to the right cell, modulo 256. I did not execute it.')
    if proof:=_closed_proof(code) or _sequential_proof(code):
        return proof
    pairs=[(ins.offset+1,code[ins.target].offset+1) for ins in code if ins.op=='[']
    text=f'{len(code)} instructions; {len(pairs)} matched loop pair'+('' if len(pairs)==1 else 's')+'.'
    if pairs:
        text+=' An opening bracket skips its loop if the current cell is zero; its closing bracket repeats if the current cell is nonzero.'
        text+=' Bracket source positions: '+', '.join(f'{a}–{b}' for a,b in pairs[:8])+('.' if len(pairs)<=8 else ' (first eight).')
    if inline and _NO_RUN.search(q):
        return text+' This is a static walkthrough; I did not execute the program or infer an output.'
    return (text+' This is a static walkthrough; I did not execute the program or infer an output.'
            +' To see a bounded execution, use:'
            +"\nTrace Brainfuck:\n```brainfuck\n"+body+"\n```"
            +' If the program reads input, append an Input bytes: [0, 255] line with your own bytes.')


def proposal(query):
    if type(query) is not str or not 10<=len(query)<=SOURCE_LIMIT+1024:
        return None
    q=query.strip()
    if re.match(r"^(?:compile|run) with brainfuck compiler\s*:",q,re.I):
        from bf_compile_lab import request
        return request(q,raw_input,BrainfuckError)
    from bf_decimal_digits import propose as decimal_recipe
    if decimal:=decimal_recipe(q):
        return decimal
    if recipe:=typed_byte_recipe(q) or permutation_recipe(q):
        return recipe
    m=_REQUEST.fullmatch(q); literal=_LITERAL.fullmatch(q); echo=_ECHO.fullmatch(q)
    if not (m or literal or echo):
        if re.match(r"^(?:please +)?(?:compile +brainfuck|write +(?:a +)?brainfuck(?: +program)?) +to +",q,re.I):
            return "I can compile Brainfuck source and a few checked requests: print a short literal, echo a fixed number of input bytes, or add, subtract, reverse or duplicate bytes. I don’t have a verified program for that task."
        if re.match(r"^(?:please +)?(?:trace|run|execute|compile) +(?:(?:this|the following) +)?(?:toy +)?brainfuck\b",q,re.I):
            return 'To avoid guessing which symbols are instructions, put the Brainfuck source in a code block after “Trace Brainfuck:” and put Input: "A" (or your own input) on the final line.'
        return None
    if (m and not (literal or echo) and (m["verb"] or "").casefold() == "compile" and re.match(r"^(?:add|subtract|multiply|divide|double|generate|make|write|echo|print) [A-Za-z0-9]",m["body"],re.I)
            and not re.fullmatch(r"[<>+.,\[\]\s-]+",m["body"])):
        return "I don’t have a verified Brainfuck recipe for that operation and input format. To compile a program you already have, paste the Brainfuck instructions in a code block."
    try:
        if literal or echo:
            src=compile_literal(json.loads(literal["data"]).encode("utf-8")) if literal else compile_echo(int(echo["n"]))
            return "Compiled and checked offline:\n```brainfuck\n"+src+"\n```"
        body=m["body"].strip();data=b''
        raw=raw_input(body)
        if raw is not None:
            body,data=raw
        elif inp:=_INPUT.search(body):
            if inp.end()!=len(body):
                raise BrainfuckError("Put the quoted input on the final line.")
            data=json.loads(inp["data"]).encode("utf-8")
            body=body[:inp.start()].rstrip()
        if fence:=_FENCE.fullmatch(body):
            body=fence["body"]
        if (m["verb"] or "").lower() in ('compile','validate','check'):
            code=compile_program(body)
            loops=sum(ins.op=='[' for ins in code)
            return f"Brainfuck compiled offline: {len(code):,} instructions, {loops:,} matched loop pairs. It wasn’t executed."
        outcome=run_program(body,data,trace=bool(m["traceverb"] or m["trace"]))
        return display_raw(outcome) if raw is not None else display(outcome)
    except (BrainfuckError,UnicodeError,json.JSONDecodeError) as exc:
        return "Brainfuck: "+str(exc)
