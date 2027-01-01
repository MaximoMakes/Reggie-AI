from __future__ import annotations
"""Verified Brainfuck recipe for two ASCII digits in, decimal text out."""
from pathlib import Path
import re
from brainfuck_core import BrainfuckError, run_program

RECIPE=Path(__file__).with_name('add_ascii_digits.bf')
EXPLICIT=re.compile(r'^compile brainfuck\s*:\s*(?:add|sum) two ascii digits as decimal text[.!]?$',re.I)
HEAD=re.compile(r'^(?:(?:can|could) you |please )?(?:write|create|generate|compile|make)(?: me)? (?:a )?brainfuck(?: (?:program|code))?\b|^i[’\']m learning bf\. i want to\b',re.I)
TWO=re.compile(r'\b(?:2|two) (?:ascii )?digit(?:s| characters)\b',re.I)
CHARACTERS=re.compile(r'\b(?:ascii digits?|digit characters|type (?:two|2) digits)\b',re.I)
OUTPUT=re.compile(r'\b(?:as|in) (?:(?:ordinary|plain) )?decimal(?: (?:text|digits))?\b|\bas (?:(?:ascii|normal|readable|plain) )?text\b|\b(?:print|output|emit) decimal (?:text|digits)\b',re.I)
FORBID=re.compile(r'\b(?:subtract|product|multiply|divide|signed|hex|binary|bcd|fixed.width|pad(?:ded)?|unicode|without (?:loops|branching)|at least|no more than|multiple pairs|other language)\b',re.I)
MULTIDIGIT=re.compile(r"\b(?:two numbers up to [0-9]{2,}|multi.digit|(?:2|two).digit (?:numbers|operands))\b",re.I)
SEP=re.compile(r"\b(?:space.separated|separated by|skip (?:the )?(?:space|separator)|separators?)\b",re.I)
ADDER=re.compile(r"^(?:please )?(?:make|write|give)(?: me)? (?:a )?brainfuck adder[.!?]?$",re.I)
RAW=re.compile(r'\b(?:as|into) (?:a |one )?(?:raw|binary) byte\b|\bmod(?:ulo)?\s*256\b',re.I)
SAMPLE=re.compile(r'\b(?:test|run|try)(?: it)? (?:on|with) (?:the )?(?:input[ :]+)?(?:"([^"\r\n]*)"|([^\s.,;!?]+))',re.I)
SAMPLE_ASK=re.compile(r'\b(?:test|run|try)(?: it)? (?:on|with)\b',re.I)


_MULTIPLY_RECIPE=Path(__file__).with_name('multiply_ascii_digits.bf')
_MULTIPLY_COMMAND=r'compile brainfuck\s*:\s*multiply two ascii digits as decimal text'
_MULTIPLY=r'^'+_MULTIPLY_COMMAND+r'(?:[.;]\s*test on\s+(?:"([^"\r\n]*)"|“([^”\r\n]*)”))?[.!?]?$'

def _multiply_decimal(query):
    match=re.fullmatch(_MULTIPLY,query,re.I)
    if not match:
        if re.match(r'^'+_MULTIPLY_COMMAND+r'[.;]\s*test\b',query,re.I):
            return 'Give the test input in quotes as exactly two ASCII digits, like “09”. No test was run.'
        return None
    digits=next((g for g in match.groups() if g is not None),None)
    if digits is not None and not re.fullmatch(r'[0-9]{2}',digits):
        return 'Give the test input as exactly two ASCII digits, like “09”. No test was run.'
    try:
        source=_MULTIPLY_RECIPE.read_text(encoding='ascii').strip()
        # The input runs in the same bounded VM as code pasted by the user.
        if digits is not None:
            got=run_program(source,digits.encode('ascii')).output
            if got!=str(int(digits[0])*int(digits[1])).encode('ascii'):
                return 'The program did not pass the offline sample check, so I won’t present it.'
    except (OSError,UnicodeError,BrainfuckError):
        return 'I couldn’t read or verify the offline multiplication recipe.'
    body=('Reads two ASCII digits, multiplies them, and prints their product as decimal text with no leading zero or newline. '
          'Missing or non-digit input produces no output; bytes after the first two are ignored.')
    if digits is not None:
        body+=f'\nOffline check: "{digits}" → "{got.decode("ascii")}".'
    return body+'\nUse Run Brainfuck; this is larger than the Compiler Lab’s 64-instruction limit.\n\n```brainfuck\n'+source+'\n```'

def propose(text):
    if len(text)>430 or '\n' in text or '\x60' in text:
        return None
    if multiply:=_multiply_decimal(text):
        return multiply
    t=text.casefold()
    if ADDER.fullmatch(text):
        return 'Do you want to add two raw bytes modulo 256, or add two ASCII digit characters and print decimal text?'
    if not EXPLICIT.fullmatch(text):
        if not (HEAD.match(text) and re.search(r'\b(?:add(?:s|ing)?|sum)\b',t) and not FORBID.search(text)):
            return None
        wants_text=bool(OUTPUT.search(text))
        if MULTIDIGIT.search(text):
            return 'The decimal recipe only accepts two single-digit characters, not multi-digit operands.'
        if re.search(r'\b(?:two|2) raw bytes?\b',text,re.I) and wants_text:
            return 'The digit recipe expects ASCII digit characters. The raw-byte tool can add modulo 256, but it emits a raw byte, not decimal text.'
        if not TWO.search(text):
            return None
        if SEP.search(text):
            return 'The decimal recipe reads the two characters directly, with no separator. It does not skip spaces or other separators.'
        limits=re.sub(r'\b(?:no (?:trailing )?newline|without (?:a )?(?:trailing )?newline)\b','',t)
        if re.search(r'\b(?:newline|error)\b',limits):
            return 'That output does not match the verified recipe: it prints no newline and emits nothing on invalid input, not an error message.'
        unnegated=re.sub(r'\b(?:not|rather than) (?:as )?(?:a |one )?raw byte\b','',t)
        wants_raw=bool(RAW.search(unnegated))
        if wants_raw and wants_text:
            return 'Do you want decimal text like “18” or a single raw byte with value 18? Those are different outputs.'
        if wants_raw:
            return None
        if not wants_text or not CHARACTERS.search(text):
            return 'Should the inputs be ASCII digit characters or raw byte values, and should the output be decimal text like “18” or a single raw byte?'
    sample=SAMPLE.search(text)
    if sample is None and SAMPLE_ASK.search(text):
        return 'Give the test input as exactly two ASCII digits, like “09”. No test was run.'
    digits=(sample[1] if sample[1] is not None else sample[2]) if sample else None
    if digits is not None and not re.fullmatch(r'[0-9]{2}',digits):
        return 'Give the test input as exactly two ASCII digits, like “09”. No test was run.'
    source=RECIPE.read_text(encoding='ascii').strip()
    lines=['Reads two ASCII digits, adds them, and prints decimal text with no leading zero or newline. Missing or non-digit input produces no output; bytes after the first two are ignored.']
    if digits is not None:
        got=run_program(source,digits.encode('ascii')).output.decode('ascii')
        expected=str(sum(map(int,digits)))
        if got!=expected:
            return 'The generated program did not pass the offline sample check, so I won’t present it.'
        lines.append(f'Offline check: "{digits}" → "{got}".')
    lines.append('Use Run Brainfuck to execute this program; it is larger than the Compiler Lab’s 64-instruction limit.')
    return '\n'.join(lines)+'\n\n\x60\x60\x60brainfuck\n'+source+'\n\x60\x60\x60'

# Fixed decimal recipe; the reproducible generator and exact verifier live in the QA archive.
THREE_SOURCE='>>>>>>>>>>+++[-<[-]<<<<<<<<<,------------------------------------------------>>>[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<>>[-]+<<[[-]>>[-]<<]>>[-<<<+<>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<->>[-]+<<[[-]>>[-]<<]>>[-<<<+<+>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<-->>[-]+<<[[-]>>[-]<<]>>[-<<<+<++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<--->>[-]+<<[[-]>>[-]<<]>>[-<<<+<+++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<---->>[-]+<<[[-]>>[-]<<]>>[-<<<+<++++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<----->>[-]+<<[[-]>>[-]<<]>>[-<<<+<+++++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<------>>[-]+<<[[-]>>[-]<<]>>[-<<<+<++++++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<------->>[-]+<<[[-]>>[-]<<]>>[-<<<+<+++++++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<-------->>[-]+<<[[-]>>[-]<<]>>[-<<<+<++++++++>>>>>>>>+<<<<]<<[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<--------->>[-]+<<[[-]>>[-]<<]>>[-<<<+<+++++++++>>>>>>>>+<<<<]<<[-]>[-]>>>>>[-<<<<<<+>+>>>>>]<<<<<[->>>>>+<<<<<]<>>[-]+<<[[-]>>[-]<<]>>[->>>>>[-]<<<<<]>>>>>]<<<<<<<[-]>[-]<<[->+>+<<]>>[-<<+>>]<--->>>[-]+<<<[[-]>>>[-]<<<]>>>[-<<<<<[->>>>>>+<<<<[-]>[-]>>>[-<<<<+>+>>>]<<<[->>>+<<<]<---------->>[-]+<<[[-]>>[-]<<]>>[->>[-]>+<<<]<<<<]>>>>>>>[++++++++++++++++++++++++++++++++++++++++++++++++.[-]]<++++++++++++++++++++++++++++++++++++++++++++++++.<]'
THREE_REQUEST=re.compile(r'^(?:compile brainfuck\s*:\s*(?:add|sum)|(?:write|compile|generate) +(?:a +)?brainfuck(?: +(?:program|code))? +to +add) +three +(?:single +)?ascii +digit(?:s| characters) +as +decimal +text(?:(?:[.!;]\s*|,\s*)test +(?:it +)?on +(?:"([0-9]{0,12})"|([0-9]{1,12})))?[.!?]?$',re.I)
THREE_FOLLOW=re.compile(r'^(?:can|could) you make the same program work with three ascii digits instead of two[.!?]?$',re.I)
OPERANDS_FOLLOW=re.compile(r'^make it handle three[- ]digit numbers(?:, not three single[- ]digit characters)?[.!?]?$',re.I)
class DecimalSession:
    def __init__(self,count):
        self.count=count

def three_chat(text,prior):
    if not isinstance(text,str) or '\n' in text or '\r' in text or len(text)>300:
        return None
    text=text.strip()
    if isinstance(prior,DecimalSession) and OPERANDS_FOLLOW.fullmatch(text):
        return 'That’s a different task. This recipe adds single ASCII digit characters, not whole three-digit operands. What should separate the numbers, and how many operands should it read?',prior
    matched=THREE_REQUEST.fullmatch(text)
    if not matched and not (isinstance(prior,DecimalSession) and prior.count==2 and THREE_FOLLOW.fullmatch(text)):
        if THREE_FOLLOW.fullmatch(text):
            return 'There isn’t an active two-digit decimal recipe in this chat. Ask “Compile Brainfuck: add three ASCII digits as decimal text” if you mean three single digits.',None
        return None
    sample=(matched[1] if matched[1] is not None else matched[2]) if matched else None
    if sample is not None and not re.fullmatch(r'[0-9]{3}',sample):
        return 'Test with exactly three ASCII digits, like “019”. I didn’t run a test.',prior
    body='Reads three single ASCII digits and prints their sum as decimal text. Invalid or missing digits produce no output; bytes after the first three are ignored.'
    if sample is not None:
        raw=run_program(THREE_SOURCE,sample.encode('ascii')).output
        if raw!=str(sum(map(int,sample))).encode('ascii'):
            return 'I couldn’t verify the sample output.',prior
        body+=f'\nOffline check: "{sample}" → "{raw.decode("ascii")}".'
    body+='\nUse Run Brainfuck for this recipe. It is larger than the 64-instruction Compiler Lab limit.'
    fence=chr(96)*3
    return body+'\n\n'+fence+'brainfuck\n'+THREE_SOURCE+'\n'+fence,DecimalSession(3)


WHOLE_OPERANDS_SOURCE='>>>>>>>>+>>>>>>>>>++++++[<<<<<<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<--->>>+<<<[[-]>>>[-]<<<]>>>[[-]>[-]<<<[-]<<[->>>>>+<<<+<<]>>[-<<+>>]>>>[[-]>,--------------------------------[[-]<<<<<<[-]>>>>>>]<]<]>[-]<<<[-]<<[->>>>>+<<<+<<]>>[-<<+>>]>>>[[-]>>>>>,------------------------------------------------>[-]++++++++++>[-]<<[->->+<<<<<<<<<<<[-]>[-]>>>>>>>>>[-<<<<<<<<<<+>+>>>>>>>>>]<<<<<<<<<[->>>>>>>>>+<<<<<<<<<]<>>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-]<<<<<<<<<<[-]>>>>>>>>>>>>[-]<<<<<<<<]>>>>>>]>>[-<<+>>]<<<<<<<]<<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<------>>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-<<<<<<<<<<<<<<<<<<+>>>>>>>>>>>>>>>>>>]<<<<<<]<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<----->>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-<<<<<<<<<<<<<<<<<+>>>>>>>>>>>>>>>>>]<<<<<<]<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<---->>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-<<<<<<<<<<<<<<<<+>>>>>>>>>>>>>>>>]<<<<<<]<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<--->>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-<<<<<<<<<<<<<<<+>>>>>>>>>>>>>>>]<<<<<<]<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<-->>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-<<<<<<<<<<<<<<+>>>>>>>>>>>>>>]<<<<<<]<<<[-]>[-]>>>>>>>[-<<<<<<<<+>+>>>>>>>]<<<<<<<[->>>>>>>+<<<<<<<]<->>>+<<<[[-]>>>[-]<<<]>>>[[-]>>>>>>[-<<<<<<<<<<<<<+>>>>>>>>>>>>>]<<<<<<]>>>>>-]<<<<[-]<<<[-]<<[->>>>>+<<<+<<]>>[-<<+>>]>>>[[-]<<<<<<<<[-<<<+>>>]>>[-<<<<<+>>>>>]>>[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<---------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<----------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<------------>>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<-------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<--------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<---------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<----------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<------------------>>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<[-]>[-]<<<<<<<<[->>>>>>>+>+<<<<<<<<]>>>>>>>>[-<<<<<<<<+>>>>>>>>]<------------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<---------->>>>>+>>>>>]<<<<<<<<[-<<<+>>>]>>>[-<<<<<<+>>>>>>]>>[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<---------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<----------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<------------>>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<-------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<--------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<---------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<----------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<------------------>>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<------------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<---------->>>>>>+>>>>>]<<<<<<<<<[-<<<+>>>]>>>>[-<<<<<<<+>>>>>>>]>>[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<---------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<----------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<------------>>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<-------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<--------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<---------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<----------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<------------------>>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<------------------->>>+<<<[[-]>>>[-]<<<]>>>[[-]<<<<<<<<<<<<---------->>>>>>>+>>>>>]<<<<<[-<+>]>>[-]>[-]<<<<[->>>+>+<<<<]>>>>[-<<<<+>>>>]<[[-]>>>>>>[-]+<<<<<<]>>>>>>>[-]<<<<<<[-]>>>>>[->+<<<<<<+>>>>>]<<<<<[->>>>>+<<<<<]>>>>>>[[-]<<<<<<<<<<++++++++++++++++++++++++++++++++++++++++++++++++.>>>>>>>>>>]<<<<<<<[-]>[-]<<<<<<<<<<[->>>>>>>>>+>+<<<<<<<<<<]>>>>>>>>>>[-<<<<<<<<<<+>>>>>>>>>>]<[[-]>>>>>>[-]+<<<<<<]>>>>>>>[-]<<<<<<[-]>>>>>[->+<<<<<<+>>>>>]<<<<<[->>>>>+<<<<<]>>>>>>[[-]<<<<<<<<<<<<<<<<++++++++++++++++++++++++++++++++++++++++++++++++.>>>>>>>>>>>>>>>>]<<<<<<<[-]>[-]<<<<<<<<<[->>>>>>>>+>+<<<<<<<<<]>>>>>>>>>[-<<<<<<<<<+>>>>>>>>>]<[[-]>>>>>>[-]+<<<<<<]>>>>>>>[-]<<<<<<[-]>>>>>[->+<<<<<<+>>>>>]<<<<<[->>>>>+<<<<<]>>>>>>[[-]<<<<<<<<<<<<<<<++++++++++++++++++++++++++++++++++++++++++++++++.>>>>>>>>>>>>>>>]<<<<<<<<<<<<<<++++++++++++++++++++++++++++++++++++++++++++++++.>>>>>>>>>>>]'

_WHOLE_OPERANDS=re.compile(
    r'^(?:compile brainfuck\s*:\s*|(?:write|compile|generate) +(?:a +)?brainfuck(?: +(?:program|code))? +to +)'
    r'add +(?:two|2) +three[- ]digit +decimal +(?:numbers|operands) +separated by +(?:one|a|1) +(?:ascii +)?space'
    r'(?:(?:[.;]\s*|,\s*)test +(?:it +)?on +["“]([^"”\r\n]{0,24})["”])?[.!?]?$', re.I)

def whole_decimal_chat(query):
    if type(query) is not str or len(query)>300 or '\n' in query or '\r' in query:
        return None
    text=query.strip()
    if not (m:=_WHOLE_OPERANDS.fullmatch(text)):
        return whole_decimal_format_help(text)
    sample=m[1]
    if sample is not None and not re.fullmatch(r"[0-9]{3} [0-9]{3}",sample):
        return "Give two groups of exactly three ASCII digits with one space, for example “999 001”. No test was run."
    body=("Reads two three-digit decimal operands separated by one ASCII space. "
          "Leading zeros in the input are allowed. Outputs the full decimal sum with no leading zero or newline. "
          "Invalid or incomplete required input produces no output; bytes after the seven required bytes are ignored.")
    if sample is not None:
        wanted=str(sum(map(int,sample.split()))).encode('ascii')
        try:
            got=run_program(WHOLE_OPERANDS_SOURCE,sample.encode('ascii')).output
        except (ValueError,ArithmeticError):
            return "I couldn’t verify the sample output, so I won’t present this program."
        if got!=wanted:
            return "I couldn’t verify the sample output, so I won’t present this program."
        body+=f'\nOffline check: "{sample}" → "{got.decode("ascii")}".'
    fence=chr(96)*3
    return body+'\nUse Run Brainfuck. This recipe exceeds the 64-instruction Compiler Lab limit.\n\n'+fence+'brainfuck\n'+WHOLE_OPERANDS_SOURCE+'\n'+fence


_WHOLE_FORMAT_CMD=re.compile(
    r'^(?:please +)?(?:(?:can|could) you +)?(?:write|compile|generate|create|make)'
    r'(?: +me)? +(?:a +)?brainfuck(?: +(?:program|code))?\b',re.I)
_WHOLE_FORMAT_GOAL=re.compile(
    r'\b(?:add(?:s|ing)?|sum(?:s|ming)?|addition of) +(?:two|2) +(?:three|3)[- ]digit'
    r'(?: +(?:ascii|decimal|integer)){0,2} +(?:number(?:s)?|operand(?:s)?|integer(?:s)?)\b',re.I)
_WHOLE_FORMAT_CONFLICT=re.compile(
    r'\b(?:subtract|multiply|divide|hexadecimal|signed|negative|variable width|malicious|exploit)\b',re.I)

def whole_decimal_format_help(text):
    if not (_WHOLE_FORMAT_CMD.match(text) and _WHOLE_FORMAT_GOAL.search(text)) or _WHOLE_FORMAT_CONFLICT.search(text):
        return None
    return ('The checked Brainfuck recipe reads exactly two three-digit ASCII operands separated by one space, '
            'for example 478 547. It does not assume a different separator or operand width. '
            'No sample was run. For that format, ask:\n'
            'Compile Brainfuck: add two three-digit decimal numbers separated by one ASCII space. Test on "478 547".')
