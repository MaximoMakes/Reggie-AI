"""Tokenizer shared by the training and inference engines."""
import re
PATTERN=r"[+\-]?\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]|_"
WORDS=['<pad>','<start>','<end>','<word>','<number>','<line>','<ask>','recorded','Unknown','.']
LEX=WORDS+[':','is','entry','at','from','the','for','took','sample','reading','a','filed','current','?','by','to','what','did','report','value','which','was','log','in','has','me','give','please','show','with']
SPEC=dict(lex=LEX,generated=WORDS,pattern=PATTERN,version=3)
VERBS=['approved','rejected','accepted','declined','authorized','denied','confirmed','refused']
REVISED=dict(SPEC,version=4,lex=LEX+VERBS)
CUES=['not','never','prior','before','initial','original','earliest','first','final','latest','updated']
TIME=dict(REVISED,version=5,lex=REVISED['lex']+CUES)
NUM=re.compile(r'^[+\-]?\d')
UNIT_WORD=r"[^\W\d_]+(?:[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+|\^[+\-]?[0-9]+)?"
COMPOUND=r"[+\-]?\d+(?:\.\d+)?|°?"+UNIT_WORD+r"(?:[·/*]"+UNIT_WORD+r")*|[^\w\s]|_"
def tokens(s,compound=False):return re.findall(COMPOUND if compound else PATTERN,s)
def pieces(s,compound,phrases):
    raw=tokens(s,compound)
    if not phrases:return raw
    # Preserve adjacent title-case words as a single copy position.
    # No dictionary of names, expected people or verdict polarities.
    common={'The','That','This','In','For','By','From','Tell','Please','What','Who','Did','At','Which','Show','Find','Give','Where','Can','Entry','Under','On','To','How','Ask','Has','Does','Is','Of','With','Reading','Review','Result','A','An'}
    def title(t):return t.isalpha() and t.istitle() and len(t)>1 and t not in common
    out=[];i=0
    while i<len(raw):
        if title(raw[i]) and i+1<len(raw) and title(raw[i+1]):
            out.append(raw[i]+' '+raw[i+1]);i+=2
        else:out.append(raw[i]);i+=1
    return out

def unpack(words):
    return re.sub(r' ([.,!?])',r'\1',' '.join(words))
