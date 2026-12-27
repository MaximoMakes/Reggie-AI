"""Optional input reduction for short factual records. All copied strings come from the input."""
import collections
import writer_text as w
from reader_data import HISTORY,LATEST,DECISIONS
ACTION={v for pair in DECISIONS for v in pair}|{'not','never','pending','undecided','unresolved'}
TIME=set(HISTORY+LATEST)
FUNCTION=set('a an the to it from according of by at at on in as were an is be had for this what who whose does which but given need i with we give me told has ask can please show result check reading reported amount original and entry how value about file listed find only my stamp or was made there did under what their here code stands wrote reports appears when where where record recorded went up form over after before field assigned stands named had then number was over changed updated logged get you your that out one taken the term word means signifies yesterday noon review next initial latest current give put come corrected marks marked submitted figure signed changes came office means ticket speaker meter status measurement s'.split())
def reduce(groups):
    notes=groups[:-1];question=groups[-1]
    def normalized(ts):return {t.casefold() for t in ts if t[0].isalpha()}
    query=normalized(question)-(FUNCTION-{'code'})-TIME
    has_value=[any(w.NUM.match(t) for t in ts) for ts in notes]
    numeric=any(has_value)
    # Identify possible terms repeated in a nonnumeric note and a reading.
    vocab=[normalized(ts)-FUNCTION-ACTION-TIME for ts in notes]
    links=(set().union(*(s for s,num in zip(vocab,has_value) if num)) &
           set().union(*(s for s,num in zip(vocab,has_value) if not num))) - query
    output=[]
    for ts,has in zip(notes,has_value):
        names=[];values=[];markers=[];other=[]
        for i,t in enumerate(ts):
            word=t.casefold()
            if numeric and i>0 and w.NUM.match(ts[i-1]):continue
            if numeric and w.NUM.match(t):
                values.extend(ts[i:i+2]);continue
            if numeric and word in ACTION:markers.append(word);continue
            if (word in FUNCTION and (numeric or word!='code')) or word in TIME or not t[0].isalpha():continue
            if word in query and t[0].isupper():names.append(t)
            elif numeric:
                if word in links:other.append(word)
                elif t[0].isupper() and has:names.append(t)
            elif word in query:markers.append(word)
            elif t[0].isupper():values.append(t)
            else:other.append(t)
        if numeric:
            output.append(names+markers+other+values)
        else:
            output.append(names+markers+values+other)
    # Time terms originate only in the question. The network learns how to use them.
    cues=[t.casefold() for t in question if t.casefold() in TIME] if numeric else []
    output.append([t for t in question if t.casefold() in query]+cues)
    return output


# A second, stricter reduction. Treat subjects as question-bound and leave polarity to the model.
AUX=set('they he she it we them him her us our theirs their my his its your you herself himself itself somebody anyone someone another this office gave any some also these those each but with seems given has have had may might can should must toward along into after is being an and will be as only all just so through out and any were been may would am are do does yes sure look looking read review under by slip'.split())
def focus(groups):
    notes,q=groups[:-1],groups[-1]
    numeric=any(w.NUM.match(t) for line in notes for t in line)
    stop=(FUNCTION|AUX|TIME|ACTION)-{'code'}
    relevant={t.casefold() for t in q if t[0].isalpha() and t.casefold() not in stop}
    # Repeated terms link arbitrary local vocabulary to a definition in a separate note.
    concept=set()
    for line in notes:
        if any(t.casefold() in ACTION for t in line) and not any(w.NUM.match(t) for t in line):
            concept.update(t.casefold() for t in line if t[0].isalpha() and t.casefold() not in stop)
    keep=set();out=[]
    for line in notes:
        names=[];tokens=[];actions=[];terms=[];fields=[];other=[]
        slot=-1
        for i,t in enumerate(line):
            v=t.casefold()
            if numeric and slot==i:continue
            if numeric and w.NUM.match(t):
                tokens+=line[i:i+2];slot=i+1;continue
            if numeric and v in ACTION:actions.append(v);continue
            if not t[0].isalpha() or v in stop:continue
            if v in relevant and t[0].isupper():names.append(t);keep.add(v)
            elif numeric:
                if v in concept:terms.append(v)
            elif v in relevant:fields.append(t);keep.add(v)
            elif t[0].isupper():tokens.append(t)
            else:other.append(t)
        if numeric:
            out.append(names+actions+terms+tokens)
        else:
            out.append(names+fields+tokens+other)
    active=[t for t in q if t.casefold() in keep]
    extra=[t.casefold() for t in q if t.casefold() in TIME] if numeric else []
    out.append(active+extra)
    return out

