"""Turn coordinated clauses into separate evidence groups with original line provenance."""
from reader_features import focus,FUNCTION,AUX,ACTION,TIME
from writer_text import NUM
BOUNDARY=set('and plus alongside with but while whilst whereas also yet then ; & .'.split())
FILL=set('received chose given kept have made got carrying allocated issued chose ended up does also looks department owning wearing carries packed has had selected owns held there would was wore wearing left identify belonging belongs comes mark their did rather took holds owned gets right side went please tell when see use wearing'.split())
IGNORE=FUNCTION|AUX|TIME|ACTION|FILL
def clauses(groups):
    q=groups[-1]
    query={t.casefold() for t in q}
    expanded=[];origins=[]
    for i,ts in enumerate(groups[:-1],1):
        capital=lambda t: t[0].isupper() and t.casefold() not in IGNORE
        nums=sum(bool(NUM.match(t)) for t in ts)
        chunks=[[]]
        for t in ts:
            if t.casefold() in BOUNDARY and (nums>=2 or not nums):
                if chunks[-1]:chunks.append([])
            else:chunks[-1].append(t)
        chunks=[v for v in chunks if v]
        # A coordination must contain at least two possible answers. Preserve references
        # and decision clauses that carry no value.
        useful=lambda part:any(NUM.match(t) if nums else capital(t) for t in part)
        if len(chunks)<2 or not all(map(useful,chunks)) or len(expanded)+len(chunks)+len(groups)-i-1>8:
            chunks=[ts]
        owner=None
        for j,part in enumerate(chunks):
            if not nums:
                caps=[t for t in part if capital(t)]
                if len(caps)>1:
                    # Bind an omitted subject across a conjunction. A new subject overrides it.
                    owner=next((t for t in caps if t.casefold() in query),caps[0])
                elif j and owner and len(caps)==1 and caps[0]!=owner:
                    part=[owner]+part
                part=[t for t in part if t.casefold() not in FILL]
            expanded.append(part);origins.append(i)
    return focus(expanded+[q]),[0]+origins
