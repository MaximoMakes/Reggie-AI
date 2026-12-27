"""Lightweight features shared between Reader training and the CPU runner."""
import collections
import core as c,writer_text as w
from reader_data import DECISIONS,HISTORY,LATEST,FIELDS
VOCAB=list(dict.fromkeys(w.LEX+HISTORY+LATEST+[v for pair in DECISIONS for v in pair]+
    'not never pending undecided unresolved means is word here code for updated change asked requested proposed revision correction new was after from amount result replacement signed reading recorded changed has which did submitted measurement . , ? ! ='.split()))
IDS={t:i for i,t in enumerate(VOCAB)}
SPEC=dict(version=6,lex=VOCAB,generated=w.WORDS,pattern=w.COMPOUND,unit='word',features=14)
V7=dict(SPEC,version=7,clauses=1)
SIZE=10
G=len(w.WORDS)
def split(s):
    return w.pieces(s,True,True)
def token_id(t):return IDS.get(t.casefold(),4 if w.NUM.match(t) else 3)
def encode(row,train=False,compact=False):
    lines=row['evidence'];q=row['question']
    c.check(isinstance(lines,list) and 1<=len(lines)<=8 and all(isinstance(x,str) and x.strip() for x in lines),'Use 1 to 8 short note lines.')
    c.check(isinstance(q,str) and q.strip() and sum(map(len,lines))+len(q)<=2048,'Shorten the question or notes.')
    groups=[split(l) for l in lines]+[split(q)]
    c.check(sum(map(len,groups))+len(groups)<=160,'At most 160 input tokens.')
    origin=list(range(len(groups)))
    uncovered=False
    if compact in ('clauses','subject'):
        from clauses import clauses
        if compact=='subject':
            from clauses import IGNORE
            asked={v.casefold() for v in groups[-1] if v[0].isupper() and v.casefold() not in IGNORE}
            present={v.casefold() for ts in groups[:-1] for v in ts}
            uncovered=bool(asked) and asked.isdisjoint(present)
        groups,origin=clauses(groups)
        lines=groups[:-1]
    elif compact:
        from reader_features import reduce,focus
        groups=focus(groups) if compact=='focus' else reduce(groups)
    qset={t.casefold() for t in groups[-1] if t[0].isalpha()}
    occurrences=collections.defaultdict(list)
    for i,ts in enumerate(groups[:-1],1):
        for v in {t.casefold() for t in ts if t[0].isalpha()}:occurrences[v].append(i)
    shared=[{t.casefold() for t in ts if t.casefold() in qset and t[0].isupper() and token_id(t)==3} for ts in groups[:-1]]+[set()]
    count=sum(map(bool,shared))
    words=[];numbers=[];features=[];ids=[];links=[]
    for k,ts in enumerate(groups):
        ask=k==len(lines)
        for j,t in enumerate(['<ask>' if ask else '<line>',*ts]):
            idx=token_id(t);lower=t.casefold()
            loc=0 if ask else k+1
            refs=occurrences.get(lower,[])
            name=lower in shared[k]
            direct=lower in qset
            capital=t[0].isupper()
            prev=token_id(ts[j-2]) if j>=2 else -1
            unknown=idx==3 and t[0].isalpha()
            features.append([not ask,capital,idx==4,prev==4,name,bool(shared[k]),count==0,count==1,count>1,
                           direct and unknown,direct and not capital and unknown,len(refs)>1,prev==4 and capital,uncovered if ask and j==0 else unknown])
            links.append([float(i in refs and i!=loc and unknown and not direct) for i in range(SIZE)])
            ids.append(idx);numbers.append(loc);words.append(t)
    labels=[];prev=[1]
    if train:
        target=split(row['target'])+['<end>']
        prev+=[token_id(t) for t in target[:-1]]
        for t in target:
            options=[k for k,v in enumerate(w.WORDS+words) if v==t and (k<G or numbers[k-G]>0)]
            c.check(options,'Target must be writable from its notes. Missing token '+t)
            labels.append(options)
    return dict(origin=origin,words=words,ids=ids,lines=numbers,features=features,links=links,prev=prev,labels=labels)

