"""Local source diagnostics before a release. Results contain locations, never document text."""
from collections import Counter,defaultdict
import json,re
import core as c,intake

def scan(cfg):
    c.check(cfg['kind'] in ('pairs','prose'),'Choose answers or language practice')
    limit=int(cfg.get('length',256))
    c.check(32<=limit<=1024,'Check the context limit')
    stats=Counter();counts=Counter();kinds=Counter();locations={};problems=[];labels=Counter()
    positions=Counter();seen={};families={};chunks={};pair_count=Counter()
    reservations=c.read(c.DATA/'splits.json') if (c.DATA/'splits.json').exists() else {}
    def issue(level,kind,detail):
        stats[level]+=1;kinds[kind]+=1
        item=dict(level=level,kind=kind,location=loc,detail=detail)
        if len(problems)<120:problems.append(item)
        elif level=='blocked':
            for j in range(len(problems)-1,-1,-1):
                if problems[j]['level']!='blocked':
                    problems[j]=item;break
    for name,b in intake.sources(cfg):
        loc=name
        try:
            text,warnings=intake.describe(b,name,cfg.get('mapping'))
        except Exception:
            issue('blocked','format','Cannot decode this file. Check the format, size and column mapping.');continue
        if cfg.get('sensitive') or intake.secret.search(text):
            issue('excluded','private','Possible private data. Remove it locally before importing.');continue
        for w in warnings:issue('review','extraction',w)
        prose=cfg['kind']=='prose'
        origin_digest=intake.sha(b)
        rows=re.split(r'\r?\n[ \t]*\r?\n',text) if prose else text.splitlines()
        for i,line in enumerate(rows,1):
            if not line.strip():continue
            stats['rows']+=1
            c.check(stats['rows']<=50000,'Split the batch at 50,000 rows')
            loc=name+' / '+('paragraph ' if prose else 'record ')+str(i)
            try:
                obj=dict(prompt=line,group=origin_digest) if prose else json.loads(line)
                if not isinstance(obj,dict):raise ValueError()
                prompt,answer=intake.render(obj)
                if not isinstance(prompt,str) or not prompt.strip() or (not prose and (not isinstance(answer,str) or not answer.strip())):raise ValueError()
            except json.JSONDecodeError as e:
                issue('blocked','syntax','Invalid JSON at column '+str(e.colno)+'. Supply one object per line.');continue
            except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                issue('blocked','schema','Check the answer, evidence indices and alternating conversation roles.');continue
            split=obj.get('split',cfg.get('split','train'))
            if split not in ('train','feedback','dev','test'):
                issue('blocked','split','Use train, dev, feedback or test.');continue
            counts[split]+=1
            if split=='test':
                issue('blocked','held out','Move this row to a separate held-out file.');continue
            key=intake.norm(prompt);group=obj.get('family_id') or obj.get('group') or obj.get('source_id');pair=obj.get('pair')
            if key in seen:
                a,s,l=seen[key]
                if split!=s:issue('blocked','split leak','Also appears at '+l)
                elif a!=answer:issue('blocked','inconsistent answers','Same prompt as '+l+' with a different answer.')
                else:issue('excluded','duplicate','Identical normalized prompt at '+l)
                continue
            seen[key]=(answer,split,loc)
            crossed=False
            for tag,item in [('prompt',key),('family',group),('pair',pair)]:
                if not item:continue
                h=intake.stable([tag,str(item)])
                old=reservations.get(h)
                if old and old!=split:
                    issue('blocked','reserved',tag.capitalize()+' already reserved for '+old+'.');crossed=True;break
                if h in families and families[h][0]!=split:
                    issue('blocked','family leak','Crosses a split at '+families[h][1]);crossed=True;break
                families[h]=(split,loc)
            if crossed:continue
            words=key.split()
            for k in range(0,len(words)-11,4):
                phrase=intake.stable(words[k:k+12])
                s,l=chunks.setdefault(phrase,(split,loc))
                if s!=split:
                    issue('review','overlap','A 12-word passage is shared with '+l);break
            if prose:
                n=len(c.TOK.encode(prompt))-1
                if split=='train':
                    stats['eligible']+=1;stats['windows']+=(n+limit-2)//(limit-1);stats['scored']+=n
                continue
            if obj.get('review') not in intake.REVIEWS:
                issue('excluded','pending','An independent review is still needed.');continue
            try:row=intake.pair_record(i,prompt,answer,str(group),split,limit=limit)
            except ValueError:
                issue('blocked','boundary','Token boundary mismatch. Check whitespace next to the answer.');continue
            if not row:
                issue('excluded','oversize','Raise the context or shorten the example.');continue
            if pair:pair_count[str(pair)]+=1
            if 'evidence' in obj and obj.get('answerable',True) and not obj.get('support_lines'):
                issue('review','citation','No supporting line was specified.')
            if split=='train':
                stats['eligible']+=1;stats['windows']+=1;stats['scored']+=len(row['ids'])-row['start']
                labels[answer]+=1
                if obj.get('support_lines') and len(obj.get('evidence',[]))>1:
                    n=len(obj['evidence']);pos=obj['support_lines'][0]
                    positions['first' if pos==1 else 'last' if pos==n else 'middle']+=1
    loc='Batch'
    if not stats['eligible']:issue('blocked','empty','No eligible training records.')
    if sum(labels.values())>=6 and max(labels.values())/sum(labels.values())>=.6:
        issue('review','answer bias','A constant answer would score at least 60% on the training rows.')
    if sum(positions.values())>=6 and max(positions.values())/sum(positions.values())>=.8:
        issue('review','position bias','At least 80% of primary citations use the same position. Vary evidence order.')
    if any(n!=2 for n in pair_count.values()):
        issue('review','pair size','At least one pair ID has fewer or more than two eligible sides.')
    if len(problems)>=120:problems.sort(key=lambda x:x['level']!='blocked')
    return dict(stats=stats,issues=problems,counts=counts,kinds=kinds,positions=positions,
        constant=max(labels.values(),default=0),distinct=len(labels),can_train=stats['blocked']==0)
