const fs=require('fs');const j=require(require('path').resolve('kb.json'));const {DATA,REP,KB}=j;
/* ---- regex -> phrase list ---- */
function expand(src){
  let s=src.replace(/\\b/g,'').replace(/\\\./g,'.').replace(/\\/g,'');
  if(/\.\{/.test(s)) return null;
  let i=0;
  function alt(){const out=[];let cur=seq();out.push(...cur);while(s[i]==='|'){i++;out.push(...seq());}return out;}
  function seq(){let res=[''];while(i<s.length&&s[i]!=='|'&&s[i]!==')'){let opts;
      if(s[i]==='('){i++;if(s.startsWith('?:',i))i+=2;opts=alt();i++;}
      else if(s[i]==='.'&&s[i+1]==='?'){i+=2;opts=['',' '];res=res.flatMap(r=>opts.map(o=>r+o));continue;}
      else{opts=[s[i]];i++;}
      if(s[i]==='?'){i++;opts=['',...opts];}
      res=res.flatMap(r=>opts.map(o=>r+o));}
    return res;}
  const r=alt();return [...new Set(r.map(x=>x.replace(/\s+/g,' ').trim().toLowerCase()).filter(Boolean))];
}
/* ---- clusters to merge (keep the longest body) ---- */
const clusters=[[34,95],[35,96],[36,97],[37,99],[39,104],[41,105],[42,102],[43,153],[44,152],[45,154],[49,157],[50,160],[51,161],[52,162],[54,163],[55,166],[57,144],[58,145],[60,149],[61,150],[62,138],[63,139],[68,128],[71,132],[27,77],[30,84],[7,85],[5,86,167],[26,221],[16,223],[90,210],[93,288],[0,0]].filter(c=>c.length>1&&c[0]!==c[1]);
const group=new Map();KB.forEach((e,i)=>group.set(i,i));
clusters.forEach(c=>c.forEach(x=>group.set(x,c[0])));
// also exact-title dupes
const byTitle=new Map();KB.forEach((e,i)=>{const t=e.t.toLowerCase();if(byTitle.has(t))group.set(i,group.get(byTitle.get(t)));else byTitle.set(t,i)});
const members=new Map();KB.forEach((e,i)=>{const g=group.get(i);if(!members.has(g))members.set(g,[]);members.get(g).push(i)});

const TITLE={"Standard deviation and normal distribution":"Standard deviation and variance"};
const PATCH={
 "Algorithms and Big O":{ph:"big o|big o notation|time complexity|algorithm complexity"},
 "Cooking: the Maillard reaction":{ph:"maillard|maillard reaction|browning food|searing"},
 "Coffee roasting and the Maillard reaction":{ph:"roasting coffee|coffee roast|roast level|coffee roasting"},
 "Learning and spaced repetition":{ph:"study for exams|study tips|how to study|studying|exam revision|memorize|memorise|flashcards"},
 "Personal finance: budgeting":{ph:"make a budget|budgeting|household budget|monthly budget|50 30 20"},
 "The TTC":{ph:"ttc|toronto transit|subway|streetcar"},
 "Work, energy and power":{ph:"work energy theorem|work and energy|kinetic energy|potential energy|conservation of energy|what is power in physics"},
 "Neural networks and AI":{ph:"neural network|neural networks|what is a neural network"},
 "Neural network training":{ph:"train a neural network|training a neural network|backpropagation|gradient descent|neural network training"}
};
/* ---- category ---- */
function cat(t,k){const s=(t+' '+k).toLowerCase();
 const T=t.toLowerCase();
 if(/canad|toronto|ttc|cn tower|maple|alberta|edmonton|treat|indigenous|parliament|charter|confederation|provinc/.test(s)&&!/hip-hop|jazz|music/.test(T)&&!/dollar/.test(T)) return 'can';
 if(/hip-hop|jazz|toronto music/.test(T)) return 'arts';
 if(/photograph|colour theory|film editing|music|audio|literary|rhetoric|architecture|acoustics|jazz|hip-hop|design of bridges/.test(T)) return 'arts';
 if(/histor|war|revolution|renaissance|enlightenment|greece|roman|democracy|rule of law|united nations/.test(T)) return 'hist';
 if(/calculus|algebra|trigonom|logarithm|prime|pythag|percent|probab|statist|standard dev|normal dist|bayes|linear algebra|complex num|differential|optimization|correlation|game theory|decision-making|risk and unc/.test(T)) return 'math';
 if(/computer|program|data struct|algorithm|cpu|ram |linux|internet|cyber|artificial|machine learning|neural|large language|transformer|databas|git |http|network|crypto|password|gps|stack|hash|sorting|binary|recursion|object|functional|search engine|open-source|privacy|software|api|cloud|compression|memory hierarchy|parallel|accessib|user interface|testing|robot|3d print|cad |cnc|control systems|semiconduct|transistor|engineering|manufactur|supply chain|battery|motor|grid|renewable|materials|stress, strain|pump|safety factor|urban|transit|bridge/.test(s)&&!/ski|coffee/.test(T)) return 'tech';
 if(/sleep|memory works|learning|budget|finance|compound|inflation|credit|stocks|mortgage|supply and demand|insurance|auction|economics|trade|dollar|project|insurance|nutrition|food|cooking|coffee|espresso|ski|first aid|health|taste|emulsion|water chemistry|evaluate sources|critical thinking|ethics|philosophy|read a research|scientific method|scientific meaning|law and contracts|fermentation/.test(T)) return 'life';
 return 'sci';}
const out={sci:[],tech:[],math:[],hist:[],can:[],life:[],arts:[]};
let n=0;
for(const [g,ids] of members){
  const es=ids.map(i=>KB[i]);const best=es.reduce((a,b)=>b.a.length>a.a.length?b:a);
  const kw=[...new Set(es.flatMap(e=>e.k.split(/\s+/)))].join(' ');
  const BAN=new Set(['work','power','energy','frequency','amplitude','algorithm','programming']);
  let ph=[...new Set(es.flatMap(e=>e.r?(expand(e.r)||[]):[]))].filter(p=>!BAN.has(p));
  let title=KB[g].t===best.t?best.t:KB[g].t; if(TITLE[title])title=TITLE[title];
  const c=cat(title,kw); const pt=PATCH[title]; if(pt&&pt.ph)ph=[...new Set([...ph,...pt.ph.split('|')])];
  let s='@topic '+title+'\n@kw '+kw+'\n';
  if(ph.length)s+='@ph '+ph.join('|')+'\n';
  s+=best.a.replace(/\n/g,' ')+'\n\n';out[c].push(s);n++;
}
for(const c in out)fs.writeFileSync('pack/topics_'+c+'.txt','# '+c+' topics (converted from the web version)\n\n'+out[c].join(''));
console.log('topics',n,Object.fromEntries(Object.entries(out).map(([k,v])=>[k,v.length])));
/* ---- intents ---- */
let it='# Intents: example phrasings train the net; @say lines are Reggie\'s replies (already in voice)\n\n';
const moods={insult:'sad',advice:'sad'};
const extra={greet:["yo whats good","sup fam","wagwan bruv","hey reggie how are you","hiya","good afternoon","morning","evening fam","hello reggie","hey fam","whats good","yo reggie","heya","greetings","hi there"],
 howru:["how are you today","hows it going reggie","how you doing","whats up with you","you doing ok","how is everything"],
 thanks:["thx","ty","thanks fam","appreciate you","thanks bruv","thank you reggie"],
 weather:["will it snow tomorrow","is it going to rain tomorrow","what is the weather like today","how cold is it","is it going to be hot this weekend","do i need a jacket","is it windy","will it be sunny tomorrow","is it snowing","how is the weather in toronto"],
 bye:["later","peace","cya","bye fam","goodnight","im out","laters"]};
for(const k of Object.keys(DATA)){
  const ex=[...new Set([...DATA[k],...(extra[k]||[])])].filter(x=>!(k==='city'&&x==='best neighbourhood in toronto'));
  it+='@intent '+k+'\n@mood '+(moods[k]||'happy')+'\n@ex '+ex.join(' | ')+'\n';
  REP[k].forEach(r=>it+='@say '+r+'\n');it+='\n';
}
it+='@intent unsure\n@mood neutral\n';REP.unsure.forEach(r=>it+='@say '+r+'\n');
it+='\n@intent sos\n@mood sad\n';REP.sos.forEach(r=>it+='@say '+r+'\n');
fs.writeFileSync('pack/intents.txt',it);
