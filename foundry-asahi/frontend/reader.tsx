import React,{useState,useEffect} from 'react'
import {Check,ArrowUpRight,Activity,GitCompareArrows,X,Minus} from 'lucide-react'
import {api} from './ui'

export const place=['Find a place','Separate a station from a team',"Juno's station is Pine Lake.\nNova's station is Bay Ridge.\nJuno's team is Ruby.","What is Juno's station?"]
export const glossary=['Define a term','Tell Reggie what a new word means','Mika recorded 17.40 kg.\nThe change to 26.90 kg for Mika was zuno.\nZuno means accepted.','What is the current reading for Mika?']

export function sourceOf(rows:any[]){
 for(let i=rows.length-1;i>=0;i--){
  const m=rows[i]
  if(m.role!=='user')continue
  const parts=[m.notes,m.content].filter(Boolean).join('\n').split(/\r?\n/).map(s=>s.trim()).filter(Boolean)
  if(parts.length>1)return parts.slice(0,-1)
 }
 return []
}
export function Copied({lines,source}:any){
 if(!lines?.length)return null
 return <details className="r-copy"><summary>Copied from {lines.length===1?'line':'lines'} {lines.join(', ')}</summary>
 {lines.map(i=><div key={i}><b>{i}</b><span>{source[i-1]||'Source unavailable'}</span></div>)}
 <small>These lines supplied words in the reply. Check the meaning against all the notes.</small></details>
}

export function Compare({models,model,notes,question,rows}:any){
 const included=models.filter(x=>x.source==='included')
 const last=rows.filter(x=>x.role==='user').slice(-1)[0]
 const parent=included.some(x=>x.id===model)?model:'reader-631'
 const [left,L]=useState(parent),[right,R]=useState(parent==='reader-7'?'reader-631':'reader-7')
 const [n,N]=useState(notes||sourceOf(rows).join('\n')||place[2]),[q,Q]=useState(question||last?.content?.trim()?.split('\n').pop()||place[3])
 const [output,set]=useState<any[]>([]),[busy,wait]=useState(false),[error,fail]=useState('')
 function clear(){fail('');set([])}
 async function run(){
  clear();wait(true)
  try{set(await api('chat_compare',{left,right,notes:n,question:q}))}catch(e){fail(e.message)}finally{wait(false)}
 }
 return <><p>Give two included writers the same notes. This check stays out of your chat history and training data.</p>
 <fieldset disabled={busy} className="r-fields"><div className="r-duo">{[left,right].map((v,i)=><label key={i}>Writer {i?'B':'A'}
 <select value={v} onChange={e=>{clear();(i?R:L)(e.target.value)}}>{included.map(w=><option key={w.id} value={w.id}>{w.name}</option>)}</select></label>)}</div>
 <label>Comparison notes<textarea rows={4} value={n} maxLength={16000} onChange={e=>{clear();N(e.target.value)}}/></label>
 <label>Comparison question<input value={q} maxLength={2048} onChange={e=>{clear();Q(e.target.value)}}/></label></fieldset>
 <button className="s-solid" disabled={busy||!n.trim()||!q.trim()||left===right} onClick={run}><GitCompareArrows/>{busy?'Reading notes…':'Compare replies'}</button>
 {left===right&&<p>Choose two different writers.</p>}{error&&<div className="s-alert" role="alert">{error}</div>}
 <div className="r-duo" aria-live="polite">{output.map(o=><article key={o.id} className="r-reply">
 <small>{included.find(w=>w.id===o.id)?.name} · {o.stop}</small><strong>{o.reply||'Empty reply'}</strong>
 <Copied source={n.split(/\r?\n/).map(s=>s.trim()).filter(Boolean)} lines={o.copied_lines}/></article>)}</div></>
}

export function Health(){
 const [result,set]=useState<any>(),[running,start]=useState(''),[error,fail]=useState('')
 async function run(full:boolean){
  start(full?'Checking project files…':'Running local checks…');fail('');set(undefined)
  try{set(await api('chat_health',{full}))}catch(e){fail(e.message)}finally{start('')}
 }
 return <><p>Check the app, database, tokenizer, weights and a signed reading. The full check also reads the corpus and run files. Run it when training is idle.</p>
 <div className="r-actions"><button className="s-solid" disabled={!!running} onClick={()=>run(false)}><Activity/>Quick check</button>
 <button className="s-link" disabled={!!running} onClick={()=>run(true)}>Full check</button></div>
 <div aria-live="polite">{running&&<p>{running}</p>}{error&&<p className="s-alert">{error}</p>}
 {result&&<><h3>{result.rows.filter(r=>r.state==='passed').length} of {result.rows.length} passed · {result.seconds}s</h3>
 {result.rows.map(r=><div key={r.name} className={'r-test '+r.state}>{r.state==='passed'?<Check/>:r.state==='failed'?<X/>:<Minus/>}
 <div><b>{r.name}</b> · {r.state}<small>{r.detail}</small></div></div>)}</>}</div></>
}

export function ReaderReport({choose}:any){
 const [r,set]=useState<any>(),[error,fail]=useState(''),[novel,filter]=useState(false)
 useEffect(()=>{api('chat_reader_results').then(set).catch(e=>fail(e.message))},[])
 if(!r)return <p>{error||'Reading the Reader report…'}</p>
 const rows=[['field','After selection'],['fresh','Rephrased'],['manual','Hand-written'],['transfer','Mixed wording'],['explained','With definitions'],['new','Time questions'],['revisions','Revisions']]
 return <section className="r-scores"><div className="s-kicker">FOUNDRY 1.1 / 24 RUNS</div><h3>Can Reggie use a definition?</h3>
 <p>Each pair needs two exact replies. We compared the previous default with Reader 631. We wrote the first set after choosing the model. The other sets informed development.</p>
 <label className="s-check"><input type="checkbox" checked={novel} onChange={e=>filter(e.target.checked)}/>Only pairs with two inputs unseen after Reader preprocessing</label>
 <table><thead><tr><th>Public pairs</th><th>Sequence 632</th><th>Reader 631</th></tr></thead><tbody>
 {rows.map(([k,name])=><tr key={k}><td>{name}</td>{['sequence-632','linked-631'].map(id=>{
  const v=novel?r.novel[k]?.scores[id]:r.results[id][k]
  return <td key={id}>{v?.total?v.pairs+'/'+v.total:'—'}</td>
 })}</tr>)}</tbody></table>
 <FieldExamples samples={r.samples.filter(s=>!novel||s.novel)} key={String(novel)}/>
 <p>Both models missed all eight unfamiliar verb pairs without definitions. Reggie still makes mistakes on everyday wording. Some generated prompts reduce to familiar patterns. The filter removes those pairs and can leave very small samples.</p>
 <button className="s-link" onClick={()=>choose('reader-631')}>Use Reader 631 in chat<ArrowUpRight/></button></section>
}

function FieldExamples({samples}:any){
 const [idx,pick]=useState(Math.max(0,samples.findIndex(s=>s.new!==s.target)))
 const x=samples[idx]
 if(!x)return null
 return <details className="r-example"><summary>Inspect the post-selection replies</summary>
 <label>Question <select value={idx} onChange={e=>pick(Number(e.target.value))}>
 {samples.map((s,i)=><option key={i} value={i}>{s.new===s.target?'✓':'×'} {i+1}. {s.question}</option>)}</select></label>
 <div className="s-text">{x.notes.join('\n')}</div>
 <p><b>{x.question}</b></p>
 <dl>{[['Expected',x.target],['Sequence 632',x.old],['Reader 631',x.new]].map(([k,v])=><div key={k}><dt>{k}</dt><dd className={v!==x.target?'r-miss':''}>{v||'Empty reply'}</dd></div>)}</dl>
 <small>These public questions are reserved for evaluation. The copy trace points to words, even if Reggie picked the wrong fact.</small></details>
}
