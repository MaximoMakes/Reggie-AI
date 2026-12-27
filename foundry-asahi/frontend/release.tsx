import React,{useEffect,useState} from 'react'
import {Check,Box,HardDrive,ArrowUpRight} from 'lucide-react'
import {api} from './ui'

const size=(bytes:number)=>bytes>=1e9?(bytes/1e9).toFixed(1)+' GB':bytes>=1e6?(bytes/1e6).toFixed(1)+' MB':Math.round(bytes/1000)+' KB'
export const twoFacts=['Separate two facts','Ask about the badge or the pass','Kiran has the Green badge and the Copper pass.\nAster has a Grey pass.','Which pass belongs to Kiran?']
export function Storage({models,current,saved,waiting,lock}:any){
 const candidates=models.filter(m=>m.kind==='FG3')
 const [model,select]=useState(candidates.some(x=>x.id===current)?current:candidates[0]?.id||'')
 const [mode,quality]=useState('q8g32'),[plan,preview]=useState<any>(),[copy,result]=useState<any>(),[error,fail]=useState('')
 function reset(){preview(undefined);result(undefined);fail('')}
 async function submit(){
  const commit=!!plan
  lock(true);fail('')
  try{
    const reply=await api(commit?'chat_pack':'chat_size',{model,mode,confirm:commit,sha256:plan?.sha256})
    if(commit){result(reply);await saved()}else preview(reply)
  }catch(e){fail(e.message);preview(undefined)}finally{lock(false)}
 }
 return <>
 <div className="s-kicker">ON THIS COMPUTER / 1.5 ASAHI</div>
 <h3>Make a smaller FG3 copy</h3>
 <p>Keep the original for training. A compressed copy uses less disk space, but its answers can change and it may run slower.</p>
 {candidates.length?<><fieldset disabled={waiting} className="r-fields">
 <label>Source checkpoint<select value={model} onChange={e=>{reset();select(e.target.value)}}>{candidates.map(x=><option key={x.id} value={x.id}>{x.name} · {x.source}</option>)}</select></label>
 <div className="r-duo">{[['q8g32','Q8','More precision'],['q4g32','Q4','Smaller file']].map(([k,v,desc])=><button key={k} className="r-quality" aria-pressed={k===mode} onClick={()=>{reset();quality(k)}}><b>{v}</b>{k===mode&&<Check/>}<small>{desc}</small></button>)}</div></fieldset>
 {plan&&<section className="r-space">
 {[[plan.original,'Original'],[copy?.actual||plan.estimated,copy?'Verified copy':'Estimated copy']].map(([n,name])=><div key={name}><span>{name}<b>{size(n)}</b></span><div><i style={{width:Math.min(100,n/plan.original*100)+'%'}}/></div></div>)}
 <small>{size(plan.free)} free at preview · {size(plan.required)} needed during conversion</small></section>}
 {!copy?<button className="s-solid" disabled={waiting||plan?.free<plan?.required} onClick={submit}><HardDrive/>{waiting?(plan?'Making and checking copy…':'Inspecting model…'):plan?'Confirm and create copy':'Preview size'}</button>:
 <><p className="r-verified"><Check/>Verified {copy.projections} projections. The new file is {Math.round(100*copy.saved/copy.original)}% smaller.</p>
 <button className="s-solid" onClick={()=>saved(copy.id)}>Use this copy in chat <ArrowUpRight/></button></>}
 {error&&<p role="alert" className="s-alert">{error}</p>}
 <p>The file stays in this project. Creating a copy does not change the training parent. Only original, uncompressed FG3 models are eligible.</p></>:<p>Connect an FG3 checkpoint in Runner settings or Training Studio to preview its size.</p>}
 <h3>Included readers</h3>
 {models.filter(x=>x.reader&&x.source==='included').sort((a,b)=>a.id==='reader-7'?-1:b.id==='reader-7'?1:a.id.localeCompare(b.id)).map(x=><button className="s-link" key={x.id} disabled={waiting} onClick={()=>saved(x.id)}><Box/>{x.name}<span>{size(x.bytes)}</span><ArrowUpRight/></button>)}
 </>
}
export function ReleaseResults({choose}:any){
 const [report,set]=useState<any>(),[err,error]=useState(''),[filtered,filter]=useState(false),[sample,pick]=useState(0)
 useEffect(()=>{api('chat_release').then(set).catch(e=>error(e.message))},[])
 if(!report)return <p>{err||'Loading the local results…'}</p>
 const {old,current}=report.bench
 const rows=[['after','Hand-written after selection'],['binding','Multiple facts'],['missing','Missing and conflicting'],['fresh','Rephrased'],['manual','Earlier hand-written']]
 const samples=report.samples.filter(s=>!filtered||s.novel)
 const x=samples[sample]||samples[0]
 return <section className="r-scores">
 <div className="s-kicker">FOUNDRY 1.5 / 21 GPU RUNS</div><h3>Can Reader 7 keep two facts separate?</h3>
 <div className="r-duo r-facts"><div><small>Windows warm reply</small><strong>{current.warm_ms.toFixed(2)} ms</strong>from {old.warm_ms.toFixed(2)} ms</div>
 <div><small>Model size</small><strong>{size(current.bytes)}</strong>from {size(old.bytes)}</div></div>
 <p>Windows x64 reference benchmark across {current.requests} local requests per model. Median first reply fell from {(old.cold_ms/1000).toFixed(2)} s to {(current.cold_ms/1000).toFixed(2)} s. Training and screen rendering are excluded.</p>
 <label className="s-check"><input type="checkbox" checked={filtered} onChange={e=>{filter(e.target.checked);pick(0)}}/>Only pairs where both input patterns were unseen in Reader 7 training</label>
 <table><thead><tr><th>Complete pairs</th><th>Reader 631</th><th>Reader 7</th></tr></thead><tbody>
 {rows.map(([k,label])=><tr key={k}><td>{label}</td>{['reader-631','reader-7'].map(key=>{
   const v=report.scores[k][key][filtered?'filtered':'all']
   return <td key={key}>{v.pairs}/{v.total}</td>
 })}</tr>)}</tbody></table>
 <p>Both replies must be exact. Repeated wording patterns inflate the generated scores. The new hand-written set has 20 pairs. Reader 7 still guesses on some missing answers and struggles with informal corrections.</p>
 {x&&<details className="r-example"><summary>Inspect Reader 7 replies</summary><label>Field question<select value={sample} onChange={e=>pick(Number(e.target.value))}>{samples.map((s,i)=><option key={i} value={i}>{s.new===s.target?'✓':'×'} {i+1}. {s.question}</option>)}</select></label>
 <div className="s-text">{x.notes.join('\n')}</div><p>{x.question}</p>
 <dl>{[['Expected',x.target],['Reader 631',x.old],['Reader 7',x.new]].map(([k,v])=><div key={k}><dt>{k}</dt><dd className={x.target===v?'':'r-miss'}>{v}</dd></div>)}</dl></details>}
 <button className="s-link" onClick={()=>choose('reader-7')}>Use Reader 7 in chat <ArrowUpRight/></button>
 </section>
}
