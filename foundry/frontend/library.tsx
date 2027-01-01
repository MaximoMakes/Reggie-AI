import React,{useEffect,useRef,useState} from 'react'
import {api,Head,num} from './ui'
import {Activity,ArrowUpRight,Check,ChevronRight,Database,FileCheck2,FolderOpen,GitCompareArrows,HardDrive,LoaderCircle,MessageSquare,RefreshCw,Upload} from 'lucide-react'

const duration=(seconds:number)=>seconds<90?Math.round(seconds)+' sec':seconds<3600?Math.round(seconds/60)+' min':Math.floor(seconds/3600)+' hr '+Math.floor((seconds%3600)/60)+' min'
const size=(bytes:number)=>bytes>=1073741824?(bytes/1073741824).toFixed(2)+' GiB':num(Math.round(bytes/1048576))+' MiB'

export function LanguageLibrary({openChat}:any){
 const [data,show]=useState<any>(),[working,busy]=useState(''),[path,type]=useState(''),[error,err]=useState('')
 const alive=useRef(true),locked=useRef(false)
 async function apply(op='library_languages',args:any={}){
   if(locked.current)return
   locked.current=true;busy(args.model||op);err('')
   try{
     const result=await api(op,args)
     if(alive.current){show(result);if(op==='library_add')type('')}
   }catch(e:any){if(alive.current)err(e?.message||'Could not verify this model.')}
   finally{locked.current=false;if(alive.current)busy('')}
 }
 useEffect(()=>{alive.current=true;apply();return()=>{alive.current=false}},[])
 return <div className="language-library">
   <article>
     <div className="between"><h2>Chat models</h2>
       <div className="row"><button disabled={!!working} onClick={()=>apply()} aria-label="Refresh language models" title="Refresh language models"><RefreshCw/></button><button onClick={openChat}><MessageSquare/>Reggie Chat<ArrowUpRight/></button></div>
     </div>
     <p>Each model appears once. Set the starting model for new Chat windows here. Open conversations keep their current model.</p>
     {error&&<p className="warn" role="alert">{error}</p>}
     {working&&<div role="status" className="library-progress"><LoaderCircle/>{working==='library_languages'?'Checking installed files…':working==='library_add'?'Verifying a private copy…':'Loading and checking the selected model…'}</div>}
     {!error&&!working&&data?.message&&<p className="library-success" role="status"><Check/> {data.message}</p>}
     {data?.models.map(m=><div className="native-model" key={m.id} data-model-id={m.id}>
       <div className="model-icon"><HardDrive/></div>
       <div className="model-caption">
         <b>{m.name}</b>
         <small>{m.parameters?num(m.parameters)+' parameters · ':''}{m.source} · {m.precision} · {size(m.bytes)} · {num(m.context)} positions</small>
         {m.experimental&&<small>Experimental · Update {num(m.step)} · Answers can be inaccurate or incomplete.</small>}
         {m.quality&&<details className="quality-detail"><summary>Answer checks · {m.quality.right}/{m.quality.scored} single questions · {m.quality.followups}/{m.quality.questions} follow-ups</summary>
           <p>These scores use replies from the installed file on fixed development prompts. The model answered both follow-ups in {m.quality.completed} of {m.quality.dialogues} scored conversations.</p>
           <p>Across {m.quality.total} single-turn prompts, {m.quality.cutoffs} replies hit the length limit and {m.quality.repeats} repeated a phrase.</p>
           <p>{m.quality.matching} of {m.quality.compared} replies and stop reasons matched the original weights. This measures export fidelity.</p>
           <code>{m.quality.file}</code>
         </details>}
         <details><summary>File details</summary><p>{m.file}</p><code>SHA-256 {m.digest}</code></details>
       </div>
       {m.id===data.selected?<span className="selected-language"><Check/>Default</span>:
         <button disabled={!!working} onClick={()=>apply('library_default',{model:m.id,digest:m.digest})}>Set default</button>}
     </div>)}
     {data&&!data.models.length&&<p>No verified language model is installed.</p>}
   </article>
   <article>
     <h2>Import a language model</h2>
     <p>Choose an FG3 or FG4 .reggie file. Foundry checks the model and tokenizer before adding a local copy. Reader and Writer specialists belong in Model lab.</p>
     <form className="library-import" onSubmit={e=>{e.preventDefault();if(path.trim())apply('library_add',{path:path.trim()})}}>
       <label><FolderOpen/><input aria-label="Language model path" value={path} onChange={e=>type(e.target.value)} placeholder="Full local path to a .reggie file"/></label>
       <button type="submit" className="primary" disabled={!!working||!path.trim()}><Upload/>Verify and import</button>
     </form>
   </article>
 </div>
}
