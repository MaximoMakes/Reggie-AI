import {api,Head,Field,Tile,Tag,useData,ModelSelect,num} from './ui'
import {ModelLab} from './chat'
import {Handbook} from './handbook'
import {LanguageLibrary} from './library'
import {Clinic,Recovery,Arena,Writer} from './lab'
import React,{useState as state,useEffect as effect,useRef as ref} from "react"
import {createRoot} from "react-dom/client"
import {Activity,Plus,Database,BookOpen,FlaskConical,PanelLeft,Boxes,ShieldCheck,Cpu,ChevronRight,Layers3,HardDrive,Play,Pause,RotateCcw,FolderArchive,ArrowUpRight,Check,Search,FileText,Upload,SlidersHorizontal,ChevronDown,X,AlertCircle,Clock3,Clipboard,LineChart,SquareStack,RefreshCw,Network,PackageCheck,ArrowLeft,ArrowRight,Settings2} from "lucide-react"
const size=(n:number)=>n==null?'—':(n/1073741824).toFixed(1)+' GiB'
const time=(s:number)=>s==null?'Uncalibrated':s<60?Math.ceil(s)+'s':s<3600?(s/60).toFixed(1)+' min':(s/3600).toFixed(1)+' hr'
const percent=(v:number)=>v==null?'—':(100*v).toFixed(1)+'%'
const ratio=(v:any)=>v?v.pass_count+' / '+v.total:'—'
const title=(r:any)=>r.arm?'Sigma · '+r.arm+' · '+r.seed:({lesson:'Addition practice',prose:'Language practice',pairs:'Answer practice',corpus:'Corpus mix'}[r.summary.kind]||r.summary.kind)
const menus:any[]=[['Overview',Activity],['Data Studio',Layers3],['Corpus',Database],['Reference',BookOpen],['Experiments',FlaskConical],['Model library',Boxes],['Backups',FolderArchive],['Writer lab',Network],['Compare',ArrowUpRight]]
const extra:any[]=[['New experiment',Plus],['FG4 workspace',Activity],['User manual',BookOpen]]
const pages=[...menus,...extra]
const getMsg=(e:any)=>e?.message||String(e)
function Chart({rows}:any){
 const [hover,set]=state<number|null>(null);const [field,change]=state('loss')
 let vs=rows.map((x:any)=>field==='rate'?x.tokens/x.seconds:x[field]),high=Math.max(...vs),lo=Math.min(...vs),span=high-lo||1
 let x=(i:number)=>54+i*630/Math.max(1,vs.length-1),y=(v:number)=>18+168*(high-v)/span
 let path=vs.map((v:number,i:number)=>(i?'L':'M')+x(i)+' '+y(v)).join(' ')
 let j=Math.min(hover??vs.length-1,vs.length-1)
 return <><div className="between"><h2>Training curve</h2><select className="short" aria-label="Plot" value={field} onChange={e=>change(e.target.value)}><option value="loss">Batch loss</option><option value="grad">Gradient norm</option><option value="rate">Tokens / sec</option></select></div>
 {rows.length<2?<p className="empty">Waiting for updates…</p>:<><div className="legend"><i/>Update {rows[j].step} <b>{num(vs[j])}</b></div>
 <svg viewBox="0 0 704 218" className="chart" onMouseLeave={()=>set(null)} onMouseMove={e=>{let b=e.currentTarget.getBoundingClientRect();set(Math.min(vs.length-1,Math.max(0,Math.round(((e.clientX-b.left)/b.width*704-54)/630*(vs.length-1)))))}}>
 <defs><linearGradient id="fill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#15ad86" stopOpacity=".24"/><stop offset="100%" stopColor="#15ad86" stopOpacity=".01"/></linearGradient></defs>
 {[0,1,2,3,4].map(i=><g key={i}><path d={'M54 '+(18+42*i)+'H684'} stroke="#dee5e6" strokeDasharray="4 4"/><text x="46" y={22+42*i} textAnchor="end">{num(high-span*i/4)}</text><text x={54+157.5*i} y="211" textAnchor="middle">{rows[Math.round((vs.length-1)*i/4)].step}</text></g>)}
 <path d={path+'V186H54Z'} fill="url(#fill)"/><path d={path} stroke="#008563" strokeWidth="2.6" strokeLinejoin="round" fill="none"/><path d={'M'+x(j)+' 18V186'} stroke="#168c70" strokeDasharray="4 3"/><circle cx={x(j)} cy={y(vs[j])} r="5" fill="#008563" stroke="white" strokeWidth="2"/></svg></>}
 </>
}
function Report({run,exec}:any){
 const [res,update]=state<any>(null)
 effect(()=>{let ok=true;api('compare',{id:run.id}).then(v=>{if(ok)update(v)}).catch(console.error);return()=>{ok=false}},[run.id])
 if(!res)return <p>Reading evaluation…</p>
 const {before:b,after:a,diagnosis:d,decision:v}=res
 if(!a||!b)return <p>Development data unavailable.</p>
 return <article><div className="between"><h2>Evidence check</h2><Tag v="research"/></div>
 {d?.collapsed&&<div className="warn"><b>Constant reply detected</b><br/>The candidate answered “{d.guess||'∅'}” every time. Keep the parent.</div>}
 {v?.flags?.length>0&&<p className="warn">{v.flags.join(' · ')}</p>}
 <table><thead><tr><th>Measure</th><th>Parent</th><th>Candidate</th></tr></thead><tbody>
 {a.scored>0&&<tr><td>Development loss</td><td>{b.nll.toFixed(4)}</td><td>{a.nll.toFixed(4)}</td></tr>}
 {d&&<tr><td>Exact answers</td><td>{b.correct} / {b.samples.length}</td><td>{a.correct} / {a.samples.length}</td></tr>}
 {a.sigma&&['pairs','supported','withhold'].map(k=><tr key={k}><td>{k}</td><td>{ratio(b.sigma[k])}</td><td>{ratio(a.sigma[k])}</td></tr>)}
 {Object.keys(a.bpb||{}).map(k=><tr key={k}><td>{k} bits / byte</td><td>{b.bpb[k].toFixed(4)}</td><td>{a.bpb[k].toFixed(4)}</td></tr>)}</tbody></table>
 {d&&<><p>{d.unique} distinct replies · Best constant score {d.baseline}/{a.samples.length}</p><div className="between"><h3>Raw generations</h3><button onClick={()=>exec('blind',{id:run.id})}>Blind export <ArrowUpRight/></button></div>
 <div className="scroll"><table><thead><tr><th>Input & target</th><th>Parent</th><th>Candidate</th></tr></thead><tbody>{a.samples.map((r:any,i:number)=><tr key={i}><td className="copy">{r.prompt}<br/><b>{r.expected}</b></td><td className="copy">{b.samples[i].raw||b.samples[i].reply||'∅'}</td><td className="copy">{r.raw||r.reply||'∅'}<br/><small>{r.stop}</small></td></tr>)}</tbody></table></div></>}
 </article>
}
function Overview(props:any){
 return <ProjectOverview {...props}/>
}
function ProjectOverview({s,go,exec,id,choose,fail}:any){
 const [filter,filterBy]=state('')
 const [tab,setTab]=state('curve')
 const run=s.runs.find((r:any)=>r.id===id)||s.runs[0]
 if(!run)return <><article><h2>Choose a model</h2><p>{s.starter?'You are using a randomly initialized sandbox. Its outputs start as noise.':'Use the verified FG3 parent, import a checkpoint or create a small model for practice.'}</p><button onClick={()=>go(5)}>Model library</button> {!s.starter&&!s.history.length&&!Object.keys(s.imports).length&&<button onClick={()=>confirm('Create an untrained 13.4M-parameter sandbox in this empty project? This project will use the new model as its base.')&&exec('starter',{confirm:true})}>Create sandbox</button>} <button className="primary" onClick={()=>go(9)}>New experiment</button></article></>
 const v=run.status,h=v.history||[],last=h[h.length-1],env=v.env||{}
 const scored=v.scored??h.reduce((z:number,x:any)=>z+x.scored,0),sum=v.processed??h.reduce((z:number,x:any)=>z+x.tokens,0)
 return <>
 <Head name="Training overview" sub="Track a run, inspect the evidence, and keep a clean parent."><div className="row"><button onClick={()=>go(8)}><ArrowUpRight/>Compare models</button><button className="primary" onClick={()=>go(9)}><Plus/>New experiment</button></div></Head>
 <div className="stats">
 <Tile label="Updates" icon={Layers3} value={num(v.step)+' / '+num(run.steps)} sub={v.state==='running'?time(v.eta)+' remaining':v.state}/>
 <Tile label="Batch loss" icon={LineChart} value={last?.loss.toFixed(4)||'—'} sub={'LR '+run.lr}/>
 <Tile label="Scored tokens" icon={SquareStack} value={num(scored)} sub={num(sum)+' processed'}/>
 <Tile label="Training speed" icon={Activity} value={v.throughput?num(Math.round(v.throughput)):'—'} sub="Tokens / sec · compute only"/>
 </div>
 <div className="grid"><section><article><div className="between"><div><h2>{title(run)}</h2><code>{run.id}</code></div><Tag v={v.state}/></div>
 <div className="progress"><i style={{width:(100*v.step/run.steps)+'%'}}/></div>
 <div className="tabs">{['curve','evaluation','details'].map(k=><button key={k} className={tab===k?'chosen':''} onClick={()=>setTab(k)}>{k}</button>)}</div>
 {tab==='curve'&&<Chart key={run.id} rows={h}/>}
 {tab==='details'&&<div className="kv">{Object.entries({'Scope':run.scope,'Training rows':num(run.summary.train),'Dev rows':num(run.summary.dev),'Unique samples':v.unique,'Peak allocated':num(env.peak_mib)+' MiB','Peak reserved':num(env.reserved_mib)+' MiB','Last safe update':v.safe_step,'Optimizer batch':run.batch,'Effective kernel':v.calibration?.dtype+' · micro '+v.calibration?.micro,'Device':env.gpu,'Parent SHA-256':run.parent_hash,'Task losses':JSON.stringify(last?.by_task)}).map(([k,t])=><div key={k}><small>{k}</small><code>{String(t??'—')}</code></div>)}</div>}
 {tab==='evaluation'&&!run.report&&<p>Available after evaluation.</p>}
 {v.error&&<div className="warn">{v.error}</div>}
 <div className="row actions">
 {['loading','running','calibrating'].includes(v.state)&&<button onClick={()=>exec('pause',{id:run.id})}><Pause/>Save & pause</button>}
 {['ready','paused','error','interrupted'].includes(v.state)&&<button disabled={s.busy} onClick={()=>exec('resume',{id:run.id})}><Play/>Resume</button>}
 {run.export&&<button onClick={()=>exec('archive',{id:run.id})}><FolderArchive/>Export path</button>}
 {v.state==='complete'&&<button onClick={()=>go(5)}>Models <ChevronRight/></button>}
 </div></article>
 {run.report&&tab!=='details'&&<Report key={run.id} run={run} exec={exec}/>}
 </section><section>
 {s.orphaned&&<article className="orphan"><h2>Queue interrupted</h2><p>No dispatcher is running. Check the latest snapshot before restarting.</p><button onClick={()=>exec('continue',{})}>Restart queue</button></article>}
 {(['error','interrupted','paused'].includes(v.state)||tab==='details')&&<Recovery key={run.id} run={run} s={s} fail={fail} exec={exec}/>}
 <article className="history"><div className="between"><h2>Run history</h2><small>{s.runs.length} runs</small></div>
 <input type="search" placeholder="Find a run…" value={filter} onChange={e=>filterBy(e.target.value)}/>
 <div className="list">{s.runs.filter((r:any)=>(title(r)+r.id).toLowerCase().includes(filter.toLowerCase())).map((r:any)=><button key={r.id} className={run.id===r.id?'item selected':'item'} onClick={()=>choose(r.id)}><div className="between"><b>{title(r)}</b><Tag v={r.status.state}/></div><code>{r.id}</code></button>)}</div></article>
 <article><div className="between"><h2>Queue · {s.queue.length}</h2><button onClick={()=>exec(s.hold?'continue':'pausequeue')}>{s.hold?'Continue':'Hold next'}</button></div>
 {s.queue.map((k:string,i:number)=><div key={k} className="between"><code>{k}</code>{(i>0||s.orphaned||s.hold)&&<button aria-label="Remove" onClick={()=>exec('dequeue',{id:k})}><X/></button>}</div>)}
 <p>{s.hold?'New jobs are on hold.':s.busy?'Worker active.':'Worker idle. Ready for a new experiment.'}</p></article></section></div>
 </>
}


function Source({cfg,patch,fail}:any){
 const [info,setInfo]=state<any>(null)
 const add=async(input:FileList)=>{
  try{
    let files=Array.from(input)
    if(files.length>64||files.reduce((a,b)=>a+b.size,0)>15*1024*1024)throw Error('Select up to 64 files, 15 MiB combined')
    let values=await Promise.all(files.map(async f=>{
      const bytes=new Uint8Array(await f.arrayBuffer())
      let out=''
      for(let i=0;i<bytes.length;i+=8192)out+=String.fromCharCode(...bytes.subarray(i,i+8192))
      return {name:f.webkitRelativePath||f.name,base64:btoa(out)}
    }))
    patch({files:values,raw:'',reviewed_warnings:false});setInfo(null)
  }catch(e){fail(e)}
 }
 return <>
 <div className="drop" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();add(e.dataTransfer.files)}}><Upload/><b>Drop files here</b><small>TXT · MD · JSONL · CSV · GZ · PDF</small><div className="row">
 <label className="btn">Browse<input hidden multiple type="file" onChange={e=>add(e.target.files!)}/></label><label className="btn">Folder<input type="file" hidden {...{webkitdirectory:''}} onChange={e=>add(e.target.files!)}/></label></div>
 </div>
 {cfg.files?.length?<div className="well"><p>{cfg.files.map((x:any)=>x.name).join(', ')}</p><button onClick={()=>{patch({files:[]});setInfo(null)}}>Remove files</button> <button onClick={()=>api('extract',cfg).then(setInfo).catch(fail)}>Inspect text</button></div>:<><Field label="Source name"><input value={cfg.name} onChange={e=>patch({name:e.target.value})}/></Field><Field label="Paste source"><textarea rows={5} placeholder={cfg.kind==='pairs'?'One reviewed JSON object per line':'Paste a passage…'} value={cfg.raw} onChange={e=>patch({raw:e.target.value})}/></Field></>}
 {cfg.files?.some((f:any)=>/\.csv(.gz)?$/i.test(f.name))&&<Field label="CSV mapping · Foundry field → source column"><textarea defaultValue={JSON.stringify(cfg.mapping||{prompt:'prompt',answer:'answer',review:'review'})} onBlur={e=>{try{patch({mapping:JSON.parse(e.target.value)})}catch(x){fail(x)}}}/></Field>}
 {info?.map((v:any,i:number)=><details key={i} open><summary>{v.name} · {num(v.bytes)} B</summary><p>{v.warnings.join(' ')}</p><pre>{v.text}</pre></details>)}
 <div className="pair"><Field label="Rights / permission"><input placeholder="Own work or license" value={cfg.rights||''} onChange={e=>patch({rights:e.target.value})}/></Field><Field label="Author group"><input placeholder="Source or author" value={cfg.author||''} onChange={e=>patch({author:e.target.value})}/></Field></div>
 <div className="pair"><Field label="Language"><input value={cfg.language} onChange={e=>patch({language:e.target.value})}/></Field><Field label="Origin"><input value={cfg.origin} onChange={e=>patch({origin:e.target.value})}/></Field></div>
 <label className="tick"><input type="checkbox" checked={!!cfg.sensitive} onChange={e=>patch({sensitive:e.target.checked})}/> Sensitive · preview only</label>
 <label className="tick"><input type="checkbox" checked={!!cfg.reviewed_warnings} onChange={e=>patch({reviewed_warnings:e.target.checked})}/> I checked PDF extraction and overlap warnings</label>
 </>
}
function Experiment({s,go,fail,select,refresh,initial,exec}:any){
 const [cfg,set]=state<any>({kind:initial,length:256,seed:631,scope:'projection',steps:24,interval:8,batch:4,precision:'auto',model:s.selected,lr:.0001,export:true,raw:'',name:'lesson.txt',language:'en',origin:'local',mix:{'fresh/practice':2,'added/wiki5':1}})
 const seq=ref(0)
 const [preview,show]=state<any>(null),[busy,lock]=state(false),[ids,toggle]=state(false),[verdicts,rev]=state('')
 const [catalog,cat]=state<any>(null)
 const k=cfg.kind,own=['prose','pairs','reference','hold'].includes(k),training=!['reference','hold'].includes(k)
 function patch(v:any){seq.current++;set((prev:any)=>({...prev,...v}));show(null)}
 function normalized(){return k==='hold'?{...cfg,kind:cfg.format||'prose'}:cfg}
 async function run(op:string){
  lock(true)
  try{
   if(op==='train'&&preview){
    const count=k==='sigma'?(cfg.replicate?3:1)*(cfg.mixed?3:2):1
    if(!confirm('Queue '+count+' run(s) at '+num(cfg.steps)+' updates each? The current model stays unchanged.'))return
    const ks=await api(op,{...cfg,confirm:true})
    select(ks[0]);await refresh();go(0)
   }else if(op==='preview'){
    const version=++seq.current,sample=Math.floor(Math.random()*100000);const res=await api('preview',{...cfg,sample});if(version===seq.current)show(res)
   }else if(op==='review')await exec(op,{...cfg,verdicts:verdicts.trim()?verdicts.trim().split('\n').map(line=>JSON.parse(line)):undefined})
   else await exec(op,normalized())
  }catch(e){fail(e)}finally{lock(false)}
 }
 effect(()=>{if(k==='corpus')api('catalog').then(cat).catch(fail)},[k])
 const p=preview?.preview,est=preview?.estimate
 return <><Head name={initial==='reference'?'Data Studio':'New experiment'} sub="Preview before training. Files and model outputs stay on this PC."/>
 <div className="grid"><section><article><h2>1 · Choose a lesson</h2><Field label="Purpose"><select value={k} onChange={e=>{let v=e.target.value;patch({kind:v,export:v!=='sigma',steps:v==='sigma'?64:24,interval:v==='sigma'?32:8})}}>
 <option value="reference">Reference · searchable notes</option><option value="lesson">Starter · short addition</option><option value="corpus" disabled={!s.corpus}>Corpus 02 · stream token windows</option><option value="prose">Language · predict text</option><option value="pairs">Answers · reviewed examples</option><option value="sigma">Sigma · matched relationship lessons</option><option value="hold">Hold out · reserve a local source</option></select></Field>
 {k==='lesson'&&<p>Practice two phrasings of short sums. Unseen operand pairs stay together in development. Watch for repeated guesses.</p>}
 {k==='corpus'&&<><p>Relative weights control how often each stream supplies a window. Set 0 to exclude. Each window stays inside a document.</p>
 {catalog?.train.streams.filter((v:any)=>!v.folder.includes('smol')).map((v:any)=><label key={v.folder} className="between compact"><span>{v.folder}</span><input type="number" min="0" max="10000" value={cfg.mix[v.folder]||0} onChange={e=>{let mix={...cfg.mix,[v.folder]:Number(e.target.value)};if(!mix[v.folder])delete mix[v.folder];patch({mix})}}/></label>)}
 <p>Practice uses 66,000 rule-verified records. Unreviewed chat is excluded. Each launch verifies the selected binaries.</p></>}
 {k==='sigma'&&<><p>Compare uniform and adaptive sampling over copy, association, revision, conflicts, writing and follow-ups. Equal update budgets with separate token counts. Feedback uses token errors. Development uses free generation.</p>
 <label className="tick"><input type="checkbox" checked={!!cfg.replicate} onChange={e=>patch({replicate:e.target.checked})}/> Three consecutive seeds</label>
 <label className="tick"><input type="checkbox" checked={!!cfg.mixed} onChange={e=>patch({mixed:e.target.checked})}/> Include a third blended schedule</label></>}
 {k==='hold'&&<Field label="Source layout"><select onChange={e=>patch({format:e.target.value})}><option value="prose">Plain text</option><option value="pairs">JSONL</option></select></Field>}
 {k==='pairs'&&<details><summary>Input &amp; blind review</summary><p>Use prompt, answer, group, split and review. Only ai-approved or human-approved rows train. For conversations, supply alternating messages. For notes, supply evidence, question, answer and support_lines. All variants must share a split.</p>
 <pre>{JSON.stringify({prompt:'Example?',answer:'Yes.',group:'case-a',split:'train',review:'pending'},null,2)}</pre>
 <p>Export prompts alone to a permitted reviewer. Paste independent JSONL verdicts here with id, answer, model, version and support_lines. Matching responses produce a separate screened file. Nothing is sent automatically.</p>
 <textarea placeholder="Optional verifier JSONL" value={verdicts} onChange={e=>rev(e.target.value)}/><button onClick={()=>run('review')}>{verdicts?'Check verdicts':'Export blind prompts'}</button></details>}
 {own&&<Source {...{cfg,patch,fail}}/>}{['prose','pairs'].includes(k)&&<Clinic cfg={cfg} fail={fail}/>}
 {!training&&<button disabled={busy} className="primary" onClick={()=>run(k==='hold'?'reserve':'reference')}>{k==='hold'?'Reserve for testing':'Index locally'}</button>}
 </article>
 {training&&<article><h2>2 · Configure the worker</h2>
 <Field label="Starting checkpoint"><ModelSelect s={s} value={cfg.model} set={(v:string)=>patch({model:v})}/></Field>
 <div className="pair"><Field label="Trainable weights"><select value={cfg.scope} onChange={e=>patch({scope:e.target.value})}><option value="projection">Last projection + norm</option><option value="block">Last block + norm</option><option value="full">Full model · experimental</option></select></Field>
 <Field label="Precision"><select value={cfg.precision} onChange={e=>patch({precision:e.target.value})}><option value="auto">Calibrate automatically</option><option value="fp32">FP32</option><option value="bf16">BF16</option></select></Field>
 {Object.entries({steps:'Updates',interval:'Save every',lr:'Learning rate',seed:'Random seed'}).map(([key,v])=><Field key={key} label={v}><input type="number" step="any" value={cfg[key]} onChange={e=>patch({[key]:Number(e.target.value)})}/></Field>)}
 {['batch','length'].map(key=><Field key={key} label={key==='batch'?'Effective batch':'Context limit'}><select value={cfg[key]} onChange={e=>patch({[key]:+e.target.value})}>{(key==='batch'?[2,4,8,16,32]:[128,256,512,1024]).map(x=><option key={x}>{x}</option>)}</select></Field>)}</div>
 <label className="tick"><input type="checkbox" checked={cfg.export} onChange={e=>patch({export:e.target.checked})}/> Write and re-open a portable .reggie export</label>
 {cfg.steps>1000&&<label className="tick"><input type="checkbox" checked={!!cfg.long} onChange={e=>patch({long:e.target.checked})}/> Enable the long-run budget</label>}
 <button disabled={busy} onClick={()=>run('preview')}><Search/>Preview lesson</button>
 </article>}</section>
 <section className="side"><article><h2>{training?'Token preview':'Source policy'}</h2>
 {!training?<p>{k==='hold'?'Store a separate copy and reserve normalized prompts and groups against future imports. Never put the sealed evaluation here.':'The original bytes stay in your project. New revisions update the local index. No weights change.'}</p>:!preview?<p>Preview your lesson to see included rows, loss boundaries and a resource estimate.</p>:<>
 <div className="kv">{Object.entries({'Train rows / windows':num(preview.train),'Development':num(preview.dev),'Scored tokens':num(preview.scored)+(preview.estimate&&k==='corpus'?' · 16 samples':''),'Budget / run':'~'+num(est.tokens)+' tokens','Draws per row':est.repeats,'Estimated time':time(est.seconds),'Trainable weights':num(est.trainable),'Space for queue':size(est.required),'Available':size(est.free)}).map(([n,v])=><div key={n}><small>{n}</small><b>{v}</b></div>)}</div>
 {Object.entries(preview.dropped).map(([k,v])=><p key={k}>{num(v)} {k} skipped</p>)}
 {preview.alerts?.map((v:string)=><p key={v} className="warn">{v}</p>)}
 {p&&<><pre>{p.context}<mark>{p.target} [EOS if present]</mark></pre>
 <small>Green tokens receive loss. Start index {p.start}. {p.padding} positions unused. {p.citations?.length?'Support lines '+p.citations.join(', '):''}</small><div className="row"><button onClick={()=>toggle(!ids)}>Token IDs</button><button onClick={()=>run('preview')}>Resample</button></div>{ids&&<pre>{p.ids.join(' ')}</pre>}</>}
 <p>Preview only. The worker rechecks data hashes and benchmarks microbatches before starting.</p>
 {est.required>=est.free&&<p className="warn">Insufficient disk space for safe checkpoints. Use a larger project drive or train fewer weights.</p>}
 {s.starter&&<p className="warn">This project uses a randomly initialized sandbox.</p>}
 <button className="primary" disabled={busy||!preview.train||est.required>=est.free} onClick={()=>run('train')}><Play/>{busy?'Preparing…':'Queue training'}</button>
 </>}</article></section></div></>
}


function Corpus({fail,experiment}:any){
 const cat=useData('catalog',fail)
 if(!cat)return <p>Checking the local catalog…</p>
 return <><Head name="Corpus 02" sub="16 local training streams · frozen FG3 tokenizer"><button className="primary" onClick={()=>experiment('corpus')}>Use corpus <ArrowRight/></button></Head>
 <div className="stats three"><Tile label="Training tokens" value={num(cat.train.tokens)} icon={Database} sub="Stored once"/><Tile label="Training records" value={num(cat.train.documents)} icon={BookOpen} sub="Across all sources"/><Tile label="Development tokens" value={num(cat.dev.tokens)} icon={ShieldCheck} sub="Excluded from updates"/></div>
 <article><h2>Training sources</h2><p>Inventory includes unreviewed records. Practice screens three task types; chat is restricted to reviewed imports.</p>
 <table><thead><tr><th>Stream</th><th>Records</th><th>Tokens</th><th>Use</th></tr></thead><tbody>{cat.train.streams.map((r:any)=><tr key={r.folder}><td><code>{r.folder}</code></td><td>{num(r.documents)}</td><td>{num(r.tokens)}</td><td><Tag v={r.folder.includes('smol')?'quarantine':r.folder.includes('practice')?'filtered':'prose'}/></td></tr>)}</tbody></table></article></>
}
function Notes({exec,fail}:any){
 const [name,setName]=state('Coffee club'),[text,setText]=state('Mira brewed Cedar at 92 °C.\nTheo brewed Birch at 88 °C.\nMira corrected Cedar to 94 °C.'),[q,query]=state('Cedar'),[rows,set]=state<any>(null)
 const search=()=>api('search',{q}).then(set).catch(fail)
 return <><Head name="Reference" sub="Retrieve exact lines from your local index. This does not train Reggie."/>
 <div className="grid"><article><h2>Note editor</h2><Field label="Document name"><input value={name} onChange={e=>setName(e.target.value)}/></Field><textarea rows={8} value={text} onChange={e=>setText(e.target.value)}/><p>Save under the same name to replace its searchable revision.</p>
 <button className="primary" onClick={async()=>{await exec('note',{name,raw:text});search()}}>Save revision</button></article>
 <article><h2>Find evidence</h2><input value={q} onChange={e=>query(e.target.value)} onKeyDown={e=>e.key==='Enter'&&search()}/><button onClick={search}><Search/>Search</button>{rows?.length===0&&<p>No matches.</p>}{rows?.map((r:any,i:number)=><pre key={i}>{r.text}<br/><small>{r.name} · line {r.line}</small></pre>)}</article></div></>
}
function Experiments({exec,experiment,fail,s}:any){
 const [version,set]=state(0),[checks,show]=state<any>()
 const a=useData('sigma',fail,version+s.runs.filter((x:any)=>x.status.state==='complete').length)
 if(!a)return <p>Loading…</p>
 return <><Head name="Experiments" sub="Matched schedules, paired outcomes and retention." ><button className="primary" onClick={()=>experiment('sigma')}><Plus/>Sigma comparison</button></Head>
 <article><h2>Free generation · FG3</h2><p>Match by parent, data, seed, and optimizer budget. Compare whole pairs on unfamiliar wording. The range is a 95% family bootstrap for adaptive minus uniform.</p>
 <table><thead><tr><th>Seed</th><th>Schedule</th><th>Whole pairs</th><th>Answered</th><th>Withheld</th><th>Tokens / scored</th><th>95% range</th></tr></thead><tbody>{a.comparisons.map((v:any,i:number)=>Object.entries(v.arms).map(([arm,x]:any)=><tr key={arm+i}><td>{v.seed}</td><td>{arm}</td><td>{ratio(x.pairs)}</td><td>{ratio(x.supported)}</td><td>{ratio(x.hold)}</td><td>{num(x.tokens)} / {num(x.scored)}</td><td>{arm==='adaptive'?v.interval.map(percent).join(' to '):'—'}</td></tr>))}</tbody></table>
 {a.summary.length?a.summary.map((r:any,i:number)=><p key={i}>{r.arm} · {r.passed}/{r.seeds} seeds passed · {r.decision}</p>):<p>No completed comparisons yet.</p>}</article>
 <article><div className="between"><h2>Span selection · CPU reader</h2><button disabled={s.busy} onClick={async()=>{await exec('specialist',{});set(version+1)}}>Run reader experiment</button></div><p>This specialist selects a value already in the evidence, or Unknown. It cannot write a sentence. Both arms use the same training records. Only the interaction arm sees lexical overlap with the question.</p>
 {a.specialist&&<table><thead><tr><th>Run</th><th>Correct</th><th>Pairs</th><th>Withheld</th></tr></thead><tbody>{Object.entries(a.specialist.results).map(([name,r]:any)=><tr key={name}><td>{name}</td><td>{ratio(r.exact)}</td><td>{ratio(r.pairs)}</td><td>{ratio(r.withhold)}</td></tr>)}</tbody></table>}</article>
 <article><h2>Scorer checks</h2><button onClick={()=>api('scorechecks').then(show).catch(fail)}>Run seeded failures</button>{checks&&<pre>{JSON.stringify(checks,null,2)}</pre>}</article></>
}
function Models(props:any){
 const [kind,setKind]=state('chat')
 return <>
   <Head name="Model library" sub="Choose a language model for Chat or a parent for FG3 training."/>
   <div className="tabs">
     <button className={kind==='chat'?'chosen':''} aria-pressed={kind==='chat'} onClick={()=>setKind('chat')}>Chat models</button>
     <button className={kind==='parent'?'chosen':''} aria-pressed={kind==='parent'} onClick={()=>setKind('parent')}>FG3 parents</button>
   </div>
   {kind==='chat'?<LanguageLibrary openChat={props.openChat}/>:<TrainingParents {...props}/>}
 </>
}
function TrainingParents({s,exec,fail}:any){
 const [id,set]=state(s.selected),[path,input]=state(''),[prompt,text]=state('What is 11 plus 22?'),[answers,show]=state<any>(),[working,lock]=state(false),[details,info]=state<any>()
 effect(()=>{let active=true;info(null);show(null);api('inspect',{id}).then(d=>{if(active&&d.sha256)info(d)}).catch(e=>{if(active)fail(e)});return()=>{active=false}},[id])
 return <><Head name="FG3 training" sub={'Selected parent · '+s.selected}><button onClick={()=>exec('select',{id:'rollback',confirm:true})}><RotateCcw/>Roll back</button></Head>
 <div className="grid"><section><article><h2>Inspect & branch</h2><Field label="Checkpoint"><ModelSelect s={s} value={id} set={set}/></Field>
 {details&&<><div className="kv">{Object.entries({'Architecture':details.contract.architecture,'Parameters':num(details.parameters),'Context':num(details.contract.context),'Format':'ReggieTensor '+details.format,'Storage':size(details.bytes),'Tensor types':JSON.stringify(details.types),'Training recovery':'Separate snapshot required','SHA-256':details.sha256}).map(([k,v])=><div key={k}><small>{k}</small><code>{v}</code></div>)}</div>
 <button className="primary" disabled={s.selected===id} onClick={()=>confirm('Use this checkpoint for future experiments? No existing file will be changed.')&&exec('select',{id,confirm:true})}>Select for new runs</button></>}
 </article><article><h2>Import a local model</h2><p>Verify and copy a compatible FG3 RT2/RT3 checkpoint. Quantized training parents are excluded.</p><input placeholder="Full path to .reggie" value={path} onChange={e=>input(e.target.value)}/><button disabled={!path} onClick={()=>exec('register',{path})}><Upload/>Import a copy</button></article></section>
 <article><h2>Compare raw replies</h2><p>The project base and the checkpoint shown here. No retrieval. Greedy, 32 tokens.</p><textarea rows={5} value={prompt} onChange={e=>text(e.target.value)}/>
 <button disabled={s.busy||working} onClick={async()=>{lock(true);try{show(await api('probe',{id,prompt}))}catch(e){fail(e)}finally{lock(false)}}}>{working?'Generating…':'Compare replies'}</button>
 {answers?.map((a:any,i:number)=><pre key={i}><small>{a.model} · {a.stop}</small><br/>{a.reply||'∅'}</pre>)}</article></div></>
}
function Backups({s,exec}:any){
 const [folder,dest]=state(''),[models,m]=state(false),[states,t]=state(true),[path,set]=state(s.backup?.path||''),[to,change]=state('')
 return <><Head name="Backups" sub="Use a private local folder. Only closed snapshots are copied."/>
 <div className="grid"><article><h2>Export project</h2><p>Includes original imports, reference notes, recipes and run reports. Source archives can contain private text. The corpus is a separate dependency.</p><Field label="Private destination folder"><input value={folder} onChange={e=>dest(e.target.value)} placeholder="D:\Foundry backups"/></Field>
 <label className="tick"><input type="checkbox" checked={states} onChange={e=>t(e.target.checked)}/> Include training recovery snapshots</label>
 <label className="tick"><input type="checkbox" checked={models} onChange={e=>m(e.target.checked)}/> Include models and parent weights</label>
 <button className="primary" disabled={!folder||s.busy||s.queue.length>0} onClick={()=>exec('backup',{folder,models,states})}>Create & verify backup</button>
 {s.backup&&<pre>Verified locally · {s.backup.files} files<br/>{s.backup.path}<br/>{s.backup.sha256}</pre>}</article>
 <article><h2>Restore into a new folder</h2><p>Use only your own trusted Foundry backup. The destination must not already exist.</p>
 <Field label="Backup ZIP"><input value={path} onChange={e=>set(e.target.value)}/></Field><Field label="New folder"><input value={to} onChange={e=>change(e.target.value)}/></Field><button disabled={!to||!path} onClick={()=>exec('restore',{path,folder:to})}>Restore and check</button>
 <p>Open a restored project with the project launcher. This window keeps using the current project.</p></article></div></>
}
function App(){
 const [tab,setTab]=state(0)
 const [inLab,lab]=state(location.hash==='#lab')
 const [s,set]=state<any>(),[gpu,device]=state<any>(),[page,go]=state(location.hash==='#fg4'?10:location.hash==='#manual'?11:0),[id,select]=state(''),[kind,mode]=state('lesson'),[message,msg]=state(''),[error,err]=state(''),[busy,lock]=state(false)
 const fail=(e:any)=>err(getMsg(e))
 const updating=ref(false)
 async function refresh(){if(updating.current)return;updating.current=true;try{set(await api('status'))}catch(e){fail(e)}finally{updating.current=false}}
 function nav(p:number,section=0){setTab(section);go(p);msg('');err('');window.scrollTo(0,0)}
 function experiment(k:string){mode(k);nav(9)}
 async function openChat(){
   try{
     const result=await api('open_chat')
     if(!result.desktop)window.open('/chat','_blank','noopener')
   }catch(e){fail(e)}
 }
 async function exec(op:string,data:any){
   lock(true);msg('');err('')
   try{const r=await api(op,data);msg(typeof r==='string'?r:op==='backup'||op==='restore'||op==='review'?JSON.stringify(r):'Saved · '+op);await refresh()}catch(e){fail(e)}finally{lock(false)}
 }
 effect(()=>{refresh();const g=()=>api('gpu').then(device).catch(()=>device(null));g();const a=setInterval(refresh,1500),b=setInterval(g,18000);return()=>{clearInterval(a);clearInterval(b)}},[])
 effect(()=>{if(s)api('ready').catch(fail)},[!!s])
 const props={s,go:nav,exec,id,choose:select,select,experiment,fail,refresh,openChat}
 return <><div hidden={!inLab}><ModelLab active={inLab} studio={(i:number)=>{nav(i);lab(false)}}/></div>{!inLab&&<><aside><div className="brand"><img src="/mark.svg"/>Foundry</div><div className="project"><div className="led"/> Reggie <small>LOCAL</small></div>
 <button className="nav" onClick={openChat}><ArrowUpRight/>Reggie Chat</button><button className="nav" onClick={()=>lab(true)}><FlaskConical/>Model lab</button>
 {[0,10,1,2,3,4,7,8,5,6,11].map(i=>{const [label,I]=pages[i];return <React.Fragment key={i}>{[0,1,4,6].includes(i)&&<div className="group">{{0:'Workspace',1:'Data',4:'Research',6:'Storage'}[i]}</div>}<button className={i===page?'nav active':'nav'} onClick={()=>nav(i)}><I/>{label}</button></React.Fragment>})}
 <div className="bottom"><div className="gpu"><div className="row"><Cpu/><b>{gpu?.name?.replace('NVIDIA GeForce ','')||'Local CPU'}</b></div><div className="progress"><i style={{width:gpu?100*(1-gpu.free/gpu.total)+'%':'0%'}}/></div><small>{gpu?size(gpu.free*1048576)+' free · '+gpu.util+'% GPU':'No NVIDIA telemetry'}</small></div><small>Foundry · 1.6 preview</small></div></aside>
 <main><header><div className="row"><PanelLeft/> Reggie <ChevronRight/>{pages[page][0]}</div><div className="row"><HardDrive/>{size(s?.free)} free <Tag v={s?.busy?'running':'idle'}/></div></header>
 <div className="content">{(error||message||busy)&&<div role="status" className={error?'banner warn':'banner'}><span>{error||(busy?'Working locally…':message)}</span><button onClick={()=>{err('');msg('')}}><X/></button></div>}
 {s? [<Overview {...props}/>,<Experiment {...props} initial="reference"/>,s.corpus?<Corpus {...props}/>:<><Head name="Corpus 02" sub="The optional token library is not connected."/><article><h2>Start with your own text</h2><p>Use Data Studio to import local files. This edition ships without a corpus. You can prepare local examples in Data Studio.</p><button onClick={()=>nav(1)}>Open Data Studio</button></article></>,<Notes {...props}/>,<Experiments {...props}/>,<Models {...props}/>,<Backups {...props}/>,<Writer {...props}/>,<Arena {...props}/>,<Experiment {...props} initial={kind}/>,<><Head name="FG4 workspace" sub="No local training workspace is connected."/><article><h2>Use a trained language model</h2><p>This source preview can open FG3 and FG4 files. This edition includes the model library and local inference. FG4 trainer controls require the full development workspace.</p><button className="primary" onClick={()=>nav(5)}>Open Model library</button><button onClick={()=>nav(11)}>Read the manual</button></article></>,<Handbook go={nav} openChat={openChat} openLab={()=>lab(true)}/>][page]:<p>Connecting to local worker…</p>}
 <footer>{s?.project}</footer></div></main></>}</>
}
createRoot(document.getElementById('root')!).render(<App/>)

