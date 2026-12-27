import React,{useState as state,useEffect as effect,useRef as ref} from "react"
const token=document.querySelector<HTMLMetaElement>('meta[name=token]')!.content
async function api(op:string,data:any={}){
 const res=await fetch('/api',{method:'POST',headers:{'X-Foundry':token,'Content-Type':'application/json'},body:JSON.stringify({...data,op})})
 if(!res.ok){let msg=await res.text();try{msg=JSON.parse(msg).error||msg}catch{} throw Error(msg||'Worker unavailable')}
 return res.json()
}

function Tag({v}:{v:string}){return <span className={'tag '+v}>{v}</span>}
function Field({label,children}:any){return <label><span>{label}</span>{children}</label>}
function Head({name,sub,children}:any){return <div className="heading"><div><h1>{name}</h1><p>{sub}</p></div>{children}</div>}
function Tile({label,value,sub,icon:I}:any){return <div className="tile"><div className="between"><small>{label}</small><I size={17}/></div><strong>{value}</strong><span>{sub}</span></div>}

function useData(op:string,onerror:any,stamp:any=0){
 const [data,set]=state<any>(null)
 effect(()=>{let ok=true;api(op).then(r=>{if(ok)set(r)}).catch(onerror);return()=>{ok=false}},[op,stamp])
 return data
}

function ModelSelect({s,value,set}:any){
 return <select value={value||s.selected} onChange={e=>set(e.target.value)}>
 <option value="parent">{s.starter?'Sandbox / untrained':'FG3.2 · 25M parent'}</option><option value="previous">FG3.2 · step 6,000</option>
 {Object.keys(s.imports).map(k=><option key={k}>{k}</option>)}{s.runs.filter((r:any)=>r.export).map((r:any)=><option key={r.id} value={r.id}>{r.id}</option>)}</select>
}

const num=(v:any)=>v==null?'—':Number(v).toLocaleString('en-CA',{maximumFractionDigits:2})

export {api,Head,Field,Tile,Tag,useData,ModelSelect,num}
