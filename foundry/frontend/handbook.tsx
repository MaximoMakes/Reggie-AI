import React,{useRef,useState} from 'react'
import {ArrowRight,ArrowUpRight,BookOpen,ChevronLeft,ChevronRight,Download,Search,X} from 'lucide-react'
import {Head} from './ui'
import chapters from './handbook.json'

export function Handbook({go,openChat,openLab}:any){
 const [selected,pick]=useState(0)
 const [query,search]=useState('')
 const page=useRef<HTMLHeadingElement>(null)
 const box=useRef<HTMLInputElement>(null)
 const terms=query.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean)
 const hits=chapters.map((chapter,i)=>({chapter,i})).filter(({chapter:d})=>{
    const content=[d.name,d.title,d.location,d.lead,d.steps.flat().join(' '),d.note,d.example].join(' ').toLocaleLowerCase()
    return terms.every(q=>content.includes(q))
 })
 const index=hits.some(o=>o.i===selected)?selected:hits[0]?.i
 const d=chapters[index]
 const chapter=(i:number)=>{
    pick(i)
    if(window.innerWidth<=960)requestAnimationFrame(()=>{page.current?.focus({preventScroll:true});page.current?.scrollIntoView({block:'start'})})
    else window.scrollTo(0,0)
 }
 const reset=()=>{search('');box.current?.focus()}
 const adjacent=(i:number)=>{search('');chapter(i)}
 return <div className="guide">
  <Head name="User manual" sub="Source preview · Training and recovery chapters require a separate FG4 workspace">
   <a className="btn guide-download" href="/manual.pdf" download="Foundry Manual.pdf"><Download/>Save PDF</a>
  </Head>
  <div className="guide-layout">
   <nav className="guide-list" aria-label="Manual topics">
    <div className="guide-search"><Search/><input ref={box} type="search" value={query} placeholder="Search the manual" aria-label="Search the manual" onChange={e=>search(e.target.value)} onKeyDown={e=>{if(e.key==='Escape')reset();if(e.key==='Enter'&&d)chapter(index)}}/>
    {query&&<button aria-label="Clear search" onClick={reset}><X/></button>}</div>
    <div className="guide-count" role="status">{terms.length?hits.length+(hits.length===1?' match':' matches'):'Contents'}</div>
    <div className="guide-options">
     {hits.map(({chapter:c,i})=><button key={c.key} aria-current={i===index?'page':undefined} onClick={()=>chapter(i)}><span>{String(i+1).padStart(2,'0')}</span>{c.name}</button>)}
    </div>
   </nav>
   {d?<article key={d.key} className="guide-article">
     <div className="guide-loc"><BookOpen/>{d.location}</div>
     <h2 ref={page} tabIndex={-1}>{d.title}</h2>
     <p className="guide-intro">{d.lead}</p>
     <button className="primary guide-go" onClick={()=>d.go===-1?openChat():d.go===-2?openLab():go(d.go,d.tab||0)}>{d.action}<ArrowUpRight/></button>
     <ol>{d.steps.map(([head,body],i)=><li key={head}><b>{head}</b><p>{body}</p>{i===0&&d.example&&<pre>{d.example}</pre>}</li>)}</ol>
     <p className="guide-note">{d.note}</p>
     <div className="guide-pager">
      {index>0?<button onClick={()=>adjacent(index-1)}><ChevronLeft/>{chapters[index-1].name}</button>:<span/>}
      {index+1<chapters.length?<button onClick={()=>adjacent(index+1)}>{chapters[index+1].name}<ChevronRight/></button>:<button onClick={()=>adjacent(0)}>First steps<ArrowRight/></button>}
     </div>
    </article>:<article className="guide-article"><h2>No matching topics</h2><p>Try a shorter word such as “model”, “resume” or “backup”.</p><button onClick={reset}>Show all topics</button></article>}
  </div>
 </div>
}
