document.addEventListener('click',e=>{
 const toc=document.querySelector('.sidebar.left .toc')
 if(!toc||!matchMedia('(max-width:800px)').matches)return
 if(e.target.closest('.toc-header'))toc.classList.toggle('shown')
 else toc.classList.remove('shown')
},true)
document.addEventListener('click',e=>{
 const img=e.target.closest('article img')
 if(!img||img.closest('a'))return
 const box=document.createElement('dialog')
 box.className='atlas-viewer'
 const pic=img.cloneNode()
 pic.removeAttribute('width')
 const close=document.createElement('button')
 close.textContent='×'
 close.setAttribute('aria-label','关闭')
 box.append(pic,close)
 document.body.append(box)
 box.onclick=ev=>{if(ev.target===pic)box.classList.toggle('zoomed');else box.close()}
 box.onclose=()=>box.remove()
 box.showModal()
})

// Reader preferences are local to the browser.
;(()=>{
const fonts=['Palatino','Athelas','Newsreader','Crimson Pro','Iowan Old Style','EB Garamond','Times New Roman','Georgia','Charter','Book Antiqua']
const palettes=[
 ['mist','雾彩 · 图集','#ffffff','#242e40','#4F71BE','#adc5ff'],
 ['folio','蓝白 · 期刊','#ffffff','#192c48','#4F71BE','#adc5ff'],
 ['lagoon','青瓷 · 水岸','#f8fbfb','#203846','#365971','#acd7dd'],
 ['lilac','藤紫 · 花笺','#fdfbff','#352e49','#5756a1','#cdc5ff'],
 ['ink','墨蓝 · 期刊','#fafafa','#222b38','#334f71','#accced'],
 ['wine','酒红 · 书页','#fbf8f2','#302728','#903a48','#efa6ac'],
 ['umber','陶土 · 暖白','#fcf9f5','#332c27','#a04b2d','#fac09e'],
 ['iris','鸢尾 · 雾紫','#f9f8fd','#282639','#62549b','#c4b6fa'],
 ['graphite','石墨 · 黑白','#fff','#202020','#424242','#dedede'],
 ['blue','学术蓝 · 原版','#fcfcfe','#182239','#37599b','#99b9ff']
]
const q=new URLSearchParams(location.search)
const root=document.documentElement
const designs={atlas:'Atlas 原版',things:'Things',latte:'Catppuccin Latte'}
let design=q.get('design')||(q.has('style')?'atlas':sessionStorage.atlasPreview||localStorage.atlasDesign)||'atlas'
if(!Object.hasOwn(designs,design))design='atlas'
if(q.has('design')||q.has('style'))sessionStorage.atlasPreview=design
function sheet(id,url){
 let link=document.getElementById(id)
 if(!link){link=document.createElement('link');link.rel='stylesheet';link.id=id;link.dataset.persist='true';document.head.append(link)}
 if(link.getAttribute('href')!==url)link.href=url
}
let theme=palettes.find(x=>x[0]===(q.get('style')||localStorage.atlasTheme))||palettes[0]
const defaultFont='Crimson Pro'
let font=fonts.find(x=>x===(q.get('font')||localStorage.atlasFontV2))||defaultFont
function apply(){
 const [id,,paper,ink,accent,night]=theme
 const dark=root.getAttribute('saved-theme')==='dark'
 root.dataset.design=design
 root.dataset.atlas=design==='atlas'?id:'community'
 if(design==='atlas')document.getElementById('atlas-skin')?.remove()
 else sheet('atlas-skin','./themes/'+design+'.css')
 sheet('atlas-bridge','./themes/atlas-bridge.css')
 document.querySelectorAll('[data-design-choice]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.designChoice===design))
 document.querySelectorAll('.atlas-palettes').forEach(el=>el.hidden=design!=='atlas')
 root.dataset.type=font
 const vars={light:dark?'#191a20':paper,dark:dark?'#f2f1ef':ink,darkgray:dark?'#d6d6db':ink,secondary:dark?night:accent,tertiary:dark?night:accent,lightgray:'color-mix(in srgb,var(--dark) 14%,var(--light))',highlight:'color-mix(in srgb,var(--secondary) 9%,transparent)','atlas-font':'"'+font+'"'}
 for(const [k,v] of Object.entries(vars))design==='atlas'||k==='atlas-font'?root.style.setProperty('--'+k,v):root.style.removeProperty('--'+k)
 document.querySelectorAll('[data-palette]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.palette===id))
 document.querySelectorAll('[data-typeface]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.typeface===font))
}
function mount(){
 if(document.querySelector('#atlas-switch')){apply();return}
 const box=document.createElement('div')
 box.id='atlas-switch'
 box.innerHTML='<button class="atlas-open" popovertarget="atlas-panel">Aa　阅读样式</button><div id="atlas-panel" popover>设计主题<div class="choices designs">'+Object.entries(designs).map(([k,v])=>'<button data-design-choice="'+k+'">'+v+'</button>').join('')+'</div><div class="atlas-row">英文正文<button data-reset>恢复默认</button></div><div class="choices">'+fonts.map(f=>'<button data-typeface="'+f+'" style="font-family:'+f+'">'+f+'</button>').join('')+'</div><div class="atlas-sample">视觉编码器将输入图像映射为 visual tokens，再通过 MLP projector 接入 LLaVA-1.5。</div><section class="atlas-palettes">页面配色<div class="choices">'+palettes.map(([id,label,paper,,color])=>'<button data-palette="'+id+'"><i style="background:linear-gradient(120deg,'+color+' 50%,'+paper+' 50%)"></i>'+label+'</button>').join('')+'</div></section></div>'
 for(const name of ['Book Antiqua','Palatino','Athelas','Iowan Old Style']){
  const option=box.querySelector('[data-typeface="'+name+'"]')
  const ctx=document.createElement('canvas').getContext('2d')
  const width=f=>{ctx.font='32px "'+name+'",'+f;return ctx.measureText('Qwen LLaVA 0123').width}
  if(width('monospace')!==width('serif')){
   option.disabled=true
   if(font===name){font=defaultFont;apply()}
  }
 }
 box.onclick=e=>{
  const b=e.target.closest('button')
  if(!b||b.classList.contains('atlas-open'))return
  if(b.hasAttribute('data-reset')){design='atlas';theme=palettes[0];font=defaultFont}
  if(b.dataset.designChoice)design=b.dataset.designChoice
  sessionStorage.removeItem("atlasPreview")
  localStorage.atlasDesign=design
  if(b.dataset.palette)theme=palettes.find(x=>x[0]===b.dataset.palette)
  if(b.dataset.typeface)font=b.dataset.typeface
  localStorage.atlasTheme=theme[0];localStorage.atlasFontV2=font
  if(q.has('design')||q.has('style')||q.has('font'))history.replaceState(history.state,'',location.pathname+location.hash)
  apply()
 }
 document.body.append(box)
 apply()
}
new MutationObserver(apply).observe(root,{attributes:true,attributeFilter:['saved-theme']})
document.addEventListener('nav',mount)
mount()
})()

// Only the local preview server exposes this endpoint.
if(location.hostname==='127.0.0.1' && !window.atlasPolling){
 window.atlasPolling=true
 let revision
 setInterval(async()=>{
  try{
   const response=await fetch('/__atlas_revision',{cache:'no-store'})
   if(!response.ok)return
   const current=await response.text()
   if(!/^\d+$/.test(current))return
   if(revision && revision!==current)location.reload()
   revision=current
  }catch{}
 },1050)
}

// Enhance only the landing page. The full README remains available without JS.
;(() => {
  const sprites = [
    ['..bbbb..bbbb..','.bccccbbccccb.','.bwwwwbbwwwwb.','.bwccwbbwccwb.','.bwwwwbbwwwwb.','.bwccwbbwccwb.','.bwwwwbbwwwwb.','.bccccbbccccb.','..bbbbbbbbbb..','......bb......'],
    ['....rrrr....aa','..rrwwwwrr.aa.','.rwwrrrrwwaa..','.rwrwwwwraa...','rwrwrrrrarwr..','rwrwrraawrwr..','rwrwrrrrwrwr..','.rwrwwwwrwr...','.rwwrrrrwwr...','..rrwwwwrr....','....rrrr......'],
    ['......aa......','......bb......','...bbbbbbbb...','..bwwwwwwwwb..','..bbbbbbbbbb..','.cbbbcbbcbbbc.','.cbbbcbbcbbbc.','..bbbbbbbbbb..','...bwwwwwwb...','...bbbbbbbb...','....c....c....']
  ]
  function pixel(rows) {
    const colors = {b:'#154679', c:'#29b4b3', a:'#e4a02d', w:'#f9ffff', r:'#e87860'}
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg')
    svg.setAttribute('viewBox','0 0 14 '+rows.length)
    svg.setAttribute('aria-hidden','true')
    svg.setAttribute('shape-rendering','crispEdges')
    rows.forEach((row,y)=>[...row].forEach((c,x)=>{
      if(colors[c]) svg.insertAdjacentHTML('beforeend','<rect x="'+x+'" y="'+y+'" width="1" height="1" fill="'+colors[c]+'"/>')
    }))
    return svg
  }

  function mountPortal() {
    const root = document.querySelector('body[data-slug="index"] article .markdown-rendered')
    if(!root) { document.body.classList.remove('portal-ready'); return }
    if(root.querySelector('.portal-tabs')) return
    const blocks = [...root.children]
    const position = selector => blocks.findIndex(el => el.querySelector(selector))
    const indices = ['#mllm-family','h3[id$="study-notes"]','h3[id$="model-timelines"]','h3[id$="technical-comparisons"]'].map(position)
    const table = root.querySelector('table:has(th:nth-child(3))')
    const header = document.querySelector('.sidebar.left')
    if(!root.querySelector('img[src*="atlas-banner"]') || !table || indices.some((v,i)=>v<0 || (i && v<=indices[i-1]))) return
    if(!header.querySelector('.portal-git')) header.insertAdjacentHTML('beforeend','<a class="portal-git" href="https://github.com/jingjing12110/Multimodal-AI-Atlas">GitHub ↗</a>')
    if(!header.querySelector('.portal-style')) header.insertAdjacentHTML('beforeend',
      '<button class="portal-style" popovertarget="atlas-panel" aria-label="阅读样式" title="阅读样式">Aa</button>')
    const intro = root.querySelector('blockquote')?.textContent.trim() || ''
    const rows = Array.from(table.tBodies[0].rows)
    const topics = document.createElement('div')
    topics.className = 'portal-topics'
    topics.innerHTML = '<button type="button"><span>MLLM Family<small>'+rows.length+' Notes</small></span><b>↓</b></button><div><span>Post-Training<small>0 Notes</small></span></div><div><span>Multimodal Agents<small>0 Notes</small></span></div>'
    ;[...topics.children].forEach((el,i)=>el.prepend(pixel(sprites[i])))
    const summary = document.createElement('details')
    summary.className = 'portal-summary'
    summary.innerHTML = '<summary>About the Notes · 研究范围与分析维度</summary>'
    const banner = root.querySelector('img[src*="atlas-banner"]')?.closest('.el-p')
    if(!banner) return
    banner.classList.add('portal-banner')
    const tagline = document.createElement('div')
    tagline.className = 'portal-intro'
    tagline.textContent = intro
    for(const el of blocks.slice(0,indices[0])) if(el!==banner) el.remove()
    banner.after(tagline,topics,summary)
    summary.append(...blocks.slice(indices[0]+2,indices[1]).filter(el=>!el.querySelector('#notes-index')))
    blocks[indices[0]].remove()
    blocks[indices[0]+1].remove()
    const nav = document.createElement('div')
    nav.className = 'portal-tabs'
    nav.id = 'mllm-family'
    nav.setAttribute('role','tablist')
    nav.setAttribute('aria-label','MLLM Family')
    summary.after(nav)
    const keys = ['notes-index','timelines','comparisons']
    const panels = []
    const titles = ['Study Notes','Model Timelines','Technical Comparisons']
    const end = blocks.findIndex((el,i)=>i>indices[3] && el.querySelector('h2,#feedback'))
    for(let i=0;i<3;i++) {
      const btn = document.createElement('button')
      btn.id = 'tab-'+keys[i]
      btn.setAttribute('role','tab')
      btn.setAttribute('aria-controls',keys[i])
      btn.textContent = titles[i]
      nav.append(btn)
      const panel = document.createElement('section')
      panel.className = 'portal-panel'
      panel.id = keys[i]
      panel.setAttribute('role','tabpanel')
      panel.setAttribute('aria-labelledby',btn.id)
      const start = indices[i+1]
      blocks[start].replaceWith(panel)
      panel.append(...blocks.slice(start+1,indices[i+2] ?? (end<0?blocks.length:end)))
      panels.push(panel)
      btn.onclick = ()=>select(i)
      btn.onkeydown = e=>{
        const next = {ArrowLeft:(i+2)%3,ArrowRight:(i+1)%3,Home:0,End:2}[e.key]
        if(next===undefined) return
        e.preventDefault()
        select(next)
        nav.children[next].focus()
      }
    }
    function select(i) {
      panels.forEach((panel,j)=>{
        panel.hidden = j!==i
        nav.children[j].setAttribute('aria-selected',j===i)
        nav.children[j].tabIndex = j===i?0:-1
      })
    }
    topics.firstChild.onclick = ()=>{
      select(0)
      nav.scrollIntoView({block:'start'})
      nav.firstChild.focus({preventScroll:true})
    }
    const filters = document.createElement('div')
    filters.className = 'portal-filters'
    filters.innerHTML = '<input type="search" aria-label="搜索笔记索引" placeholder="搜索模型、版本或技术关键词…"><select aria-label="筛选笔记类别"><option value="">全部类别</option><option>开源模型</option><option>研究专题</option><option>闭源模型</option></select><output aria-live="polite"></output>'
    const [input,category,count] = filters.children
    const empty = document.createElement('div')
    empty.className = 'portal-empty'
    empty.innerHTML = '没有匹配的笔记。 <button>清除筛选</button>'
    panels[0].prepend(filters)
    panels[0].append(empty)
    function filter() {
      const terms = input.value.trim().toLowerCase().split(/\s+/)
      let total = 0
      for(const row of rows) {
        const number = Number(row.querySelector('a')?.getAttribute('href').match(/(\d+)-/)?.[1])
        const group = number<=6?1:number<=9?2:3
        row.hidden = !!((category.selectedIndex && group!==category.selectedIndex) ||
          !terms.every(term=>row.textContent.toLowerCase().includes(term)))
        if(!row.hidden) total++
      }
      count.textContent = total+' / '+rows.length+' 篇'
      empty.hidden = total>0
    }
    filters.oninput = filter
    category.onchange = filter
    empty.firstElementChild.onclick = ()=>{input.value='';category.selectedIndex=0;filter();input.focus()}
    filter()
    panels.slice(1).forEach(panel=>panel.querySelectorAll('img').forEach(img=>{
      img.tabIndex = 0
      img.setAttribute('role','button')
      img.title = '点击放大'
      img.onkeydown = e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();img.click()}}
    }))
    const hash = location.hash.slice(1)
    const initial = keys.indexOf(hash)
    select(initial<0?0:initial)
    summary.id='about-the-notes'
    if(hash===summary.id) summary.open=true
    if(initial>=0 || hash===nav.id) nav.scrollIntoView()
    root.classList.add('portal')
    document.body.classList.add('portal-ready')
  }
  document.addEventListener('nav',mountPortal)
  mountPortal()
})()
