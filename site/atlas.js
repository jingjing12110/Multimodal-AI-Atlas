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
