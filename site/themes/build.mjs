import fs from 'node:fs'
import {convertTheme} from '@quartz-themes/core'
fs.mkdirSync(process.argv[2] + '/themes',{recursive:true})
for(const id of ['things','latte']){
 const themeCss=fs.readFileSync('themes/'+id+'.css','utf8')
 const r=convertTheme({themeCss,themeFonts:false,styleSettings:{},snippets:[]})
 const css=r.main+'\n'+(r.raw||'')
 fs.writeFileSync(process.argv[2] + '/themes/'+id+'.css',css)
 fs.copyFileSync('themes/'+id+'.LICENSE',process.argv[2] + '/themes/'+id+'.LICENSE')
 console.log(id,css.length,css.match(/@import[^;]+;/g)?.length)
}
