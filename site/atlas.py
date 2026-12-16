from pathlib import Path
import html, json, os, re, shutil, subprocess, tempfile, sys, hashlib
from urllib.parse import unquote, urlsplit
from layout import properties, timeline

SITE=Path(__file__).resolve().parent
ROOT=SITE.parent
ENGINE=ROOT/'website'
EXCLUDED={'website','site','backup','private','node_modules','assets','templates'}
NAMES=['LLaVA','Qwen-VL','InternVL','MiniCPM-V','Molmo','Gemma','统一理解与生成','原生多模态','多模态推理','Claude','GPT','Gemini']
GROUPS=['开源模型家族','研究专题','闭源模型系列','其他多模态笔记']
def discover(root):
    for folder in sorted(root.iterdir(),key=lambda f:(f.name!='MLLM-family',f.name)):
        if not folder.is_dir() or folder.is_symlink() or folder.name.startswith('.') or folder.name.lower() in EXCLUDED: continue
        for p in sorted(folder.rglob('*.md')):
            if p.name.lower() in ('readme.md','00-overview.md','index.md'): continue
            if any(x.startswith('.') or x.lower() in EXCLUDED for x in p.relative_to(folder).parts): continue
            if p.is_symlink() or not p.resolve().is_relative_to(folder): continue
            yield p

def slug(s):
    return re.sub(r'[^\w-]+','-',s.lower()).strip('-') or 'note'

def homepage(root, dest, readme, paths, groups):
    """Keep the README layout, translating repository paths to Quartz URLs."""
    body = re.sub(r'<!--.*?-->', '', readme, flags=re.S)
    body = re.sub(r'</?div(?: align="center")?>', '', body)
    body = re.sub(r'<a name="([\w-]+)"></a>', r'<span id="\1"></span>\n', body)
    body = re.sub(r'<img src="([^"]+)"[^>]*alt="([^"]+)"[^>]*>',
                  lambda m: f'![{html.unescape(m[2])}]({m[1]})', body)
    body = re.sub(r'^🌐 .*Read Online.*$', '🌐 **[Read Online · 在线阅读 ↓](#notes-index)**',
                  body, flags=re.M)
    body = body.replace('### 📝 Study Notes', '<span id="notes-index"></span>\n\n### 📝 Study Notes')
    body = body.replace('](LICENSE)', '](https://github.com/jingjing12110/Multimodal-AI-Atlas/blob/HEAD/LICENSE)')
    linked = set()

    def link(match):
        url = urlsplit(match[2])
        if url.scheme or url.netloc or not url.path:
            return match[0]
        target = (root / unquote(url.path)).resolve()
        if target in paths:
            linked.add(paths[target])
            path = paths[target] + '.md'
        elif target.suffix.lower() == '.md':
            # Do not publish links to notes marked publish: false.
            return match[1].strip('![]')
        elif match[1].startswith('!'):
            rel = target.relative_to(root.resolve())
            if 'assets' not in rel.parts or target.suffix.lower() not in {'.svg','.png','.webp','.jpg','.jpeg','.gif','.avif'}:
                raise ValueError(f'Invalid README image: {target}')
            path = (Path('assets') / 'home' / rel).as_posix()
            (dest/path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, dest/path)
        else:
            return match[0]
        return f'{match[1]}({path}' + ('#' + url.fragment if url.fragment else '') + ')'

    body = re.sub(r'(!?\[[^\]\n]+\])\(([^()\n]+)\)', link, body)
    extra = []
    for group, items in groups.items():
        remaining = [item for key, item in items if key not in linked]
        if remaining:
            extra.extend(['## '+group, '\n'.join(remaining)])
    if extra:
        before, marker, after = body.partition('## 📄 License')
        body = before + '\n\n'.join(extra) + '\n\n' + marker + after
    return '---\ntitle: Multimodal AI Atlas\n---\n\n' + body.strip() + '\n'


def stage(root,dest):
    readme=(root/'README.md').read_text()
    groups={}; blocks={}; records={}; paths={}
    for p in discover(root):
        folder=p.relative_to(root).parts[0]
        primary=folder=='MLLM-family'
        key=slug('-'.join(p.relative_to(root/folder if primary else root).with_suffix('').parts))
        if not key.isascii(): key='note-'+hashlib.sha256(str(p.relative_to(root)).encode()).hexdigest()[:14]
        if key in records or key in ('index','404'):raise ValueError('Duplicate page: '+key)
        raw=p.read_text(encoding='utf-8-sig')
        front=re.match(r'^---\n(.*?)\n---[ \t]*(?:\n|$)',raw,re.S)
        meta=front[1] if front else ''
        if re.search(r'(?im)^publish:\s*false\s*$',meta): continue
        body=raw[front.end():].strip() if front else raw.strip()
        title_match=re.match(r'^#\s+([^\n]+)',body)
        title=title_match[1] if title_match else p.stem
        if not title_match:body='# '+title+'\n\n'+body
        num=re.match(r'^(\d+)-',p.stem)
        i=int(num[1]) if num else 0
        label=f'{i:02}　{NAMES[i-1]}' if primary and 1<=i<=12 else title
        section=GROUPS[0 if 1<=i<=6 else 1 if 7<=i<=9 else 2 if 10<=i<=12 else 3] if primary else {'post-training':'Post-Training'}.get(folder,folder)
        desc=next((l.split('|')[-2].strip().replace(chr(96),'') for l in readme.splitlines() if l.startswith('|') and p.relative_to(root).as_posix() in l),'')
        groups.setdefault(section,[]).append((key, f'- [{label}]({key}.md)　{desc}'))
        records[key]=(p,folder,label,meta,body)
        paths[p.resolve()]=key
    if not records:raise ValueError('No publishable notes')
    keys=list(records)
    for n,(key,(p,folder,label,meta,body)) in enumerate(records.items()):
        panels=[]
        if meta:
            panels.append(properties(meta))
            body=body.replace('\n','\n\nATLASBLOCK0END\n',1) if '\n' in body else body+'\n\nATLASBLOCK0END'
        def convert(m):
            panels.append(timeline(m))
            return f'ATLASBLOCK{len(panels)-1}END'
        body=re.sub(r'```mermaid\ntimeline\n(.*?)```',convert,body,flags=re.S)
        def resolve(url):
            u=urlsplit(url)
            if u.scheme or u.netloc or not u.path:return url
            target=(p.parent/unquote(u.path)).resolve()
            if target in paths:return paths[target]+'.md'+('#'+u.fragment if u.fragment else '')
            if target.suffix.lower() not in {'.svg','.png','.webp','.jpg','.jpeg','.gif','.avif'}:return url
            if not target.is_relative_to(root/folder) or not target.is_file(): raise ValueError(f'{p}: missing or invalid image {url}')
            rel=Path('assets')/key/(hashlib.sha1(str(target.relative_to(root)).encode()).hexdigest()[:12]+target.suffix.lower())
            (dest/rel).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(target,dest/rel)
            return rel.as_posix()
        body=re.sub(r'(<img\b[^>]*?\bsrc=["\x27])([^"\x27]+)',lambda m:m[1]+resolve(m[2]),body)
        body=re.sub(r'(\]\()([^()\n]+)(\))',lambda m:m[1]+resolve(m[2])+m[3],body)
        body=re.sub(r'!\[\[([^\]|]+)(?:\|(\d+))?\]\]',lambda m:'<img src="'+resolve(m[1])+'"'+(' width="'+m[2]+'"' if m[2] else '')+'>',body)
        def wiki(m):
            name=m[1]
            t=(p.parent/(name if name.endswith('.md') else name+'.md')).resolve()
            return '[['+paths[t]+(m[2] or '')+'|'+(m[3] or name)+']]' if t in paths else m[0]
        body=re.sub(r'(?<!!)\[\[([^\]|#]+)(#[^\]|]+)?(?:\|([^\]]+))?\]\]',wiki,body)
        nav='   ·   '.join(f'[{records[keys[j]][2]}]({keys[j]}.md)' for j in (n-1,n+1) if 0<=j<len(keys))
        date=re.search(r'(?m)^updated: *(\d{4}-\d\d-\d\d)',meta)
        head='---\ntitle: '+json.dumps(label,ensure_ascii=False)+'\n'+('modified: '+date[1]+'\n' if date else '')+'---\n\n'
        (dest/(key+'.md')).write_text(head+body+'\n\n---\n\n'+nav+'\n')
        blocks[key]=panels
    (dest/'index.md').write_text(homepage(root, dest, readme, paths, groups))
    return blocks

def build(root=ROOT,public=ENGINE/'public'):
    env=os.environ.copy()
    runtime=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin'
    if (runtime/'node').exists(): env['PATH']=str(runtime)+':'+env['PATH']
    def run(*args):subprocess.run(args,cwd=ENGINE,env=env,check=True)
    for name in ('atlas-bridge.css','things.css','things.LICENSE','latte.css','latte.LICENSE','build.mjs'):
        (ENGINE/'themes').mkdir(exist_ok=True)
        shutil.copyfile(SITE/'themes'/name,ENGINE/'themes'/name)
    shutil.copyfile(SITE/'custom.scss',ENGINE/'quartz/styles/custom.scss')
    cfg=(SITE/'quartz.config.yaml').read_text()
    base=env.get('ATLAS_BASE','localhost:8765').removeprefix('https://').rstrip('/')
    (ENGINE/'quartz.config.yaml').write_text(cfg.replace('localhost:8765',base))
    with tempfile.TemporaryDirectory(prefix='atlas-stage-',dir=ENGINE) as tmp:
        stage_dir=Path(tmp); dest=stage_dir/'input';dest.mkdir()
        blocks=stage(root,dest)
        out=stage_dir/'output'
        run('node','quartz/bootstrap-cli.mjs','build','--concurrency=1','-d',str(dest.relative_to(ENGINE)),'-o',str(out.relative_to(ENGINE)))
        shutil.copyfile(SITE/'atlas.js',out/'atlas.js')
        index=out/'static/contentIndex.json'
        data=json.loads(index.read_text())
        for key,panels in blocks.items():
            page=out/(key+'.html')
            s=page.read_text()
            for j,block in enumerate(panels):
                token=f'ATLASBLOCK{j}END'
                if f'<p>{token}</p>' not in s:raise ValueError(f'{key}: {token}')
                s=s.replace(f'<p>{token}</p>',block)
                plain=html.unescape(re.sub(r'<[^>]+>', ' ',block))
                data[key]['content']=data[key]['content'].replace(token,' '.join(plain.split()))
            page.write_text(s)
        index.write_text(json.dumps(data,ensure_ascii=False))
        for page in [*out.glob('*.html'),*out.glob('*.xml')]:
            s=re.sub(r'ATLASBLOCK\d+END','',page.read_text())
            page.write_text(s.replace('</head>','<script defer data-persist="true" src="./atlas.js"></script></head>'))
        shutil.copytree(SITE/'atlas-fonts',out/'atlas-fonts')
        run('node','themes/build.mjs',str(out))
        shutil.copyfile(SITE/'themes/atlas-bridge.css',out/'themes/atlas-bridge.css')
        if not (out/'index.html').is_file():raise ValueError('Missing homepage')
        public.parent.mkdir(parents=True,exist_ok=True)
        if public.exists():public.rename(stage_dir/'old')
        try:out.rename(public)
        except Exception:
            if (stage_dir/'old').exists():(stage_dir/'old').rename(public)
            raise
    print(f'Atlas: {len(blocks)} notes built.',flush=True)

if __name__=='__main__':build()
