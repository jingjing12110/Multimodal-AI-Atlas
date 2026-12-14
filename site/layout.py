import re
from html import escape

def properties(meta):
 fields={}
 for line in meta.strip().splitlines():
  if line.startswith('  - '):
   fields[key].append(line[4:])
  elif line.strip():
   key, value=line.split(':',1)
   fields[key]=[value.strip()] if value.strip() else []
 def value(k):
  return ' · '.join(escape(x) for x in fields[k])
 main=''.join(f'<span>{value(k)}</span>' for k in ['family','years','updated'] if k in fields)
 rows=''.join(f'<dt>{escape(k)}</dt><dd>{value(k)}</dd>' for k in fields)
 return f'<details class="props"><summary>笔记属性{main}</summary><dl>{rows}</dl></details>'

def timeline(m):
 lines=m[1].strip().splitlines()
 title=escape(lines[0].strip().removeprefix('title '))
 rows=[]
 for l in lines[1:]:
  if not l.strip():continue
  date,model,*rest=map(escape,l.strip().split(' : '))
  rows.append(f'<li><time>{date}</time><div><b>{model}</b>　{" · ".join(rest)}</div></li>')
 return f'<section class="versions"><header>{title}</header><ol>{"".join(rows)}</ol></section>'
