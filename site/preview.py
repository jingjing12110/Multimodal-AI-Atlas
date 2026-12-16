from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import sleep
from pathlib import Path
import os, traceback
from atlas import ROOT, ENGINE, SITE, discover, build

def snapshot(root):
    notes=list(discover(root))
    files=[root/'README.md',*notes]
    for folder in [root/'assets', *{root/p.relative_to(root).parts[0] for p in notes}]:
        files.extend(p for p in folder.rglob('*') if p.suffix.lower() in {'.svg','.png','.jpg','.jpeg','.webp','.gif','.avif'})
    files.extend(p for p in SITE.rglob('*') if p.suffix in {'.js','.scss','.css','.yaml'})
    return {str(f):(f.stat().st_mtime_ns,f.stat().st_size) for f in files if f.is_file()}

def serve(root=ROOT,public=ENGINE/'public',port=8765):
    class Atlas(SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(public),**kw)
        def translate_path(self,path):
            file=super().translate_path(path)
            return file+'.html' if os.path.isfile(file+'.html') else file
        def do_GET(self):
            if self.path=='/__atlas_revision':
                self.send_response(200);self.end_headers()
                self.wfile.write(str((public/'index.html').stat().st_mtime_ns).encode())
            else:super().do_GET()
        def end_headers(self):
            self.send_header('Cache-Control','no-store')
            super().end_headers()
        def log_message(self,*a):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Atlas)
    def watch():
        last=None
        while True:
            try:
                now=snapshot(root)
                if now!=last:
                    sleep(.6)
                    if snapshot(root)!=now:continue
                    last=now
                    build(root,public)
            except Exception:traceback.print_exc()
            sleep(.7)
    Thread(target=watch,daemon=True).start()
    print(f'Watching http://127.0.0.1:{port}/',flush=True)
    server.serve_forever()
if __name__=='__main__':serve()
