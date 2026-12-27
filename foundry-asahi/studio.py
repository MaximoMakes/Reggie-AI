"""Foundry desktop webview host. Local files and same-origin requests only."""
from core import *
from controller import diagnosis,operation as action
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import webbrowser,secrets,shutil
TOKEN=secrets.token_hex(32)
class Handler(BaseHTTPRequestHandler):
    def send(self,code,data,mime='application/json'):
        self.send_response(code)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        try:self.end_headers();self.wfile.write(data)
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):pass
    def do_GET(self):
        if self.headers.get('Host')!=self.server.addr:return self.send(403,b'{}')
        files={'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),'/style.css':('style.css','text/css'),'/chat.css':('chat.css','text/css'),'/mark.svg':('mark.svg','image/svg+xml')}
        if self.path not in files:return self.send(404,b'{}')
        p,mime=files[self.path]
        body=(ROOT/'web'/p).read_bytes()
        if self.path=='/':body=body.replace(b'__KEY__',TOKEN.encode())
        self.send(200,body,mime)
    def do_POST(self):
        if self.path!='/api' or self.headers.get('Host')!=self.server.addr or self.headers.get('X-Foundry')!=TOKEN or self.headers.get('Origin')!='http://'+self.server.addr:return self.send(403,b'{}')
        try:
            n=int(self.headers.get('Content-Length','0'));check(0<n<=24*1024*1024,'24 MiB request limit')
            a=json.loads(self.rfile.read(n))
            if a.get('op')=='chat_stream':
                import chat_service
                return chat_service.stream(self,a)
            data=action(a)
            result=json.dumps(data,allow_nan=False).encode()
        except Exception as e:return self.send(400,json.dumps(dict(error=str(e))).encode())
        self.send(200,result)
    def log_message(self,*args):pass
def serve(port=0):
    init()
    import reggie_runner,threading
    threading.Thread(target=reggie_runner.idle_release,daemon=True).start()
    http=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    http.addr='127.0.0.1:'+str(http.server_port)
    url='http://'+http.addr
    print('Foundry is running at '+url,flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open(url)
    if os.getenv('FOUNDRY_SUPERVISED')=='1':
        import threading
        def parent_watch():
            try:sys.stdin.buffer.read(1)
            finally:http.shutdown()
        threading.Thread(target=parent_watch,daemon=True).start()
    try:http.serve_forever(poll_interval=.2)
    finally:http.server_close()
if __name__=='__main__':serve()

