"""Loopback OpenAI-style chat endpoints for one explicit local model."""
import os,sys,time,json,secrets,hmac,uuid,threading,re
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import reggie_runner as rr
import core as c

def usage(m):
    return dict(prompt_tokens=m['prompt_tokens'],completion_tokens=m['completion_tokens'],
                total_tokens=m['prompt_tokens']+m['completion_tokens'])
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send_json(self,status,value):
        body=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
        self.end_headers();self.wfile.write(body)
    def allowed(self):
        srv=self.server
        auth=self.headers.get('Authorization','').encode()
        valid=self.headers.get('Host') in ('127.0.0.1:'+str(srv.server_port),'localhost:'+str(srv.server_port))
        if not valid or self.headers.get('Origin') or not hmac.compare_digest(auth,('Bearer '+srv.key).encode()):
            self.send_json(401,dict(error=dict(message='Local bearer key required')));return False
        return True
    def do_GET(self):
        if not self.allowed():return
        if self.path=='/v1/models':
            self.send_json(200,dict(object='list',data=[dict(id=self.server.alias,object='model',owned_by='local',created=0)]))
        elif self.path=='/health':self.send_json(200,dict(status='ok',loaded=rr.ENGINE.net is not None))
        else:self.send_json(404,dict(error=dict(message='Unknown endpoint')))
    def do_POST(self):
        if not self.allowed():return
        if self.path!='/v1/chat/completions':return self.send_json(404,dict(error=dict(message='Unknown endpoint')))
        started=False
        def sse(data):
            msg=data if isinstance(data,str) else json.dumps(data,ensure_ascii=False)
            self.wfile.write(('data: '+msg+'\n\n').encode());self.wfile.flush()
        try:
            size=int(self.headers.get('Content-Length','0'))
            c.check(0<size<=1048576,'Use a request up to 1 MiB')
            req=json.loads(self.rfile.read(size));c.check(isinstance(req,dict),'Use a JSON object')
            c.check(req.get('model')==self.server.alias,'Use the model from /v1/models')
            c.check(not req.get('stop'),'Custom stop strings are not supported')
            c.check(req.get('top_p',1) in (1,1.0,None),'Only top_k sampling is supported')
            if 'max_completion_tokens' in req:req['max_tokens']=req['max_completion_tokens']
            req['device']=self.server.device
            stream=req.get('stream',False);c.check(isinstance(stream,bool),'Expected stream boolean')
            base=dict(model=req['model'],created=int(time.time()),id='chatcmpl-'+uuid.uuid4().hex)
            output='';last=None
            def frame(delta,finish=None):
                sse(dict(**base,object='chat.completion.chunk',choices=[dict(index=0,delta=delta,finish_reason=finish)]))
            results=rr.ENGINE.stream(req,file=self.server.model_file)
            try:
                for e in results:
                    if stream and not started:
                        self.send_response(200);self.send_header('Content-Type','text/event-stream; charset=utf-8')
                        self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers()
                        started=True;frame(dict(role='assistant',content=''))
                    if 'done' in e:last=e['done']
                    else:
                        output+=e['delta']
                        if stream:frame(dict(content=e['delta']))
            finally:results.close()
            finish='stop' if last['stop']=='eos' else 'length'
            if stream:
                frame({},finish)
                if (req.get('stream_options') or {}).get('include_usage'):
                    sse(dict(**base,object='chat.completion.chunk',choices=[],usage=usage(last)))
                sse('[DONE]')
            else:self.send_json(200,dict(**base,object='chat.completion',choices=[dict(index=0,
                    message=dict(role='assistant',content=output),finish_reason=finish)],usage=usage(last)))
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as exc:
            err=dict(error=dict(type='invalid_request_error',message=str(exc)[:400]))
            if started:sse(err);sse('[DONE]')
            else:self.send_json(409 if 'busy' in str(exc) else 400,err)
def create(path,port,alias,device,key):
    c.check(0<=port<65536 and re.fullmatch(r'[-\w.]{1,80}',alias) and key,'Invalid port, alias or key')
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.alias=alias;server.key=key;server.device=device;server.model_file=path
    return server
def serve(path,port,alias,device):
    c.DATA.mkdir(exist_ok=True,parents=True)
    rr.inspect(path)
    key=os.getenv('REGGIE_API_KEY') or secrets.token_urlsafe(32)
    server=create(path,port,alias,device,key)
    print(f'Local base URL  http://127.0.0.1:{server.server_port}/v1\nModel  {alias}',flush=True)
    if not os.getenv('REGGIE_API_KEY'):print('Session key  '+key,flush=True)
    threading.Thread(target=rr.idle_release,daemon=True).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

