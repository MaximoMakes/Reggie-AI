"""Integration contracts for the two loopback views. No access to user conversations."""
import http.client,json,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
import core as c,studio,conversation as chat,reggie_runner as runner

class Boundary(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        for name,loc in [('DATA',Path(td.name)),('RUNS',Path(td.name)/'runs')]:
            p=patch.object(c,name,loc);p.start();self.addCleanup(p.stop)
        c.init()
        server=studio.ThreadingHTTPServer(('127.0.0.1',0),studio.Handler)
        self.server=server
        server.addr='127.0.0.1:'+str(server.server_port)
        threading.Thread(target=server.serve_forever,kwargs=dict(poll_interval=.05),daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
    def req(self,method,path,secret=None,op=None):
        conn=http.client.HTTPConnection(self.server.addr,timeout=15)
        try:
            args={} if secret is None else {'X-Foundry':secret,'Origin':'http://'+self.server.addr,'Content-Type':'application/json'}
            conn.request(method,path,body=json.dumps(dict(op=op)) if op else None,headers=args)
            r=conn.getresponse()
            return r.status,r.read()
        finally:conn.close()
    def test_views(self):
        with patch.object(studio,'CHAT_ONLY',True):
            code,home=self.req('GET','/')
            self.assertEqual(code,200)
            self.assertIn(b'<title>Reggie Chat</title>',home)
            self.assertIn(studio.CHAT_TOKEN.encode(),home)
            self.assertNotIn(studio.TOKEN.encode(),home)
            for url in ['/app.js','/style.css','/library.css','/fg4.css','/chat.css','/handbook.css','/manual.pdf']:
                self.assertEqual(self.req('GET',url)[0],404)
            self.assertEqual(self.req('GET','/chat-app.js')[0],200)
            for op in ('status','gpu','fg4_live','fg4_dialogue_reports','fg4_dialogue_compare','fg4_chat_reports','library_languages','chat_list','chat_correct','open_chat','chat_stream'):
                self.assertEqual(self.req('POST','/api',studio.CHAT_TOKEN,op)[0],403)
            self.assertEqual(self.req('POST','/api',studio.TOKEN,'status')[0],403)
            self.assertEqual(self.req('POST','/api',studio.CHAT_TOKEN,'desk_start')[0],200)
            status,data=self.req('POST','/api',studio.CHAT_TOKEN,'desk_models')
            self.assertEqual(status,200)
            listing=json.loads(data)
            self.assertEqual(set(listing),{'models','model'})
            self.assertTrue(all(set(m)=={'id','name','digest'} for m in listing['models']))
        with patch.object(studio,'CHAT_ONLY',False):
            self.assertIn(studio.TOKEN.encode(),self.req('GET','/')[1])
            self.assertIn(b'.guide-list',self.req('GET','/handbook.css')[1])
            self.assertTrue(self.req('GET','/manual.pdf')[1].startswith(b'%PDF-'))
            self.assertIn(studio.CHAT_TOKEN.encode(),self.req('GET','/chat')[1])
            self.assertEqual(self.req('POST','/api',studio.CHAT_TOKEN,'status')[0],403)
