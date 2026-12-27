"""Isolated runtime, streaming and chat regression tests."""
import json,unittest,threading,tempfile,http.client,os
from unittest.mock import patch
from pathlib import Path
import core as c,reggie_runner as rr,runner_server,chat_service as chat,jobs,practice
import torch
class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        for mod in (c,jobs):
            for k,v in [('DATA',self.root),('RUNS',self.root/'runs')]:
                ctx=patch.object(mod,k,v);ctx.start();self.addCleanup(ctx.stop)
        c.init();chat.init()
        self.req=dict(model='sequence-632',question='What is the current value for Ara?',
            notes='Ara recorded 21.50 kPa.\nFor Ara, the change to 42.00 kPa was approved.',request='test-123456789')
        self.body=dict(model='unit',messages=[dict(role='user',content=self.req['notes']+'\n'+self.req['question'])])
        self.addCleanup(rr.ENGINE.release)
    def post(self,**kw):
        return list(chat.events(dict(self.req,**kw)))[-1]['thread']
    def test_model_types(self):
        models=rr.available()
        self.assertEqual(len([m for m in models if m['source']=='included']),16)
        for n in ('context-631','revision-631','sequence-631'):
            self.assertTrue(rr.inspect(rr.resolve(n))['verified'])
        with self.assertRaises(ValueError):rr.resolve('../unauthorized.reggie')
    def test_history_version_and_forks(self):
        a=self.post();self.assertEqual(a['items'][-1]['content'],'Ara recorded 42.00 kPa.')
        b=self.post(id=a['id'],version=1,notes='',question='What did Ara record first?')
        self.assertEqual(len(b['items']),4)
        with self.assertRaises(ValueError):self.post(id=a['id'],version=1)
        fork=self.post(id=b['id'],version=2,branch=0,notes=self.req['notes'].replace('was approved','was not approved'))
        self.assertNotEqual(fork['id'],a['id']);self.assertEqual(fork['items'][1]['content'],'Ara recorded 21.50 kPa.')
        self.assertEqual(len(chat.read(a['id'])['items']),4)
        other=chat.action(dict(op='chat_rename',title='Archive',id=b['id'],version=2))
        self.assertEqual(other['title'],'Archive')
        with self.assertRaises(ValueError):chat.action(dict(op='chat_delete',id=b['id'],version=3))
        chat.action(dict(op='chat_delete',id=b['id'],version=3,confirm=True))
        self.assertEqual(len(chat.summary()['chats']),1)
    def test_no_auto_training(self):
        a=self.post()
        self.assertEqual(chat.export_examples('writer'),[])
        request=dict(op='chat_correct',id=a['id'],at=1,answer='Ara recorded 42.00 kPa.')
        with self.assertRaises(ValueError):chat.action(request)
        with self.assertRaises(ValueError):chat.action(dict(request,answer='Ara recorded 52.00 kPa.',checked=True))
        self.assertFalse(chat.action(dict(request,checked=True))['duplicate'])
        self.assertTrue(chat.action(dict(request,checked=True))['duplicate'])
        self.assertEqual(len(chat.export_examples('writer')),1)
        self.assertEqual(practice.history(),[])
    def test_review_queue(self):
        import triage
        x = self.req['notes']+'\n'+self.req['question']
        other = self.req['notes']+'\nWhat did Ara record first?'
        report=chat.action(dict(op='chat_queue',raw='\n\n'.join([x,other,x])))
        self.assertEqual(report['duplicates'],1)
        self.assertEqual(len(report['rows']),2)
        self.assertEqual(len(report['rows'][0]['predictions']),3)
        self.assertFalse(chat.summary()['chats'])
        self.assertFalse(chat.export_examples('writer'))
        with self.assertRaises(ValueError):triage.parse('{"question":"Q","answer":"A","evidence":["e"]}')
        with self.assertRaises(ValueError):triage.parse('password=abc\nWho?')
        with self.assertRaises(ValueError):triage.parse('\n\n'.join([x]*129))
        # No label access. Reordering inputs leaves ranking unchanged.
        clean=triage.rank([dict(r,target='ignore') for r in triage.parse(other+'\n\n'+x)])
        self.assertEqual([r['key'] for r in report['rows']],[r['key'] for r in clean['rows']])
    def test_reserve_diagnostics(self):
        import triage_probe
        for r in (c.read(c.ROOT/'evidence/curriculum-raw.json')['cases']['new'][0],triage_probe.cases()[0]):
            self.assertIn(practice.notes_key(r),practice.standard()[-1])
    def test_stop(self):
        active=chat.events(self.req)
        self.assertIn('delta',next(active));chat.action(dict(op='chat_stop',id=self.req['request']))
        self.assertEqual(list(active)[-1]['thread']['items'][1]['meta']['stop'],'cancelled')
        self.assertFalse(rr.ENGINE.lock.locked())
    def test_import(self):
        import shutil
        path=self.root/'Test.Reggie';shutil.copyfile(rr.resolve('revision-632'),path)
        d=rr.register(str(path));self.assertEqual(c.digest(rr.resolve(d['id'])),c.digest(path))
        rr.resolve(d['id']).write_bytes(b'bad')
        with self.assertRaises(ValueError):rr.resolve(d['id'])
        path.write_bytes(b'bad')
        with self.assertRaises(ValueError):rr.register(str(path))
    def test_token_limit(self):
        a=list(rr.ENGINE.stream(dict(self.body,model='context-631',max_tokens=1)))
        self.assertEqual(a[-1]['done']['completion_tokens'],1)
        self.assertEqual(a[-1]['done']['stop'],'length')
        with self.assertRaises(ValueError):rr.validate(dict(self.body,max_tokens=-1))
        with self.assertRaises(ValueError):rr.fields([dict(role='user',content='No readings')])
    def test_api(self):
        server=runner_server.create(rr.resolve('sequence-632'),0,'unit','cpu','localtest')
        threading.Thread(target=server.serve_forever,daemon=True).start()
        def send(path,body=None,secret='localtest'):
            cn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=20)
            try:
                cn.request('POST' if body else 'GET',path,json.dumps(body) if body else None,headers={'Authorization':'Bearer '+secret})
                r=cn.getresponse();return r.status,r.read().decode()
            finally:cn.close()
        try:
            self.assertEqual(send('/v1/models',secret='wrong')[0],401)
            self.assertEqual(json.loads(send('/v1/models')[1])['data'][0]['id'],'unit')
            p='/v1/chat/completions'
            self.assertEqual(send(p,dict(self.body,model='bad'))[0],400)
            normal=json.loads(send(p,self.body)[1])
            raw=send(p,dict(self.body,stream=True,stream_options={'include_usage':True}))[1]
            self.assertTrue(raw.endswith('data: [DONE]\n\n'))
            frames=[json.loads(s[6:]) for s in raw.splitlines() if s.startswith('data: {')]
            self.assertEqual(frames[-1]['usage'],normal['usage'])
            streamed=''.join(v['delta'].get('content','') for fr in frames for v in fr['choices'])
            self.assertEqual(normal['choices'][0]['message']['content'],streamed)
            self.assertEqual(streamed,'Ara recorded 42.00 kPa.')
        finally:server.shutdown();server.server_close()
    def test_prefix(self):
        ids,n=rr.prefix([dict(role='user',content='one '*180),dict(role='assistant',content='yes'),dict(role='user',content='Tell me')],30)
        self.assertEqual(n,2)
        self.assertEqual(c.TOK.decode(ids)[0],'User: Tell me\nReggie:')
    def test_incremental(self):
        from network import ReggieV4Torch
        from fast_decode import KV
        torch.manual_seed(811);model=ReggieV4Torch(2048,256,2,8,1024,64,0.).eval()
        with torch.inference_mode():
            cache=KV(model,10);ids=[1,17,30,450]
            torch.testing.assert_close(cache.advance(ids),model(torch.tensor([ids]))[0,-1],atol=0.0001,rtol=1e-4)
            for i in [3,450,98]:
                ids.append(i);torch.testing.assert_close(cache.advance([i]),model(torch.tensor([ids]))[0,-1],atol=0.0001,rtol=1e-4)
    def test_packed(self):
        from fast_decode import native,PackedLinear
        import rt2,numpy as np
        if not native():self.skipTest('no packed backend')
        rng=np.random.default_rng(23)
        for bits in (4,8):
            for batch in (1,3,8,11):
                codec=f'q{bits}g32'
                matrix=rng.normal(size=(17,128)).astype('f')
                blob=rt2.pack(matrix,codec);bias=torch.randn(17)
                layer=PackedLinear(blob,[17,128],bits,bias)
                x=torch.randn(1,batch,128)
                expect=torch.nn.functional.linear(x,torch.from_numpy(rt2.unpack(blob,[17,128],codec).copy()),bias)
                torch.testing.assert_close(layer(x),expect,rtol=2e-5,atol=2e-5)
if __name__=='__main__':unittest.main()

