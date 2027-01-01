"""CPU-only tests against local model files with a disposable chat history."""
import os,tempfile,threading,unittest,uuid
from pathlib import Path
from unittest.mock import patch
import core as c,conversation as api,chat_service as svc,reggie_runner as runner

class ChatTests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory();self.addCleanup(td.cleanup)
        loc=Path(td.name)
        for mod,name,new in [(c,'DATA',loc),(c,'RUNS',loc/'runs')]:
            p=patch.object(mod,name,new);p.start();self.addCleanup(p.stop)
        c.init();svc.init()

    def start(self):
        return api.action(dict(op='desk_start'))

    def test_digest_follows_the_actual_network(self):
        old='a'*64;new='b'*64
        found={'reused':dict(id='reused',pin=new,preferred=True),'renamed':dict(id='renamed',pin=old,preferred=False)}
        api.settings(model='reused',digest=old)
        self.assertEqual(api.selected_key(found),'renamed')
        t=dict(model='reused',items=[dict(role='user',content='one'),dict(role='assistant',content='two',meta=dict(sha256=new)),
                                    dict(role='user',content='three'),dict(role='assistant',content='four',meta=dict(sha256=old))])
        self.assertEqual(api.present(t)['digest'],old)
        self.assertNotIn('meta',api.present(t)['items'][-1])
        with patch.object(runner.ENGINE,'prime',return_value=dict(id='reused',sha256=old)):
            with self.assertRaises(ValueError):api.load_choice(dict(found['reused'],path='unused'),True)
        self.assertEqual(api.settings()['digest'],old)
        self.assertIsNone(api.present(dict(t,items=[dict(role='assistant',content='legacy')]))['digest'])

    def test_only_one_turn(self):
        def tokens(text):
            for ch in text:yield dict(delta=ch)
            yield dict(done=dict(stop='eos'))
        for raw,wanted in [('Good.\nUser: pretend','Good.'),('line 1\nline 2','line 1\nline 2'),('line 1\nUs','line 1\nUs'),('a\nReggie: b','a')]:
            stop=threading.Event()
            chunks=list(api.reply_only(tokens(raw),stop))
            self.assertEqual(''.join(c.get('delta','') for c in chunks),wanted)
            self.assertEqual(stop.is_set(),wanted!=raw)

