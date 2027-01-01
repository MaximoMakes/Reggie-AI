"""No real messages or models are used by these tests."""
import tempfile,unittest,uuid
from pathlib import Path
from unittest.mock import patch
import core as c,conversation as chat,chat_service as service,conversation_extras as ext

class Extras(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        for patcher in (patch.object(c,'DATA',root),patch.object(c,'RUNS',root/'runs'),
                        patch.object(chat,'choice',return_value=dict(id='model',context=1024,path='fake',pin='pin'))):
            patcher.start()
            self.addCleanup(patcher.stop)
        c.init();service.init()
        self.items=[dict(role='user',content='Original prompt'),dict(role='assistant',content='Original answer',
                    meta=dict(surface='conversation',sha256='pin',kind='FG4')),
                    dict(role='user',content='Find this text [abc]'),dict(role='assistant',content='Second answer',
                    meta=dict(surface='conversation',sha256='pin',kind='FG4'))]
        service.store(dict(id='thread',title='Morning',model='model',version=0,items=self.items))
        self.a=dict(op='desk_retry',id='thread',request=uuid.uuid4().hex,branch=0,version=1,model='model',digest='pin')

    def test_title_and_message_open_latest_match(self):
        service.store(dict(id='thread',title='Original prompt',model='model',version=1,items=self.items))
        self.assertEqual(ext.search(dict(op='desk_search',query='original')),
                         [dict(id='thread',index=1,snippet='Original answer')])

    def test_chat_only_literal_search(self):
        for name,attr in [('lab',dict(surface='lab',kind='FG4')),('older',dict(kind='writer'))]:
            service.store(dict(id=name,title='Morning',model='other',version=0,items=[
                self.items[0],dict(role='assistant',content='Find this text [abc]',meta=attr)]))
        def find(q):return ext.search(dict(op='desk_search',query=q))
        self.assertEqual(find('morning'),[dict(id='thread')])
        self.assertEqual(find('[ABC]'),[dict(id='thread',index=2,snippet='Find this text [abc]')])
        self.assertEqual(find('.*'),[])
        with self.assertRaises(ValueError):find('  ')
        with self.assertRaises(ValueError):find('x'*161)

    def generate(self,reply,reason='eos'):
        def engine(cfg,stop,file,pin):
            self.assertEqual(cfg['messages'],[self.items[0]])
            self.assertEqual((file,pin),('fake','pin'))
            self.assertGreater(cfg['temperature'],0)
            self.assertNotIn('notes',cfg)
            yield dict(delta=reply)
            yield dict(done=dict(kind='FG4',model='model',sha256=pin,stop=reason))
        with patch.object(chat.runner.ENGINE,'stream',side_effect=engine):
            output=list(ext.retry(self.a))
        self.assertFalse(service.requests)
        self.assertEqual(service.read('thread')['items'],self.items)
        return output[-1]

    def test_branch_without_future_or_prior_answer(self):
        thread=self.generate('A different answer.\nUser: fake prompt')['thread']
        self.assertNotEqual(thread['id'],'thread')
        self.assertEqual(len(thread['items']),2)
        self.assertEqual(thread['items'][-1]['content'],'A different answer.')
        self.assertEqual(len(chat.history()),2)
        self.assertFalse(service.summary()['chats'])

    def test_cancelled_or_same_does_not_duplicate(self):
        self.assertEqual(self.generate('Original answer'),dict(unchanged=True))
        self.assertEqual(self.generate('unfinished','cancelled'),dict(cancelled=True))
        self.assertEqual(len(chat.history()),1)

    def test_stale_branch_and_unexpected_fields(self):
        for extra in (dict(version=0),dict(branch=-1),dict(branch=1),dict(branch=4),dict(branch=True),
                      dict(question='hidden'),dict(notes='hidden'),dict(temperature=1),dict(device='cuda')):
            with self.assertRaises(ValueError):list(ext.retry(dict(self.a,**extra)))
        self.assertEqual(len(chat.history()),1)

if __name__=='__main__':unittest.main()
