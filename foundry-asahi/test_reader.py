"""Reader 1.1 tests run on CPU in a private temporary project."""
import unittest,json,shutil,tempfile,threading
from pathlib import Path
from unittest.mock import patch
import core as c,chat_service as chat,diagnostics as health,reggie_runner as rr,reader,writer,practice,jobs,torch
class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model=writer.load_model(rr.resolve('reader-631'))
        cls.place=dict(evidence=["Juno's station is Pine Lake.","Nova's station is Bay Ridge.","Juno's team is Ruby."],question="What is Juno's station?")
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        for module in [c,jobs]:
            for attr,value in [('DATA',self.root),('RUNS',self.root/'runs')]:
                scope=patch.object(module,attr,value)
                scope.start();self.addCleanup(scope.stop)
        self.addCleanup(rr.ENGINE.release)
        c.init();chat.init()
    def stream(self,row,**kw):
        a=dict(messages=[dict(role='user',content='\n'.join(row['evidence']+[row['question']]))],**kw)
        chunks=list(rr.ENGINE.stream(a))
        return ''.join(v.get('delta','') for v in chunks),chunks[-1]['done']
    def test_reader_file_and_integrity(self):
        path=self.root/'new.Reggie'
        shutil.copyfile(rr.resolve('reader-631'),path)
        info=rr.register(str(path))
        self.assertEqual(info['architecture'],'FoundryWriter6')
        self.assertTrue(next(m['reader'] for m in rr.available() if m['id']==info['id']))
        self.assertEqual(self.stream(self.place,model=info['id'])[0],'Pine Lake.')
        rr.resolve(info['id']).write_bytes(b'invalid')
        with self.assertRaises(ValueError):rr.resolve(info['id'])
        result=health.check(True)
        self.assertFalse(result['ok'])
        self.assertIn('Imported model changed',result['rows'][-1]['detail'])
    def test_batch_and_stream(self):
        rows=[self.place,dict(self.place,question="What is Juno's team?"),
              dict(self.place,evidence=self.place['evidence'][::-1])]
        answers=reader.generate(self.model,rows)
        for r,batched,expected,pos in zip(rows,answers,['Pine Lake.','Ruby.','Pine Lake.'],[[1],[3],[3]]):
            reply,meta=self.stream(r)
            self.assertEqual((reply,meta['copied_lines'],meta['stop']),(expected,pos,'eos'))
            self.assertEqual((batched['reply'],batched['copied_lines']),(reply,pos))
            self.assertEqual(reader.generate(self.model,[r])[0],batched)
    def test_definition_changes_reply(self):
        lines=['Mika recorded 17.40 kg.','The change to 26.90 kg for Mika was zuno.']
        for word,n in [('accepted','26.90'),('declined','17.40')]:
            row=dict(evidence=lines+['Zuno means '+word+'.'],question='What is the current reading for Mika?')
            self.assertEqual(self.stream(row)[0],'Mika recorded '+n+' kg.')
    def test_compare_is_transient(self):
        req=dict(op='chat_compare',left='reader-631',right='sequence-632',notes='\n'.join(self.place['evidence']),question=self.place['question'])
        results=chat.action(req)
        self.assertEqual([x['reply'] for x in results],['Pine Lake.','Unknown.'])
        with self.assertRaises(ValueError):chat.action(dict(req,right='reader-631'))
        self.assertFalse(chat.summary()['chats'])
        self.assertFalse(practice.history())
    def test_frozen_inputs_and_target_restrictions(self):
        rows=c.read(c.ROOT/'evidence/reader-raw.json')['inputs']
        rows['field']=c.read(c.ROOT/'evidence/reader-field.json')['inputs']
        for suite in ['explained','challenge','manual','fresh','field']:
            for r in rows[suite]:
                self.assertIn(practice.notes_key(r),practice.standard()[-1])
        base=dict(self.place,answer='Pine Lake.',review='human-approved')
        self.assertEqual(practice.normalize(base,True,True)['target'],'Pine Lake.')
        for extra in [dict(answer='Bay Lake.'),dict(answer='Pine.'),dict(review='unreviewed'),dict(support_lines=[2]),dict(answer='12.33 mm.')]:
            with self.assertRaises(ValueError):practice.normalize(dict(base,**extra),True,True)
    def test_research_receipts(self):
        r=chat.action(dict(op='chat_reader_results'))
        self.assertEqual(len(r['samples']),32)
        self.assertEqual(sum(x['novel'] for x in r['samples']),14)
        self.assertEqual(sum(x['new']==x['target'] for x in r['samples']),31)
        self.assertEqual(r['results']['linked-631']['field']['pairs'],15)
        self.assertEqual(r['novel']['field']['scores']['linked-631']['pairs'],6)
    def test_handwritten_reproduction(self):
        data=c.read(c.ROOT/'evidence/reader-raw.json')
        answers=reader.generate(self.model,data['inputs']['manual'])
        self.assertEqual([[r['reply'],r['stop']] for r in answers],data['outputs']['linked-631']['manual'])
    def test_bounds(self):
        with self.assertRaises(ValueError):reader.encode(dict(self.place,evidence=['a']*9))
        with self.assertRaises(ValueError):reader.encode(dict(self.place,question='q '*170))
        reply,meta=self.stream(self.place,max_tokens=1)
        self.assertEqual((meta['completion_tokens'],meta['stop']),(1,'length'))
    def test_project_settings(self):
        p=dict(model='reader-633',light=True)
        chat.action(dict(op='chat_prefs',settings=p))
        self.assertEqual(chat.summary()['preferences'],p)
        with self.assertRaises(ValueError):chat.action(dict(op='chat_prefs',settings=dict(p,light='false')))
    def test_health_reports_failure_and_recovers(self):
        self.assertTrue(health.check()['ok'])
        with patch.object(c,'VOCAB',self.root/'missing.json'):
            result=health.check()
            self.assertFalse(result['ok'])
            self.assertEqual([row['name'] for row in result['rows'] if row['state']=='failed'],['Tokenization'])
        self.assertTrue(health.check()['ok'])
    def test_manifest_fails_closed(self):
        names=['web/app.js','studio.py','reggie_runner.py','reader.py','writers/readers.json','writers/binding.json','engine/reader.cpp','engine/packed.cpp','engine/vector_dot.h','engine/native_cpu.py']
        lines=[]
        for name in names:
            target=self.root/name
            target.parent.mkdir(exist_ok=True)
            target.write_text(name)
            lines.append(c.digest(target)+'  '+name)
        manifest=self.root/'SHA256SUMS'
        manifest.write_text('\n'.join(lines))
        self.assertEqual(health.verify_release(self.root),len(names))
        (self.root/names[0]).write_bytes(b'bad')
        with self.assertRaises(ValueError):health.verify_release(self.root)
        (self.root/'installation.sha256').write_text(c.digest(manifest))
        manifest.write_text('\n'.join(lines[1:]))
        with self.assertRaisesRegex(ValueError,'manifest changed'):health.verify_release(self.root)
        manifest.unlink()
        with self.assertRaises(ValueError):health.verify_release(self.root)
if __name__=='__main__':unittest.main()
