"""1.5 behavior and storage checks, with no live training writes."""
import json,os,shutil,tempfile,threading,unittest
from unittest.mock import patch
from pathlib import Path
import core as c,jobs,reader,reader_cpu,reader_batch,reader_kernel,binding_data,field15,practice,reader_trial
import reggie_runner as rr,reggie,smaller,torch,writer
class Release15(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.path=rr.resolve('reader-7')
        cls.model=writer.load_model(cls.path)
    def query(self,lines,q):
        m=rr.Runner()
        items=list(m.stream(dict(model='reader-7',messages=[dict(role='user',content='\n'.join(lines+[q]))])))
        return ''.join(item.get('delta','') for item in items),items[-1]['done']
    def test_fields(self):
        lines=['Aster has a Grey pass.','Kiran has the Green badge and the Copper pass.']
        for noun,want in [('pass','Copper.'),('badge','Green.')]:
            text,meta=self.query(lines,'Which '+noun+' belongs to Kiran?')
            self.assertEqual((text,meta['copied_lines'],meta['revision']),(want,[2],7))
    def test_two_numeric_owners(self):
        lines=['Tess recorded -008.90 V and Isobel measured +4.10 V.']
        self.assertEqual(self.query(lines,'Which reading did Isobel get?')[0],'Isobel recorded +4.10 V.')
        self.assertEqual(self.query(lines,'Which reading did Tess get?')[0],'Tess recorded -008.90 V.')
    def test_filter_and_lock(self):
        for rows in [binding_data.cases(True),binding_data.missing(True),field15.questions()]:
            self.assertTrue(set(map(practice.notes_key,rows))<=practice.standard()[-1])
            self.assertTrue(set(map(practice.prompt,rows))<=practice.standard()[-2])
    def test_field_receipt(self):
        receipt=c.read(c.ROOT/'evidence/binding-raw.json')
        self.assertEqual(receipt['field'],field15.questions())
        out=reader.generate(self.model,field15.questions())
        self.assertEqual([[v['reply'],v['stop'],v['copied_lines']] for v in out],receipt['outputs']['reader-7']['after'])
    def test_batch_equivalence(self):
        rows=[reader.encode(r,True,'clauses') for r in binding_data.cases(count=24)]
        batch=reader_batch.Batches(rows,'cpu')
        self.assertGreater(batch.cache_bytes,0)
        fallback=reader_batch.Batches(rows,'cpu',0)
        self.assertEqual(fallback.cache_bytes,0)
        ids=[len(rows)-i-1 for i in range(len(rows))]
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(batch.select(ids),fallback.select(ids))))
        ids=[4,1,11,11]
        a,b=batch.select(ids),fallback.select(ids)
        with torch.inference_mode():
            u=self.model(*a[:5]);v=self.model(*b[:5])
            self.assertTrue(torch.allclose(u[:,:v.shape[1],:v.shape[2]],v,atol=1.e-4,rtol=1.e-4))
    def test_portable_fallback(self):
        row=field15.questions()[0]
        with patch.dict(os.environ,{'REGGIE_PORTABLE':'1'}):
            reply,meta=self.query(row['evidence'],row['question'])
            self.assertEqual(meta['revision'],7)
            self.assertNotIn('engine',meta)
        self.assertEqual(self.query(row['evidence'],row['question'])[0],reply)
    def test_native_matches_torch(self):
        if not reader_kernel.load():self.skipTest('Native Reader unavailable')
        rows=field15.questions()+binding_data.cases(test=True,count=40)
        ref=reader.generate(self.model,rows)
        engine=reader_cpu.Engine(reggie.Reader(self.path))
        for r,expected in zip(rows,ref):
            m=dict(stop='length',completion_tokens=0)
            text=''.join(engine.stream(r['evidence'],r['question'],12,m,threading.Event()))
            self.assertEqual((text,m['stop'],m['copied_lines']),(expected['reply'],expected['stop'],expected['copied_lines']))
    def test_shape_and_feature_limits(self):
        file=reggie.Reader(self.path)
        file.metadata=dict(file.metadata,width=128)
        with self.assertRaises(ValueError):reader_cpu.Engine(file)
        with self.assertRaises(ValueError):reader.load(file)
        with self.assertRaises(ValueError):reader.encode(dict(evidence=['A']*9,question='Who?'),compact='clauses')
    def test_half_storage(self):
        info=rr.inspect(self.path)
        self.assertLess(info['bytes'],rr.resolve('reader-631').stat().st_size/2)
        self.assertEqual(info['types'],{'f16':33})
        self.assertEqual(info['parameters'],118532)
    def test_explicit_compression(self):
        with self.assertRaises(ValueError):smaller.action(dict(op='chat_pack',model='parent',mode='q4g32'))
        with self.assertRaises(ValueError):smaller.plan('reader-7','q4g32')
        with self.assertRaises(ValueError):smaller.plan('parent','custom')
    def test_pre_cancelled(self):
        stop=threading.Event();stop.set()
        events=list(rr.Runner().stream(dict(model='reader-7',messages=[dict(role='user',content='Sam filed 9.50 mV.\nWhat did Sam file?')]),stop))
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['done']['stop'],'cancelled')
if __name__=='__main__':unittest.main()
