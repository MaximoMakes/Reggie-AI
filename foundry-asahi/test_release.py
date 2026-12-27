"""Small isolated regression checks. No project, GPU, archive or network required."""
import base64,gzip,io,os,json,tempfile,unittest,zipfile
from pathlib import Path
import core as c,jobs,intake,projects,vault,public_report,controller,queue_runner,streams
class LocalProject(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.data=self.root/'demo'
        for m in (c,jobs,controller,projects,public_report,queue_runner):
            for k,v in [('DATA',self.data),('RUNS',self.data/'runs')]:
                if hasattr(m,k):
                    self.addCleanup(setattr,m,k,getattr(m,k));setattr(m,k,v)
        self.addCleanup(setattr,queue_runner,'QUEUE',queue_runner.QUEUE)
        queue_runner.QUEUE=self.data/'queue.json'
        c.init()
    def test_csv_round_trip(self):
        csv='ask,reply,decision\n"Who signed, again?",Gus,human-approved\nWhy?,Unclear,pending\n'
        cfg=dict(kind='pairs',name='qa.csv',raw=csv,rights='synthetic',mapping=dict(prompt='ask',answer='reply',review='decision'))
        pack,s=jobs.prepare(cfg,True)
        self.assertEqual((s['train'],s['dropped']['unreviewed']),(1,1))
        src=self.data/'releases'/pack['release']/(pack['sources'][0]['sha256']+'.source')
        self.assertEqual(src.read_bytes(),csv.encode())
        self.assertEqual(s['preview']['target'],' Gus')
        self.assertFalse(queue_runner.queue())
    def test_review(self):
        obj=dict(evidence=['A checked in.','B stayed.'],question='Who stayed?',answer='B',support_lines=[2],author_model='M')
        s=json.dumps(obj);q=intake.blind(s)[0]
        self.assertEqual(set(q),{'id','prompt'})
        for model,answer,lines,want in [('M','B',[2],False),('Z','B',[1],False),('Z','A',[2],False),('Z','B',[2],True)]:
            result=intake.blind(s,[dict(id=q['id'],model=model,version='1',answer=answer,support_lines=lines)])[0]
            self.assertEqual(result['review']=='ai-approved',want)
    def test_pdf(self):
        from pypdf import PdfWriter
        f=io.BytesIO();pdf=PdfWriter();pdf.add_blank_page(72,72);pdf.write(f)
        text,warnings=intake.describe(f.getvalue(),'test.pdf')
        self.assertTrue(any('OCR' in w for w in warnings))
        self.assertFalse(text.strip())
    def test_compressed_messages(self):
        s=json.dumps(dict(messages=[dict(role='user',content='Say A'),dict(role='assistant',content='A'),
              dict(role='user',content='Now B'),dict(role='assistant',content='B')],review='ai-approved'))
        p=intake.prepare(dict(kind='pairs',files=[dict(name='m.jsonl.gz',base64=base64.b64encode(gzip.compress(s.encode())).decode())]))
        row=p['rows'][0]
        self.assertEqual(c.TOK.decode(row['ids'][row['start']:])[0],' B')
        self.assertIn('Reggie: A',row['prompt'])
    def test_hold(self):
        projects.add_hold(dict(kind='prose',name='reserved.txt',raw='Keep THIS aside.'))
        with self.assertRaises(ValueError):jobs.prepare(dict(kind='prose',name='again.md',raw='Keep  this aside.'))
        self.assertFalse(queue_runner.queue())
    def test_prose_window(self):
        text='Spring in the park. '*90
        p=intake.prepare(dict(kind='prose',raw=text,length=32))
        self.assertEqual([x for r in p['rows'] for x in r['ids'][1:]],c.TOK.encode(text)[1:])
    def test_secret(self):
        cfg=dict(kind='prose',raw='name@example.org')
        self.assertFalse(intake.prepare(cfg)['rows'])
        with self.assertRaises(ValueError):projects.ref_import(cfg)
    def test_identity(self):
        c.note('First','Red fox'); c.note('Second','Red fox');c.note('First','Green fern')
        self.assertEqual([x['name'] for x in c.search('Red')],['Second'])
    def test_backup(self):
        c.note('First','Red fox');r=vault.backup(self.root,False,False)
        target=self.root/'copy';out=vault.restore(r['path'],target)
        self.assertTrue((target/'foundry.sqlite').is_file())
        with self.assertRaises(ValueError):vault.restore(r['path'],target)
        with zipfile.ZipFile(r['path'],'a') as z:z.writestr('extra','unexpected')
        with self.assertRaises(ValueError):vault.verify(r['path'])
    def test_reserve_group(self):
        def cfg(split,ask):return dict(kind='pairs',rights='mine',raw=json.dumps(dict(group='1',prompt=ask,answer='A',split=split,review='human-approved')))
        jobs.prepare(cfg('train','who?'),True)
        with self.assertRaises(ValueError):jobs.prepare(cfg('dev','which?'))
    def test_relocate(self):
        p=self.data/'parents'/'original.reggie';p.parent.mkdir();p.write_bytes(b'fixture')
        cfg=dict(parent='missing.reggie',parent_hash=c.digest(p))
        self.assertEqual(jobs.pinned_parent(cfg),p)
        p.write_bytes(b'changed')
        with self.assertRaises(ValueError):jobs.pinned_parent(cfg)
    def test_scorer(self):
        self.assertEqual(public_report.regression()['order_sensitive'],6)
if __name__=='__main__':unittest.main()
