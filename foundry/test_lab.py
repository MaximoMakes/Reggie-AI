"""Regression tests for the 0.3 lab. No release project data is used."""
import unittest,json,tempfile
from pathlib import Path
from unittest.mock import patch
import arena,clinic,core as c,workbench,recovery,intake,queue_runner,controller,jobs

class Lab(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name);runs=self.base/'runs';runs.mkdir()
        for m in (c,jobs,controller,queue_runner):
            for k,x in [('DATA',self.base),('RUNS',runs)]:
                p=patch.object(m,k,x);p.start();self.addCleanup(p.stop)
        p=patch.object(queue_runner,'QUEUE',self.base/'queue.json');p.start();self.addCleanup(p.stop)
    def clinic(self,rows):
        return clinic.scan(dict(kind='pairs',raw='\n'.join(json.dumps(r) for r in rows)))
    def test_two_errors(self):
        row=dict(prompt='Who signed?',answer='Gina',review='human-approved')
        r=self.clinic([row,dict(row,answer='Pedro'),dict(row,split='dev')])
        self.assertEqual(r['stats']['blocked'],2)
        self.assertFalse(r['can_train'])
        self.assertFalse((self.base/'splits.json').exists())
    def test_private(self):
        r=self.clinic([dict(prompt='a@b.net',answer='x')])
        self.assertEqual(r['kinds']['private'],1)
        self.assertNotIn('a@b.net',json.dumps(r))
    def test_bias(self):
        rows=[dict(question='Read sensor '+str(i),answer='4',review='ai-approved',evidence=['3','4'],support_lines=[2]) for i in range(8)]
        r=self.clinic(rows)
        self.assertEqual((r['kinds']['answer bias'],r['kinds']['position bias']),(1,1))
        self.assertEqual(r['stats']['eligible'],8)
    def test_reserved(self):
        c.atomic(self.base/'splits.json',{intake.stable(['prompt','ask']):'test'})
        self.assertEqual(self.clinic([dict(prompt='Ask',answer='Yes',review='ai-approved')])['kinds']['reserved'],1)
    def test_pair_stops(self):
        cases=arena.prepare(arena.SAMPLE[:2])
        out=[dict(raw=' '+r['expected'],stop='eos') for r in cases]
        self.assertEqual(arena.grade(cases,out)['both'],1)
        out[1]['stop']='token_cap'
        r=arena.grade(cases,out);self.assertEqual([r['both'],r['caps'],r['correct']],[0,1,1])
    def test_unscored(self):
        a=arena.grade(arena.prepare([dict(prompt='hello')]),[dict(raw='a b c d a b c d',stop='token_cap')])
        self.assertIsNone(a['replies'][0]['correct'])
        self.assertEqual(a['repeated'],1)
    def test_invalid_batches(self):
        for b in [[arena.SAMPLE[0]], [arena.SAMPLE[0]]*2, []]:
            with self.assertRaises(ValueError):arena.prepare(b)
        with self.assertRaises(ValueError):arena.archive('../test')
    def test_malformed_snapshot(self):
        f=self.base/'active.json';f.write_text('not json')
        with self.assertRaises(ValueError):recovery.load(self.base,'x',{},lambda _:None)
        self.assertEqual(f.read_text(),'not json')
    def test_held_and_lost(self):
        c.atomic(self.base/'queue.json',['k'])
        self.assertTrue(controller.status()['orphaned'])
        (self.base/'HOLD').touch()
        self.assertFalse(controller.status()['orphaned'])
    def test_writer_inputs(self):
        import writer
        q=dict(evidence=['Al: 9 cm.'],question='What did Al record?')
        x=writer.encode(q)
        y=writer.encode(dict(q,target='Unknown.',skill='missing',pair=2))
        self.assertEqual(x[:3],y[:3])
        self.assertEqual(writer.tokens('6.250 kg/m³.',True),['6.250','kg/m³','.'])
    def test_weights(self):
        info=workbench.request({'op':'writerstats'})
        self.assertEqual(len(info['results']),6)
        for key,row in info['results'].items():
            self.assertEqual(c.digest(workbench.LAB/(key+'.reggie')),row['sha256'])
            self.assertEqual(row['scores']['units']['pairs'],12)
        self.assertEqual([info['results']['context-'+str(k)]['scores']['final']['pairs'] for k in (631,632,633)],[59,95,100])
    def test_real_prediction(self):
        r=workbench.writing(dict(evidence=['Nia recorded +21.750 mV.','Tara recorded -31.5 kPa.'],question='What did Nia record?'))
        self.assertEqual((r['reply'],r['stop']),('Nia recorded +21.750 mV.','eos'))
    def test_unsupported_model(self):
        with self.assertRaises(ValueError):workbench.writing({'model':'../private'})
    def test_scored_transfer_cases(self):
        import writer,writer_stress
        import torch
        torch.set_num_threads(2)
        x=workbench.request(dict(op='writerexamples'))
        self.assertEqual([r['case'] for r in x['final']],writer.final_set())
        self.assertEqual([r['case'] for r in x['stress']],writer_stress.examples())
        for key in ('context-631','token-633'):
            m=writer.load_model(workbench.LAB/(key+'.reggie'))
            for test in ('final','stress','units'):
                rows=[r['case'] for r in x[test]]
                got=writer.generate(m,rows,test!='final')
                self.assertEqual(got,[r['results'][key]['current'] for r in x[test]])
if __name__=='__main__':unittest.main()
