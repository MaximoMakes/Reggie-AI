"""Writer regression checks. Only these temporary projects may be changed."""
from pathlib import Path
import tempfile,time,json,unittest
from unittest.mock import patch
import core as c,jobs,controller,practice as p,queue_runner as q,workbench,intake,vault,practice_data,practice_probe
class Practice(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.project=self.root/'studio'
        # Isolate this mocked worker's installation lock as well as its project lock.
        scope=patch.object(jobs,'ROOT',self.root)
        scope.start();self.addCleanup(scope.stop)
        for mod in (c,jobs,q,controller):
            for k,x in [('DATA',self.project),('RUNS',self.project/'runs')]:
                ctx=patch.object(mod,k,x);ctx.start();self.addCleanup(ctx.stop)
        ctx=patch.object(q,'QUEUE',self.project/'queue.json');ctx.start();self.addCleanup(ctx.stop)
        c.init()
        self.r=dict(evidence=['Hanna Lane submitted -13.10 m/s².','Sven North submitted 14.10 m/s².'],
                    question='What did Hanna Lane report?',answer='Hanna Lane recorded -13.10 m/s².',review='ai-approved')
    def config(self,*rows):
        return dict(kind='custom',origin='Synthetics',rights='authored',steps=4,seed=632,raw='\n'.join(map(json.dumps,rows or [self.r])))
    def stage(self):
        a=self.config();lesson=p.prepare(a)[0]
        with patch('practice.subprocess.Popen') as process:
            s=p.start(dict(a,confirm=True,fingerprint=p.view(lesson)['fingerprint']))
            self.assertTrue(process.called)
        return s['id'],p.directory(s['id'])
    def test_locked_installation_refuses_submission(self):
        from filelock import FileLock
        a=self.config()
        lesson=p.prepare(a)[0]
        with FileLock(str(self.root/'gpu.lock')),patch('practice.subprocess.Popen') as start:
            with self.assertRaisesRegex(ValueError,'training queue'):
                p.start(dict(a,confirm=True,fingerprint=p.view(lesson)['fingerprint']))
            start.assert_not_called()
        self.assertEqual(p.history(),[])
    def test_checks_disjoint(self):
        replay,tests,protected,notes=p.standard()
        self.assertFalse(notes&set(map(p.notes_key,replay+practice_data.cases())))
        self.assertEqual([len(v) for v in tests.values()],[160,96,200,32])
    def test_pending_or_held_out_excluded(self):
        for change in [dict(review='pending'),dict(split='test'),dict(review=''),dict(sensitive=True),dict(answer='Unknown.',target='yes')]:
            with self.assertRaises(ValueError):p.prepare(self.config(dict(self.r,**change)))
    def test_validate_amount_and_person(self):
        for target in ['Rin recorded -13.10 m/s².','Hanna Lane recorded 13.10 m/s².',
                       'Hanna Lane recorded -13.1 m/s².','Hanna Lane recorded -13.10 m/s.']:
            with self.assertRaises(ValueError):p.prepare(self.config(dict(self.r,answer=target)))
        with self.assertRaises(ValueError):p.prepare(self.config(dict(self.r,support_lines=[2])))
        self.assertEqual(p.prepare(self.config())[0]['rows'][0]['target'],self.r['answer'])
    def test_same_notes_cannot_cross_splits(self):
        d=dict(self.r,evidence=self.r['evidence'][::-1],question='Which amount belongs to Hanna Lane?',split='dev')
        with self.assertRaises(ValueError):p.prepare(self.config(self.r,d))
    def test_same_family_cannot_cross_splits(self):
        d=dict(evidence=['West: 0.50 g.'],question='West or Kay?',answer='Unknown.',review='human-approved',split='dev',family_id='shared')
        with self.assertRaises(ValueError):p.prepare(self.config(dict(self.r,group='shared'),d))
    def test_full_prompt_block(self):
        key=intake.stable(['prompt',p.prompt(self.r)])
        c.atomic(c.DATA/'splits.json',{key:'test'})
        with self.assertRaises(ValueError):p.prepare(self.config())
    def test_public_check_guard(self):
        r=practice_probe.rows()[0]
        other=dict(self.r,evidence=r['evidence'][::-1],question='Another phrasing?',answer='Unknown.')
        with self.assertRaises(ValueError):p.prepare(self.config(other))
    def test_bad_ids_and_provenance(self):
        for changes in [dict(source='../external'),dict(steps=0),dict(steps=True),dict(device='other'),dict(seed=-1),dict(rights=''),dict(origin='a@sample.invalid')]:
            with self.assertRaises(ValueError):p.prepare(dict(self.config(),**changes))
        for key in ('../writer','lesson-0/../../other','bad'):
            with self.assertRaises(ValueError):p.candidate(key)
    def test_preview_immutable(self):
        a=self.config()
        j=p.prepare(a)[0]
        self.assertFalse((c.DATA/'splits.json').exists())
        self.assertEqual(len(j['rows']),1)
        with self.assertRaises(ValueError):p.start(a)
        with self.assertRaises(ValueError):p.start(dict(a,confirm=True,steps=5,fingerprint=p.view(j)['fingerprint']))
        self.assertEqual(p.history(),[])
    def test_duplicate_labels_or_broken_pairs(self):
        for rows in [[self.r,dict(self.r,answer='Unknown.')],[dict(self.r,pair=1)]]:
            with self.assertRaises(ValueError):p.prepare(self.config(*rows))
    def test_cancel(self):
        name,folder=self.stage()
        p.request(dict(op='practice_cancel',id=name))
        p.worker(name)
        self.assertEqual(p.info(folder)['state'],'stopped')
        self.assertFalse((folder/'candidate.reggie').exists())
    def test_tamper(self):
        name,folder=self.stage()
        path=folder/'lesson.json'
        r=c.read(path);r['rows'][0]['target']='Unknown.';c.atomic(path,r)
        with self.assertRaises(ValueError):p.worker(name)
        self.assertEqual(p.info(folder)['state'],'error')
    def test_orphan(self):
        name,folder=self.stage()
        path=folder/'status.json';r=c.read(path);r['created']-=60;c.atomic(path,r)
        self.assertEqual(p.history()[0]['state'],'interrupted')
    def test_backup_and_restore(self):
        name,folder=self.stage()
        p.worker(name)
        s=p.info(folder);self.assertEqual(s['state'],'complete')
        self.assertEqual(p.report(name)['plan']['steps'],4)
        for brand,include in [('copy',True),('slim',False)]:
            with patch.object(c,'parent',side_effect=ValueError('no FG3')):
                backup=vault.backup(self.root,include,False)
            dest=self.root/brand
            vault.restore(backup['path'],dest)
            with patch.object(c,'DATA',dest):
                self.assertEqual(p.history()[0]['state'],'complete' if include else 'report only')
                self.assertEqual(p.report(name)['sha256'],s['sha256'])
                if include:self.assertEqual(c.digest(p.candidate(name)[0]),s['sha256'])
                else:
                    with self.assertRaises(ValueError):p.candidate(name)
        (folder/'candidate.reggie').write_bytes(b'broken')
        with self.assertRaises(ValueError):p.candidate(name)
    def test_verb_signal(self):
        import writer as w
        a,b=practice_data.cases(True)[:2]
        self.assertEqual(w.encode(a,True,False,True)[:3][0:2],w.encode(b,True,False,True)[:3][0:2])
        self.assertNotEqual(w.encode(a,True,True,True)[0],w.encode(b,True,True,True)[0])
        self.assertEqual(w.encode(dict(a,target='Unknown.'),True,True,True)[:3],w.encode(a,True,True,True)[:3])
    def test_demo_and_stress(self):
        import writer as w,torch
        torch.set_num_threads(2)
        for item in p.demos():
            key=item['id'];report=p.report(key)
            network=w.load_model(p.candidate(key)[0])
            for suite in report['tests'].values():
                outputs=w.generate(network,suite['cases'],True)
                self.assertEqual(suite['candidate']['replies'],outputs)
                self.assertEqual(suite['candidate']['score'],practice_data.describe(suite['cases'],outputs))
    def test_negation_warning(self):
        r=workbench.writing(dict(model='revision-631',question='What did Lin record?',
            evidence=['Lin recorded +7.0 V.','The change to +8.0 V for Lin was not approved.']))
        self.assertEqual(r['route'],'revision')
        self.assertTrue(any('negation' in s for s in r['diagnostics']))
        self.assertEqual(r['decision_words'],['approved'])
if __name__=='__main__':unittest.main()

