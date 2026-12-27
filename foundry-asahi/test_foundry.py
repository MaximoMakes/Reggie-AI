import unittest, tempfile, json
from pathlib import Path
import core,studio
class TestFoundry(unittest.TestCase):
 def test_split(self):
    a=core.prepare('lesson','')['rows']
    self.assertFalse({r['group'] for r in a if r['split']=='train'}&{r['group'] for r in a if r['split']=='dev'})
    for r in a:self.assertEqual(core.TOK.decode(r['ids'][r['start']:])[0],' '+r['target'])
 def test_block(self):
    p=dict(prompt='Who?',answer='Max',review='ai-approved',group='1')
    for q in [dict(p,prompt='who ?',split='dev'),dict(p,answer='Mia'),dict(p,group='two',split='dev')]:
        with self.assertRaises(ValueError):core.prepare('pairs',json.dumps(p)+'\n'+json.dumps(q))
 def test_review(self):
    a=core.prepare('pairs','{"prompt":"abc","answer":"y"}')
    self.assertEqual(a['dropped']['pending'],1)
    self.assertFalse(a['rows'])
 def test_note_replacement(self):
    old=core.DATA
    try:
        with tempfile.TemporaryDirectory() as tmp:
            core.DATA=Path(tmp);core.init()
            core.note('A','Cedar 92');core.note('A','Cedar 91')
            self.assertEqual([x['text'] for x in core.search('Cedar')],['Cedar 91'])
    finally:core.DATA=old
 def test_constant(self):
    d=studio.diagnosis({'samples':[dict(expected=str(i),reply='3') for i in range(5)]})
    self.assertTrue(d['collapsed']);self.assertEqual(d['baseline'],1)
 def test_short(self):
    self.assertEqual(core.prepare('prose','hello '*600)['dropped']['oversize'],1)
 def test_ids(self):
    with self.assertRaises(ValueError):core.runpath('../escape')
if __name__=='__main__':unittest.main()
