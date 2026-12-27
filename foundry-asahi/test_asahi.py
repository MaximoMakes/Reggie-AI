"""Local port checks. All mutable test data stays in a temporary directory."""
import io, json, os, runpy, subprocess, sys, tempfile, time, unittest, zipfile, hashlib, platform
from pathlib import Path
from unittest.mock import patch
import core, native_cpu, asahi_launcher

def installer():
    return runpy.run_path(str(core.ROOT/'__main__.py'),run_name='installer_test')

class Port(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
    def test_desktop_launchers(self):
        program=installer()['launchers']
        home=self.root/'Home with 50% space'
        data=home/'local data'
        for name in ('A B','C'):
            web=self.root/name/'web'
            web.mkdir(parents=True)
            (web/'mark.svg').write_bytes((core.ROOT/'web/mark.svg').read_bytes())
        with patch.object(Path,'home',return_value=home):
            cli=program(data,self.root/'A B',Path(sys.executable))
            desktop=(data/'applications/io.reggie.Foundry.desktop').read_text(encoding='utf8')
            self.assertIn('50%%',desktop)
            self.assertIn(' --stop',desktop)
            self.assertIn('A B',cli.read_text(encoding='utf8'))
            self.assertEqual(cli,program(data,self.root/'C',Path(sys.executable)))
            cli.write_bytes(b'other launcher')
            with self.assertRaises(RuntimeError):program(data,self.root,Path(sys.executable))
            self.assertEqual(cli.read_bytes(),b'other launcher')
    def test_refuse_bad_payload(self):
        extract=installer()['unpack']
        for name,contents in (('../outside',b'1'),('file',b'changed')):
            p=self.root/'test.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('SHA256SUMS',hashlib.sha256(b'1').hexdigest()+'  '+name+'\n')
                z.writestr(name,contents)
            with patch.dict(extract.__globals__,{'HERE':p}):
                with self.assertRaises(ValueError):extract()
    def test_missing_native_fallback(self):
        with patch.object(native_cpu,'HERE',self.root):
            native_cpu.library.cache_clear()
            try:
                self.assertIsNone(native_cpu.library('reader'))
                (self.root/'native-build.json').write_bytes(b'{"arch":"wrong"}')
                self.assertIsNone(native_cpu.library('packed'))
            finally:native_cpu.library.cache_clear()
    def test_application_relaunch_and_stop(self):
        project=self.root/'my project'
        env=dict(os.environ,FOUNDRY_HOME=str(project),FOUNDRY_DEVICE='cpu',PYTHONDONTWRITEBYTECODE='1')
        args=[sys.executable,'-B',str(core.ROOT/'asahi_launcher.py')]
        with (self.root/'output.txt').open('wb') as stream:
            p=subprocess.Popen(args+['--no-browser'],env=env,stdout=stream,stderr=stream,cwd=self.root)
            try:
                addr=project/'.studio-url.json'
                for _ in range(240):
                    if p.poll() is not None:self.fail('Studio quit before serving')
                    if asahi_launcher.current(addr):break
                    time.sleep(.1)
                url=asahi_launcher.current(addr)
                self.assertTrue(url)
                second=subprocess.check_output(args+['--no-browser'],env=env,cwd=self.root,timeout=25,text=True)
                self.assertIn(url,second)
                subprocess.check_output(args+['--stop'],env=env,cwd=self.root,timeout=15)
                self.assertEqual(p.wait(timeout=12),0)
                self.assertFalse(addr.exists())
                self.assertTrue((project/'foundry.sqlite').is_file())
            finally:
                if p.poll() is None:p.terminate();p.wait(timeout=12)
if __name__=='__main__':unittest.main()
