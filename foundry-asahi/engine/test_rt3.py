import unittest, tempfile, shutil, json, os
from pathlib import Path
import numpy as np
import reggie as r,rt2,transport as tr

class Cases(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d=Path(t.name)
        self.src=self.d/'source'
        self.out=self.d/'target'
        self.w={'m':np.random.default_rng(42).normal(size=(17,64)).astype('f4'),'b':np.zeros(17,'f4'),'i':np.arange(17,dtype='i4')}
        r.save(self.src,self.w,{'step':1},{'type':'trial'})

    def test_shapes(self):
        reader=r.Reader(self.src)
        for name in self.w:
            np.testing.assert_array_equal(reader[name],self.w[name])
            self.assertFalse(reader[name].flags.writeable)
            self.assertEqual((reader.base+reader.index[name]['offset'])%4096,0)
        self.assertRaises(ValueError,r.Reader,self.src,'wrong')

    def test_unknown_fg3(self):
        with self.assertRaises(ValueError):
            r.save(self.out,self.w,dict(model='FG3',factor=4,depth=16,context=1024),{})
        self.assertFalse(self.out.exists())

    def test_corrupt(self):
        b=self.src.read_bytes()
        for i in [0,12,32,66,4095,-1]:
            a=bytearray(b);a[i]^=1;self.out.write_bytes(a)
            with self.assertRaises(ValueError):r.Reader(self.out).verify()
        for x in [b[:10],b[:-1],b+b'x']:
            self.out.write_bytes(x)
            with self.assertRaises(ValueError):r.Reader(self.out)

    def test_failure_atomic(self):
        orig=self.src.read_bytes()
        self.w['m'][0,0]=np.nan
        self.assertRaises(ValueError,r.save,self.src,self.w,{},{})
        self.assertRaises(FileExistsError,r.convert,self.src,self.src)
        self.assertEqual(orig,self.src.read_bytes())

    def test_reversible(self):
        for mode in ['native','q8g32','q4g32','f16']:
            a=self.d/mode
            b=self.d/(mode+'.rt3')
            c=self.d/(mode+'.rt2')
            rt2.save(a,self.w,{'step':9},{},mode)
            r.convert(a,b);r.convert(b,c,version=2)
            self.assertEqual(a.read_bytes(),c.read_bytes())
            for name,v in r.load(a)[0].items():
                np.testing.assert_array_equal(r.Reader(b)[name],v)

    def test_tiles(self):
        for mode in ['native','q4g32','q8g32','adaptive']:
            dest=self.d/mode
            r.convert(self.src,dest,mode)
            m=r.Reader(dest)
            x=np.arange(128,dtype='f4').reshape(2,64)/128
            np.testing.assert_allclose(m.linear('m',x,3),x@m['m'].T,atol=3e-6,rtol=3e-6)

    def test_delta(self):
        self.w['m'][0,0]+=1
        self.w['big']=np.zeros(600000,'f4')
        r.save(self.src,self.w,{},{})
        self.w['m'][0,0]+=1
        r.save(self.out,self.w,{},{})
        patch=self.d/'delta'
        tr.delta(self.src,self.out,patch)
        self.assertLess(patch.stat().st_size,self.out.stat().st_size)
        tr.apply(self.src,patch,self.d/'result')
        self.assertEqual(self.out.read_bytes(),(self.d/'result').read_bytes())
        self.assertRaises(ValueError,tr.apply,self.out,patch,self.d/'bad')
        patch.write_bytes(patch.read_bytes()[:-2])
        self.assertRaises(ValueError,tr.apply,self.src,patch,self.d/'bad')
        self.assertFalse((self.d/'bad').exists())

    def test_split(self):
        folder=self.d/'parts'
        tr.split(self.src,folder,1)
        tr.join(folder,self.out)
        self.assertEqual(self.src.read_bytes(),self.out.read_bytes())
        (folder/'000000.part').write_bytes(b'damage')
        self.assertRaises(ValueError,tr.join,folder,self.d/'bad')
        self.assertFalse((self.d/'bad').exists())

    def test_signature(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives import serialization as s
        from cryptography.exceptions import InvalidSignature
        k=Ed25519PrivateKey.generate()
        priv=self.d/'private';pub=self.d/'public'
        priv.write_bytes(k.private_bytes(s.Encoding.PEM,s.PrivateFormat.PKCS8,s.NoEncryption()))
        pub.write_bytes(k.public_key().public_bytes(s.Encoding.PEM,s.PublicFormat.SubjectPublicKeyInfo))
        tr.sign(self.src,priv,self.out);tr.authenticate(self.src,pub,self.out)
        self.src.write_bytes(b'damaged')
        self.assertRaises(InvalidSignature,tr.authenticate,self.src,pub,self.out)
if __name__=='__main__':unittest.main()
