"""Command line interface for ReggieTensor 3.0."""
import argparse,json,collections
import reggie as rt
import transport as tr
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cmds=cli.add_subparsers(dest='cmd',required=True)
    for op,args in [('inspect','model'),('verify','model'),('convert','src dst'),('rollback','src dst'),
                    ('split','model folder'),('join','folder dst'),('delta','base new patch'),('apply','base patch dst'),
                    ('sign','model private_pem signature'),('authenticate','model public_pem signature'),
                    ('generate','model prompt')]:
        p=cmds.add_parser(op)
        for a in args.split():p.add_argument(a)
        if op=='split':p.add_argument('--mib',type=int,default=40)
        if op in ('apply','join','verify'):p.add_argument('--sha256')
        if op=='convert':p.add_argument('--mode',choices=['native','q8g32','q4g32','adaptive'],default='native')
        if op=='generate':p.add_argument('--tokens',type=int,default=32)
    a=cli.parse_args()
    if a.cmd in ('verify','inspect'):
        r=rt.open_model(a.model)
        if a.cmd=='verify':
            r.verify()
            rt.require(a.sha256 is None or a.sha256==rt.sha(r._map),'file pin')
        print(json.dumps(dict(version=3 if isinstance(r,rt.Reader) else 2,config=rt.contract(r.metadata),root=r.root,
           sha256=rt.sha(r._map) if a.cmd=='verify' else None,metadata=r.metadata,
           tensors=len(r.index),codecs=dict(collections.Counter(t['codec'] for t in r.index.values())),
           tokenizer_sha256=rt.sha(rt.dump(r.tokenizer)),exact_resume=False),indent=2))
    elif a.cmd=='convert':rt.convert(a.src,a.dst,a.mode)
    elif a.cmd=='rollback':rt.convert(a.src,a.dst,version=2)
    elif a.cmd=='split':tr.split(a.model,a.folder,a.mib)
    elif a.cmd=='join':tr.join(a.folder,a.dst,a.sha256)
    elif a.cmd=='delta':tr.delta(a.base,a.new,a.patch)
    elif a.cmd=='apply':tr.apply(a.base,a.patch,a.dst,a.sha256)
    elif a.cmd=='sign':tr.sign(a.model,a.private_pem,a.signature)
    elif a.cmd=='authenticate':tr.authenticate(a.model,a.public_pem,a.signature)
    elif a.cmd=='generate':
        from parity import run
        rt.require(0<a.tokens<=1024,'token count')
        print(json.dumps(run(a.model,[a.prompt],a.tokens)[1][0]))
    if a.cmd not in ('inspect','verify','generate'):print('OK',a.cmd)
if __name__=='__main__':main()
