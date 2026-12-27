"""Create one deliberately untrained, seeded FG3 parent in a new project."""
import core as c
def create():
    import torch, reggie, jobs
    from filelock import FileLock
    from network import ReggieV4Torch
    c.init()
    with FileLock(str(c.DATA/'registry.lock'),timeout=5),jobs.global_lock(1):
        out=c.DATA/'parents/original.reggie'
        c.check(not out.exists() and not (c.DATA/'registry.json').exists() and not any(c.RUNS.glob('*/recipe.json')),
                'Use an empty project for a random starter')
        out.parent.mkdir(exist_ok=True)
        torch.set_num_threads(2)
        torch.manual_seed(631)
        m=ReggieV4Torch(2048,256,16,8,1024,1024,.05)
        with torch.no_grad():
            for k,v in m.named_parameters():
                if v.ndim>1:v.normal_(mean=0,std=.02)
                elif k.endswith('.bias'):v.zero_()
        arrays={k:v.detach().numpy().astype('<f2') for k,v in m.named_parameters()}
        meta=dict(model='FG3',seed=631,step=0,depth=16,factor=1,context=1024,training='untrained')
        reggie.save(out,arrays,meta,c.read(c.VOCAB))
        reggie.open_model(out).verify()
        info=jobs.inspect_model(out)
        c.atomic(c.DATA/'starter.json',dict(sha256=info['sha256'],parameters=info['parameters'],trained=False,seed=631))
        return c.read(c.DATA/'starter.json')
if __name__=='__main__':print(create())
