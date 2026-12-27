import core as c,measure,sys,jobs,worker as w,streams
from train2 import validate_free
key=sys.argv[1];folder=c.runpath(key)
cfg,src,data=jobs.verify_inputs(folder)
with jobs.global_lock():
    validate_free();w.boot()
    dev=[r for r in data['rows'] if r['split']=='dev']
    result={}
    for name,f in [('parent',src),('candidate',jobs.resolve_model(key))]:
        m,_=w.load(f)
        result[name]=measure.evaluate(m,dev,streams.retention(),bool(cfg.get('arm')))
        del m
    result['assessment']=measure.decision(result['parent'],result['candidate'])
    c.atomic(folder/'reevaluation.json',result)
    print(result['assessment'])
