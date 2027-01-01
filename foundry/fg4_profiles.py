"""Closed FG4 architecture registry. This module has no file access or training dependencies."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Profile:
    key:str
    name:str
    depth:int
    width:int
    @property
    def heads(self):return self.width//32
    @property
    def ff(self):return 4*self.width
    @property
    def variant(self):return 'FG4-copy-1' if self.key=='fg4' else 'FG4-family-1'
    @property
    def parameters(self):
        d=self.width
        # Word and position embeddings, tied language head, terminal norm,
        # three read projections, gate and dense attention/MLP blocks.
        return (2048+1024)*d+2*d+3*192*d+2*192+d+1+self.depth*(12*d*d+13*d)
    def metadata(self):
        h=dict(model='FG4',variant=self.variant,depth=self.depth,context=1024,width=self.width,heads=self.heads,
               ff=self.ff,vocabulary=2048,read=192,activation='gelu_tanh',tied='wte.weight',logit_divisor=4,
               position='learned',copy='learned-causal')
        if self.key!='fg4':h.update(tier=self.key,parameters=self.parameters)
        return h
    def layouts(self):
        d=self.width
        out={'wte.weight':[2048,d],'wpe.weight':[1024,d],'lnf.weight':[d],'lnf.bias':[d],
             'read_q.weight':[192,d],'read_q.bias':[192],'read_k.weight':[192,d],
             'read_k.bias':[192],'read_prev.weight':[192,d],'gate.weight':[1,d],'gate.bias':[1]}
        for i in range(self.depth):
            for layer,shape in [('ln1',[d]),('ln2',[d]),('attn.wqkv',[3*d,d]),('attn.wo',[d,d]),
                                ('w1',[self.ff,d]),('w2',[d,self.ff])]:
                pref=f'blocks.{i}.{layer}.'
                out[pref+'weight']=shape
                out[pref+'bias']=shape[:1]
        return out

LEGACY=Profile('fg4','FG4',40,1024)
FAMILY={p.key:p for p in (Profile('midget','Reggie Midget',7,1024),
                          Profile('manz','Reggie Manz',64,1024),
                          Profile('big-fella','Big Fella',40,2048))}

def identify(h):
    if not isinstance(h,dict):raise ValueError('Invalid FG4 metadata')
    if h.get('variant')==LEGACY.variant and 'tier' not in h:profile=LEGACY
    elif isinstance(h.get('tier'),str) and h['tier'] in FAMILY:profile=FAMILY[h['tier']]
    else:raise ValueError('Unknown FG4 architecture or model tier')
    if any(type(h.get(k))!=type(v) or h[k]!=v for k,v in profile.metadata().items()):
        raise ValueError('Inconsistent FG4 architecture or model dimensions')
    return profile
