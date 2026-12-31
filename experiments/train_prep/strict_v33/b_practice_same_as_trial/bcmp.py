"""python bcmp.py pilot|formal OUT : run from the root of the tree"""
import sys,asyncio,pickle,tempfile; sys.path.insert(0,'tools')
from pathlib import Path
import numpy as np
which,out,job=sys.argv[1:4]
F=Path('/tmp/claude-0/s/327046145107/scratchpad/v33/tests/data/b_practice_level_15.json')
tmp=Path(tempfile.mkdtemp())
if which=='pilot':
    import report_trial as rt
    rt.install()
    import diag_train as dt; s5=dt.s5; rt.use_groups(); dt.install({'15':rt.rule_of(15)})
    init=tmp/'level_15.raw.pt'; rt.pad_state(dt.VIEWS/'level_15.raw.pt',init)
else:
    import stage05_train as s5
    init=Path('experiments/stage05/teachers_v33_bases/view/level_15.raw.pt')
async def starts():
    async with s5.LevelEnv(15,gamma=0.9995) as env:
        await env.add_b_practice(F); rng=np.random.default_rng(3); L=[]
        for k in range(48):
            m=bool(k%2); e,st,cc=env.b_practice(rng,5,m,80 if k%3 else 40,None if k%3 else s5.SHORT); L.append(e)
        eps=await env.play(None,L,comm=False,protocol=None)
        return {'starts':[{k:st[k] for k in ('key','t0','row','cleared','b_left','left','memory')} for st in env.b_starts],
                'cfg':[(e['from'],e['t0'],e['maxLen']) for e in L],
                'eps':[{k:e[k] for k in ('obs','outcome','steps','states','memory') if k in e} for e in eps]}
if job=='starts': r=asyncio.run(starts())
else:
    s5.SCREEN_N={k:2 for k in s5.SCREEN_N}; logs=[]
    asyncio.run(s5.train(15,job,tmp/'o',max_steps=6000,seed=1,batch=1500,rounds=3,init=init,b_practice=None if len(sys.argv)>4 else F,log=logs.append))
    import torch
    fs=sorted((tmp/'o').rglob('*.pt')); r={f.name:torch.load(f,map_location='cpu',weights_only=False) for f in fs}
    print([(k, (v.get('metadata') or v).get('b_practice') if isinstance(v,dict) else '') for k,v in r.items()])
pickle.dump(r,open(out,'wb'))
