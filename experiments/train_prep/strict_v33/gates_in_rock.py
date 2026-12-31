"""Which gates can be seen in the student's picture, at rest and moved, without any mask: pixels of the 448x320 picture that change when the
device is taken out. Run from the root. Rows: level, group, device, type, at rest or moved, open, place, pixels."""
import sys,json,io,dataclasses
sys.path.insert(0,'tools')
import numpy as np
from PIL import Image
import check_strict_v3 as ck, conflict_scenarios as cs, live_env as le, sidecar_events as se, dag_pbrs as dp
px=lambda b: np.asarray(Image.open(io.BytesIO(b)).convert('RGB'),int)
def one(pool,i,lv):
    side=se.load_sidecar(lv)['devices']; out=[]
    groups=sorted({d['group'] for d in side if d.get('group') is not None and d['role']!='trigger'})
    for name,flip in (('rest',()),('moved',tuple(groups))):
        conf=dataclasses.replace(cs.build_conflict_scenario(lv,'mech2',theta='B' if flip else 'A',seed=1,hiding='plain-fog'),flip_groups=flip,fog_enabled=False)
        env=pool.open(i,lv,ck.br.level_seed(lv),conflict=conf,jitter_px=(0,0))
        for _ in range(45): env.step(0,0)
        b=env.bodies()
        before=px(env.capture_dual_frames('fb')[0])
        for n,d in enumerate(side):
            if d.get('group') is None or d['role']=='trigger': continue
            env._call(ck.TAKE_OUT_JS,[n,True]); env._frames=None
            after=px(env.capture_dual_frames('fb')[0])
            env._call(ck.TAKE_OUT_JS,[n,False]); env._frames=None
            out.append([lv,d['group'],n,d['type'],name,bool(b['states'][n]),[round(v) for v in b['devices'][n]],int((np.abs(before-after).max(2)>24).sum())])
    return out
rows=[]
with le.LivePool(3) as pool:
    print('failed',pool.run(list(dp.TRAIN_LEVELS),lambda i,lv: one(pool,i,lv),lambda _j,r: rows.extend(r) and False))
json.dump(rows,open('experiments/train_prep/strict_v33/gates_in_rock.json','w'))
sel={15:2,17:1,21:3,27:0,31:3}
for r in rows:
    if sel.get(r[0])==r[1]: print(r)
for nm in('rest','moved'):
    a=[r for r in rows if r[4]==nm]; print(nm,len(a),'invisible',sum(r[7]==0 for r in a),'<=8px',sum(r[7]<=8 for r in a), {t:sum(r[7]<=8 and r[3]==t for r in a) for t in {r[3] for r in a}})
