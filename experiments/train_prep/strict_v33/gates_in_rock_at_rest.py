"""Which gates stand in the rock while they are closed (at rest), on the training levels: share of the gate's pixels that the rock covers.
Pixels of the gate = what changes in the canvas when the gate is taken out while the rock is not drawn; covered = those of them that do not
change with the rock drawn and without the half transparent copy (withBuriedGates). Run from the root. Rows: level, group, device, place, pixels, covered share."""
import sys,json,io,base64,dataclasses
sys.path.insert(0,'tools')
import numpy as np
from PIL import Image
import check_strict_v3 as ck, conflict_scenarios as cs, live_env as le, strict_v3 as sv, dag_pbrs as dp
GRAB="()=>{ if(!window.__cib){window.__cib=window.createImageBitmap; window.createImageBitmap=function(c,...a){ if(window.__grab&&c.toDataURL) window.__grab.push(c.toDataURL('image/png')); return window.__cib.call(window,c,...a);} } }"
COPY="(on)=>{ const l=(window.__fbwg_game||Phaser.GAMES[0]).layers; if(!on){window.__ground=l.ground; l.ground=null;} else l.ground=window.__ground; }"
ROCK="(on)=>{ (window.__ground||(window.__fbwg_game||Phaser.GAMES[0]).layers.ground).visible=on; }"
def shot(env):
    env._call("()=>{window.__grab=[]}"); env._frames=None; env.capture_dual_frames('fb')
    g=env._call("()=>{const g=window.__grab; window.__grab=null; return g}"); env._frames=None
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(g[1].split(',')[1]))).convert('RGB'),int)
def one(pool,i,lv):
    conf=dataclasses.replace(cs.build_conflict_scenario(lv,'mech2',theta='A',seed=1,hiding='plain-fog'),flip_groups=(),fog_enabled=False)
    env=pool.open(i,lv,ck.br.level_seed(lv),conflict=conf,jitter_px=(0,0)); env._call(GRAB); env.step(0,0); b=env.bodies(); out=[]
    env._call(COPY,False); rock=shot(env); env._call(ROCK,False); bare=shot(env); env._call(ROCK,True)
    for n,(g,trigger,_) in enumerate(sv.level_of(lv).devices):
        if trigger: continue
        env._call(ck.TAKE_OUT_JS,[n,True]); r=shot(env); env._call(ROCK,False); a=shot(env); env._call(ROCK,True); env._call(ck.TAKE_OUT_JS,[n,False])
        gate=np.abs(bare-a).max(2)>8; seen=np.abs(rock-r).max(2)>0
        out.append([lv,g,n,[round(v) for v in b['devices'][n]],bool(b['states'][n]),int(gate.sum()),round(float((gate&~seen).sum()/max(1,gate.sum())),3)])
    env._call(COPY,True); return out
rows=[]
with le.LivePool(1) as pool:
    print('failed',pool.run(list(dp.TRAIN_LEVELS),lambda i,lv: one(pool,i,lv),lambda _j,r: rows.extend(r) and False))
json.dump(sorted(rows,key=lambda r:(r[0],r[2])),open('experiments/train_prep/strict_v33/gates_in_rock_at_rest.json','w'))
print(len(rows),'gates'); [print(r) for r in sorted(rows,key=lambda r:(r[0],r[2])) if r[6]>.05 or r[4]]
