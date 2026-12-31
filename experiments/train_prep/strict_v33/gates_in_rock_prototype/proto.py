"""Prototype (not part of the product): platforms that slid into the rock, drawn faintly above it."""
import sys,json,io,base64,math,dataclasses; sys.path.insert(0,'tools')
import numpy as np
from PIL import Image
import check_strict_v3 as ck, conflict_scenarios as cs, live_env as le, strict_v3 as sv
GRAB="""()=>{ if(!window.__cib){window.__cib=window.createImageBitmap; window.createImageBitmap=function(c,...a){ if(window.__grab&&c.toDataURL) window.__grab.push(c.toDataURL('image/png')); return window.__cib.call(window,c,...a);} } }"""
UP="""(on)=>{ const s=(window.__fbwg_game||Phaser.GAMES[0]).state.getCurrentState(), c=s.root.children;
  if(on){ const g=c[2]; if(!s.objects.some(o=>o.options&&o.options.type==='platform'&&o.sprite&&o.sprite.parent===g)) throw new Error('not the group of platforms');
    window.__was=c.slice(); c.splice(2,1); c.splice(4,0,g);} else { for(let i=0;i<window.__was.length;i++) c[i]=window.__was[i]; } }"""
def native(env):
    env._call(GRAB); env._call("()=>{window.__grab=[]}"); env._frames=None; env.capture_dual_frames('fb')
    g=env._call("()=>{const g=window.__grab; window.__grab=null; return g}"); env._frames=None
    return [np.asarray(Image.open(io.BytesIO(base64.b64decode(x.split(',')[1]))).convert('RGB'),float) for x in g]
def both(env,alpha):
    now=native(env); env._call(UP,True)
    try: top=native(env)
    finally: env._call(UP,False)
    again=native(env); assert all(np.array_equal(a,b) for a,b in zip(now,again)),'not restored'
    return now,[n*(1-alpha)+t*alpha for n,t in zip(now,top)]
if __name__=='__main__':
    with le.LivePool(1) as pool:
        env=pool.open(0,17,ck.br.level_seed(17),conflict=cs.build_conflict_scenario(17,'mech2',theta='B',seed=1),jitter_px=(0,0))
        n=native(env); print(len(n),[x.shape for x in n])
        for lv,g in ((15,2),(17,1)):
            for th in 'AB':
                env=pool.open(0,lv,ck.br.level_seed(lv),conflict=cs.build_conflict_scenario(lv,'mech2',theta=th,seed=1),jitter_px=(0,0))
                hit={'fb':[],'wg':[]}
                for t,a in enumerate(ck.REFS[str(lv)]['actions']):
                    if env.get_step_record()['mechanisms']['terminal']: break
                    b=env.bodies()
                    for r in le.ROLES:
                        for gg,xy,op in sv.gates_at(sv.level_of(lv),b['devices'],b['states']):
                            if gg==g and math.dist(b['chars'][r],xy)<=192: hit[r].append((t,op))
                    env.step(*a)
                print(lv,th,cs.operator_of(lv,g),{r:(len(h),h[:2],h[-2:]) for r,h in hit.items()})
