"""Starts of make_b_practice: does the first observation equal that of the same game replayed from the start under the masks?"""
import asyncio, sys
from pathlib import Path
sys.path.insert(0,"tools")
import numpy as np, conflict_scenarios as cs, stage05_train as s5
async def go(lv):
    g,=cs.select_mech2_flip_group(lv); who=("fb","wg").index(cs.operator_of(lv,g))
    real=s5.LevelEnv.play; log=[]
    async def play(self,w,eps,**k):
        r=await real(self,w,eps,**k); log.append((eps,r)); return r
    s5.LevelEnv.play=play
    async with s5.LevelEnv(lv) as env:
        n=await env.make_b_practice(Path(f"experiments/stage05/teachers_v33_bases/view/level_{lv:02d}.raw.pt"),games=12)
        reps=[(e[0],r[0]) for e,r in log if len(e)==1 and "conflict" in e[0]]
        bad=[];leak=0;worst=0
        for bs in env.b_starts:
            m=bs["memory"][who]; leak+=str(g) in m["recv"]; own=globals().setdefault("OWN",[]); own.append((lv,str(g) in m["on"],m["turns"].get(str(g))))
            # the same game under the masks, one step longer than the start
            full=next(e for e,r in reps if r["memory"] is bs["memory"])
            acts=next(ep["actions"] for es,rs in log if len(es)>1 for ep in rs if len(ep["actions"])>bs["t0"] and ep["actions"][:bs["t0"]].tolist()==full["actions"])
            idle=acts[:bs["t0"]+5].tolist()
            a=(await real(env,None,[dict(full,actions=idle)],comm=True,protocol=s5.PROTOCOL_STRICT))[0]
            b=(await real(env,None,[{"seed":0,"from":bs["key"],"t0":bs["t0"],"maxLen":5,"actions":idle[bs["t0"]:],"known":{"memory":bs["memory"]},"conflict":s5._no_double_flip_js_conflict(bs["cc"])}],comm=True,protocol=s5.PROTOCOL_STRICT))[0]
            x,y=a["obs"][bs["t0"]:],b["obs"]; k=min(len(x),len(y)); d=np.abs(x[:k]-y[:k]); worst=max(worst,float(d.max()))
            if d.max()>1e-3: bad.append((bs["t0"],k,sorted(set(np.argwhere(d>1e-3)[:,2].tolist()))[:12]))
        print("L",lv,"starts",n,"leaked memory",leak,"obs differ",len(bad),"max",worst,bad[:4],flush=True)
    s5.LevelEnv.play=real
for lv in (15,17,21,27,31): asyncio.run(go(lv))

print(sorted(set(map(str,OWN))))
