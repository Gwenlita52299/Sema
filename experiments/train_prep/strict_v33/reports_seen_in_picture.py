"""Of the reports that the partner of the operator may say in the games of view (diagnosis seeds): for how many does its own picture show the
state? It does if the gate can be seen, or if it is gone from a place near enough to be seen there. Run from the root, after gates_in_rock.py."""
import sys,json,asyncio; sys.path[:0]=['tools']
from pathlib import Path
import numpy as np
import stage05_conflict_set as c, stage05_train as s5, conflict_scenarios as cs, strict_v3 as sv, stage05_bench as sb
T=Path('experiments/stage05/teachers_v33_bases')
occ=json.load(open('experiments/train_prep/strict_v33/gates_in_rock.json'))
def info(lv):
    d={}
    for l,g,n,ty,nm,op,xy,px in occ:
        if l==lv: d.setdefault((g,n),{})[nm]=(xy,px>8)
    return d
async def one(lv,sem,pairs=64,seed0=1_299_514_000):
    async with sem, s5.LevelEnv(lv,points=1) as env:
        group,=s5.select_mech2_flip_group(lv); who=cs.operator_of(lv,group); blind=('fb','wg').index(who)
        pol=c.teacher(T,s5.VIEW,lv); sets=s5.eval_set(lv,'mech2',2*pairs,seed0); temp=float(pol.metadata.get('temperature',0)); I=info(lv)
        say=[0 if r==blind else sv.REPORT for r in (0,1)]; A=[];B=[]; n=collections.Counter()
        for k in range(0,len(sets),8):
            part=sets[k:k+8]
            seen=await env.play(s5.at_temperature(pol.actor,temp),[dict(e,conflict=s5.lift(x).to_js_config()) for e,x in part],comm=False,greedy=not temp,obs=False,protocol=None)
            told=await env.play(None,[dict(e,actions=v['actions'].tolist(),commActions=[say]*v['steps']) for (e,_),v in zip(part,seen)],comm=True,greedy=False,obs=False,protocol=s5.PROTOCOL_STRICT)
            def ev(ep):
                P=np.vstack([ep['states'][:1],ep['states']]); alln=[];good=[]
                for m in ep['messages']:
                    if m[2]!=6: continue
                    g=m[3]; pos=P[m[0]-1][[4*m[1],4*m[1]+1]]
                    ok=False
                    for (gg,_),st in I.items():
                        if gg!=g: continue
                        cur=st['moved' if m[5] else 'rest']; 
                        near=np.hypot(*(pos-np.array(cur[0])))<=192
                        ok|= near and (cur[1] or np.hypot(*(pos-np.array(st['rest' if m[5] else 'moved'][0])))<=192)
                    n['report',bool(m[5])]+=1; n['noevid',bool(m[5])]+=not ok
                    if g==group: 
                        n['G report',bool(m[5])]+=1; n['G noevid',bool(m[5])]+=not ok
                        alln.append(m[0]); 
                        if ok: good.append(m[0])
                return (alln or [None])[0],(good or [None])[0]
            for i in range(0,len(part),2):
                f=c.decision([c.operations(env.devices,seen[i+j],group,blind) for j in(0,1)])
                if f is None or any(seen[i+j]['outcome']!='success' for j in(0,1)): continue
                g,dec=f; h=[ev(told[i+j]) for j in (g,1-g)]
                A.append([dec,h[0][0],h[1][0]]); B.append([dec,h[0][1],h[1][1]])
        print(lv,group,'pairs',len(A),'in time',c.share_in_time(A),'with evidence in the picture',c.share_in_time(B),dict(n),B[:3],flush=True)
import collections
async def main():
    sem=asyncio.Semaphore(3); await asyncio.gather(*(one(l,sem) for l in (15,17,21,27,31)))
asyncio.run(main())
