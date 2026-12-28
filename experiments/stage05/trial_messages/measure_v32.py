"""measure.py for the rules strict-v3.2: the same seeds, games and definitions, so that the numbers can stand side by side.

usage: measure_v32.py TEACHER_DIR OUT.json [LEVEL ...]. New: requests, RELEASEs and expired tasks as shares of the requests, and the win rate
with the channel cut (same games). Crossing is decided by mech_validator, not by the kernel.
"""
import sys,asyncio,collections,json; sys.path.insert(0,'tools')
import numpy as np, stage05_train as s5, strict_v3 as sv, train_teacher as tt, gen_teacher_data as gtd, mech_validator as mv, sidecar_events as se
from pathlib import Path
from types import SimpleNamespace
N=64; NAMES=gtd.COMM_PRIMITIVES; R=('fb','wg')
def q(v): return None if not v else dict(n=len(v),p10=float(np.percentile(v,10)),median=float(np.median(v)),p90=float(np.percentile(v,90)),share_le_10=round(float(np.mean(np.array(v)<=10)),3),share_le_20=round(float(np.mean(np.array(v)<=20)),3))
async def one(d,fam,lv):
    side=se.load_sidecar(lv); comm=gtd.TeacherComm(lv,side); out={}
    async with s5.LevelEnv(lv,points=1) as env:
        p=tt.TeacherPolicy.from_checkpoint(Path(d)/fam/f'level_{lv:02d}.pt',device='cpu'); assert p.metadata['protocol']==sv.PROTOCOL; T=float(p.metadata.get('temperature',0)); w=s5.at_temperature(p.actor,T)
        for m in ('none','mech1','mech2'):
            if m!='none' and not (s5.is_mech1_temporal_conflict(lv) if m=='mech1' else lv in (1,2,4,7,8,9,11,15,16,17,19,20,21,23,24,27,28,30,31)): continue
            cf=[]
            for k in range(N): cf+=[s5.scenario(lv,'none',1_020_000+k)] if m=='none' else list(s5.paired_scenario(lv,m,1_020_000+k))
            eps=await env.play(w,[c for c,_ in cf],comm=True,greedy=not T,protocol=s5.PROTOCOL_STRICT,obs=False)
            off=await env.play(w,[c for c,_ in cf],comm=True,greedy=not T,protocol=s5.PROTOCOL_STRICT,obs=False,cut=True)
            cnt=collections.Counter(); gone=sum(len(e['expired']) for e in eps); rep=tot=0; why=collections.Counter(); byk=collections.defaultdict(list); gap=[]; dur=[]; unrel=0; acts=[]
            for e in eps:
                pos=np.vstack([env.shape.spawn[None],e['states']]); seen=set(); tasks={}; last={}
                at=lambda role,t:(float(pos[t,4*role]),float(pos[t,4*role+1]))
                for t,s,c,g,tid in ([int(v) for v in x] for x in e['messages']):
                    key=(s,c,g); tot+=1; rep+=key in seen; seen.add(key); cnt[NAMES[c]]+=1
                    here=at(s,max(t-1,0))                       # decided one step before it is delivered
                    if c in (1,2):
                        grp=None if g<0 else g
                        dev=min((x for x in side['devices'] if x.get('role')!='trigger' and x.get('group')==grp and (grp is not None or x['type']=='pulley')),key=lambda x:np.hypot(x['x']-here[0],x['y']-here[1]))
                        msg=gtd.build_comm_header(NAMES[c],color=se.group_color(grp),obj=str(dev['type']),cell=(int(dev['x']//128),int(dev['y']//128)))
                        tasks[tid]=dict(msg=msg,sent_from=here,group=grp,zone=sv.zone_of(sv.level_of(lv).passages,grp,here),**{'from':R[s]},t=t)
                        if (s,g) in last: gap.append(t-last.pop((s,g)))
                    if c==4:
                        k=tasks.pop(tid); fq=SimpleNamespace(task_for=lambda r,pr:tid,open={tid:k}); hdr,info=gtd.reference_header(fq,R[s],'RELEASE',side)
                        res=mv.validate_message(hdr,R[s],0,[{'mechanisms':{'chars':{R[s]:{'x':here[0],'y':here[1]}}}}],side,task_info=info)
                        why[res.reason]+=1; byk[k['msg'].split()[0]].append(res.valid); dur.append(t-k['t']); last[(s,g)]=t
                unrel+=len(tasks)-len(e['expired'])
            asked=cnt['NEED']+cnt['HOLD']
            out[m]=dict(games=len(eps),win=float(np.mean([e['outcome']=='success' for e in eps])),win_cut=float(np.mean([e['outcome']=='success' for e in off])),requests=asked,released_of_requests=round(cnt['RELEASE']/max(1,asked),3),expired=gone,expired_of_requests=round(gone/max(1,asked),3),msgs_per_game=round(tot/len(eps),2),repeat_rate=round(rep/max(tot,1),3),kinds=dict(cnt),
                release_crossed=round(sum(map(sum,byk.values()))/max(1,cnt['RELEASE']),3),release_by_request={k:[int(sum(v)),len(v)] for k,v in byk.items()},reasons=dict(why),open_to_release=q(dur),release_to_same_request=q(gap),releases_followed_by_same_request=round(len(gap)/max(1,cnt['RELEASE']),3),open_at_the_end=unrel)
            print(fam,lv,m,json.dumps(out[m]),flush=True)
    return out
async def main():
    res={f:{lv:await one(sys.argv[1],f,lv) for lv in map(int,sys.argv[3:] or (1,4))} for f in s5.COMM}
    Path(sys.argv[2]).write_text(json.dumps(res,indent=1))
asyncio.run(main())
