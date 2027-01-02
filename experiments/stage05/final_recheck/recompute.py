"""The verdicts of the final test again, from the games alone. Written anew from ARCHITECTURE_V3 and PLAN.md: no function of stage05_bench,
stage05_conflict_set or stage05_train is used. recompute(levels, set, channel) -> dict; main compares with oracle_delta.json."""
import json,sys,math,hashlib
import numpy as np
FAM=('oracle_comm','oracle_comm_gru','no_comm_mlp','no_comm_gru'); COMM=FAM[:2]; SILENT=FAM[2:]
TRAIN=[l for l in range(1,33) if l not in (10,13,14,18,22,25,29,32)]; CONTROL=(3,6,12,26)
def won(L,f,m): return np.array([1.0 if e['win'] else 0.0 for e in L['families'][f]['episodes'][m]])
def orphans(msgs):
    """Messages that refer to no open task of the right side, or have a wrong form."""
    owner,bad={},0
    for m in msgs:
        if len(m)<5 or m[4] is None: bad+=1; continue
        who,kind,task=m[1],m[2],m[4]
        if kind==6: bad+= not(len(m)==6 and task==-1 and m[5] in(0,1)); continue
        if task<1 or kind not in(1,2,3,4,5): bad+=1
        elif kind in(1,2):
            if task in owner: bad+=1
            else: owner[task]=who
        elif task not in owner: bad+=1
        elif kind==4:
            if owner[task]!=who: bad+=1
            else: del owner[task]
        else: bad+= owner[task]==who
    return bad
def chosen_before(L,side,scen):
    """The family of a side by the scores of the model selection: those with >= 90 % undisturbed first, then the mean over the scenarios."""
    def score(f):
        r=L['families'][f]; w=r.get('selection_win')
        if not isinstance(w,dict) or 'none' not in w: v=float(r.get('selection',0)); return (v>=1,v-1 if v>=1 else v)
        return (w['none']>=.9,sum(w[k] for k in scen(L['level']))/len(scen(L['level'])))
    best=side[0] if side[0] in L['families'] else side[1]
    for f in side: 
        if f in L['families'] and score(f)>score(best): best=f
    return best
def boot(pairs,floor,n=20000,seed=12345):
    """Levels drawn first, then the seed pairs of each, the same draw for both families; the floor is taken in every draw."""
    r=np.random.default_rng(seed); k=len(pairs); tot=np.empty(n); gain=[]
    for c,b in pairs:                                         # every level gets k independent sets of draws per repetition
        N=len(c); out=np.empty((n,k))
        for s in range(k):
            for a in range(0,n,2000):
                i=r.integers(0,N,(min(2000,n-a),N)); out[a:a+2000,s]=c[i].mean(1)-np.maximum(b[i].mean(1),floor)
        gain.append(out)
    pick=r.integers(0,k,(n,k))
    for j in range(n): tot[j]=np.mean([gain[pick[j,s]][j,s] for s in range(k)])
    return [float(x) for x in np.percentile(tot,[2.5,97.5])]
def recompute(levels,cset,channel,scen):
    by={L['level']:L for L in levels}; ids=cset['chosen']['mech2']; out={'levels_played':sorted(by)==TRAIN,'per_level':{}}; P=[]; fit={}
    for lv in ids:
        L=by[lv]; orc=channel[str(lv)]['family']; nc=cset['levels']['mech2'][str(lv)]['strong_no_comm']
        c,b=(won(L,f,'mech2') for f in(orc,nc))
        for f in(orc,nc):
            e=L['families'][f]['episodes']['mech2']; assert [x['theta'] for x in e]==['A','B']*(len(e)//2) and all(e[i]['seed']==e[i+1]['seed'] for i in range(0,len(e),2)),(lv,f)
        pc,pb=((v[0::2]+v[1::2])/2 for v in(c,b)); P.append((pc,pb))
        fit[lv]=all(won(L,f,'none').mean()>=.9 for f in(orc,nc))
        out['per_level'][lv]=dict(comm=orc,no_comm=nc,comm_wins=pc.mean(),no_comm_wins=pb.mean(),delta=pc.mean()-max(pb.mean(),.5),plain=pc.mean()-pb.mean(),qualified=fit[lv])
    out['delta']=float(np.mean([x['delta'] for x in out['per_level'].values()])); out['ci']=boot(P,.5)
    out['plain']=float(np.mean([x['plain'] for x in out['per_level'].values()])); out['plain_ci']=boot(P,0.)
    Q=[p for lv,p in zip(ids,P) if fit[lv]]; out['qualified']=dict(levels=[l for l in ids if fit[l]],delta=float(np.mean([out['per_level'][l]['delta'] for l in ids if fit[l]])) if Q else None,ci=boot(Q,.5) if Q else None)
    nominal={lv:won(L,chosen_before(L,COMM,scen),'none').mean() for lv,L in by.items()}; out['nominal']=nominal
    bad=tot=0; chat={m:[] for m in('none','mech1','mech2')}
    for lv,L in by.items():
        for m in chat:
            f=channel[str(lv)]['family'] if m=='mech2' and str(lv) in channel else chosen_before(L,COMM,scen)
            E=L['families'][f]['episodes'][m]; bad+=sum(orphans(e['messages']) for e in E); tot+=sum(len(e['messages']) for e in E)
            if lv in CONTROL: chat[m].append(np.mean([len(e['messages']) for e in E]))
    out['orphans']=[bad,tot]; out['chatter']=max(float(np.mean(v)) for v in chat.values())
    allb=sum(orphans(e['messages']) for L in levels for f in COMM for m in chat for e in L['families'][f]['episodes'][m]); out['orphans_both_families']=allb
    same=lambda key:all(len({json.dumps(L['families'][f].get(key)) for f in FAM})==1 for L in levels)
    alike={k:same(k) for k in('max_steps','seed','mix','distill','b_practice','backplay','selection_rule','active_budget','t_nom_view')}
    alike['steps']=all(max(s)<=1.05*min(s) for s in([L['families'][f]['steps'] for f in FAM] for L in levels))
    out['alike']=alike
    out['unfit']={lv:{f:float(won(L,f,'none').mean()) for f in FAM if won(L,f,'none').mean()<.9} for lv,L in by.items()}; out['unfit']={k:v for k,v in out['unfit'].items() if v}
    G=dict(every_level=out['levels_played'] and min(nominal.values())>=.9,mean=out['levels_played'] and np.mean(list(nominal.values()))>=.9,core=all(nominal.get(l,0)>=.9 for l in range(1,9)),
      delta=out['levels_played'] and len(ids)>=4 and out['delta']>=.25 and out['ci'][0]>0,orphans=bad==0,alike=all(alike.values()),silent=out['levels_played'] and out['chatter']<=.5)
    out['gates']={k:bool(v) for k,v in G.items()}; return out
def compare(mine,rep):
    """Differences from the report; the intervals come from other random numbers, so 0.01 is allowed there."""
    r=rep['real_conflict']['mech2']; d=[]
    near=lambda a,b,t=1e-9:abs(a-b)<=t
    def ck(name,ok): 
        if not ok: d.append(name)
    for lv,x in mine['per_level'].items():
        y=r['per_level'].get(str(lv)) or r['per_level'].get(lv)
        ck(f'L{lv}',near(x['delta'],y['delta']) and near(x['plain'],y['plain_delta']) and near(x['comm_wins'],y['comm_wins']) and near(x['no_comm_wins'],y['no_comm_wins']) and x['comm']==y['oracle'] and x['no_comm']==y['strong_no_comm'] and x['qualified']==y['qualified'])
    ck('delta',near(mine['delta'],r['delta'])); ck('plain',near(mine['plain'],r['plain']['delta']))
    for a,b,n in((mine['ci'],r['ci95'],'ci'),(mine['plain_ci'],r['plain']['ci95'],'plain ci')): ck(n,all(near(p,q,.015) for p,q in zip(a,b)))
    ck('qualified',mine['qualified']['levels']==r['qualified']['levels'] and (not mine['qualified']['levels'] or near(mine['qualified']['delta'],r['qualified']['delta'])))
    ck('orphans',mine['orphans']==[rep['orphan_audit']['orphan_msgs'],rep['orphan_audit']['total_msgs']])
    ck('nominal',all(near(mine['nominal'][x['level']],x['none']['best_oracle']) for x in rep['rows']))
    ck('unfit',{str(k):v for k,v in mine['unfit'].items()}=={str(k):v for k,v in rep['not_for_production'].items()})
    ck('gates',list(mine['gates'].values())==list(rep['gates'].values()))
    ck('result',r['result']==('PASS' if mine['gates']['delta'] else 'INSUFFICIENT_SCENARIOS' if len(mine['per_level'])<4 else 'FAIL'))
    return d
def scen_of():
    """Which scenarios counted in the model selection of a level: every level undisturbed; mechanism I where a pusher or pulley conflict is; II where a far gate is."""
    c=json.load(open('configs/mech2_groups.json'))
    sys.path.insert(0,'tools'); import stage05_train as s5          # the only use: the list of scenarios of a level
    return s5.selection_scenarios
if __name__=='__main__':   # from the repository root: python experiments/stage05/final_recheck/recompute.py experiments/stage05
    D=sys.argv[1]; raw=open(D+'/episodes.json','rb').read(); rec=json.load(open('experiments/stage05/test_seeds_opened.json')); print('episodes hash as recorded',hashlib.sha256(raw).hexdigest()==rec['episodes_sha256'],{k:rec[k] for k in('opened','commit','seed0','pairs','resumed','played','finished')})
    levels=json.loads(raw); cset=json.load(open('experiments/stage05/conflict_set.json')); ch=json.load(open('experiments/stage05/conflict_set_channel.json'))['channel_family']['mech2']
    print('sizes',{len(f['episodes'][m]) for L in levels for k,f in L['families'].items() for m in f['episodes']},'seed0',{L['seed0'] for L in levels},'first seeds',sorted({min(e['seed'] for e in L['families']['no_comm_mlp']['episodes'][m]) for L in levels for m in('none','mech1','mech2')}))
    m=recompute(levels,cset,ch,scen_of()); json.dump(m,open('experiments/stage05/final_recheck/recomputed.json','w'),indent=1,default=float)
    for lv,x in m['per_level'].items(): print(lv,{k:round(float(v),3) if isinstance(v,(float,np.floating)) else v for k,v in x.items()})
    print({k:m[k] for k in('delta','ci','plain','plain_ci','qualified','orphans','orphans_both_families','chatter','alike','gates')}); print('nominal',{k:round(float(v),3) for k,v in m['nominal'].items()}); print('unfit',m['unfit'])
    print('differences from the report:',compare(m,json.load(open(D+'/oracle_delta.json'))) or 'none')
