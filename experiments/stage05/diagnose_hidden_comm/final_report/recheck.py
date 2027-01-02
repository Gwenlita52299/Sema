"""Independent of the tools: recompute the report from episodes.json; compare the five levels of the trial with its recorded games.  python recheck.py DIR(repo) [notrial]"""
import gzip,json,sys
import numpy as np
D=sys.argv[1]+'/experiments/stage05/'
L={x['level']:x for x in json.load(open(D+'episodes.json'))}; rep=json.load(open(D+'oracle_delta.json')); S=json.load(open(D+'conflict_set.json')); C=json.load(open(D+'conflict_set_channel.json'))
def pw(lv,f):
    e=L[lv]['families'][f]['episodes']['mech2']; g={}
    for x in e: g.setdefault(x['seed'],{})[x['theta']]=int(x['win'])
    assert all(set(v)=={'A','B'} for v in g.values()) and len(g)==len(e)//2,(lv,f)
    return np.array([[v['A'],v['B']] for _,v in sorted(g.items())])
def boot(P,fl,seed=7,n=20000):
    r=np.random.default_rng(seed); out=np.empty(n)
    for t in range(n):
        z=[]
        for i in r.integers(0,len(P),len(P)):
            c,b=P[i]; k=r.integers(0,len(c),len(c)); z.append(c[k].mean()-max(b[k].mean(),fl))
        out[t]=np.mean(z)
    return np.percentile(out,[2.5,97.5])
ids=S['chosen']['mech2']; R=rep['real_conflict']['mech2']; assert R['levels']==ids
P,Q=[],[]
for lv in ids:
    fam=C['channel_family']['mech2'][str(lv)]['family']; nc=S['levels']['mech2'][str(lv)]['strong_no_comm']
    c,b=pw(lv,fam),pw(lv,nc); P.append((c.mean(1),b.mean(1))); x=R['per_level'][str(lv)]
    d=c.mean()-max(b.mean(),.5); assert abs(d-x['delta'])<1e-9 and abs(c.mean()-b.mean()-x['plain_delta'])<1e-9 and x['oracle']==fam and x['strong_no_comm']==nc
    none={f:np.mean([e['win'] for e in L[lv]['families'][f]['episodes']['none']]) for f in (fam,nc)}
    assert x['qualified']==all(v>=.9 for v in none.values()); 
    if x['qualified']: Q.append(P[-1])
    print(lv,fam,nc,round(c.mean(),3),round(b.mean(),3),round(d,3),none)
for name,X,T,fl in (('main',P,R,.5),('plain',P,R['plain'],0.),('qualified',Q,R['qualified'],.5)):
    if not X: print(name,'none',T); continue
    m=np.mean([c.mean()-max(b.mean(),fl) for c,b in X]); ci=boot(X,fl); print(name,len(X),round(m,4),ci.round(4),'report',round(T['delta'],4),np.round(T['ci95'],4),T.get('result'))
    assert abs(m-T['delta'])<1e-9 and np.abs(ci-T['ci95']).max()<.015
    if name!='qualified': assert T['result']==('INSUFFICIENT_SCENARIOS' if len(X)<4 else 'PASS' if m>=.25 and T['ci95'][0]>0 else 'FAIL')
unf={lv:{f:np.mean([e['win'] for e in v['episodes']['none']]) for f,v in x['families'].items() if not f.endswith(' cut') and np.mean([e['win'] for e in v['episodes']['none']])<.9} for lv,x in L.items()}
assert {int(k):v for k,v in rep['not_for_production'].items()}=={k:v for k,v in unf.items() if v}
print('unfit rows',sum(map(len,unf.values())), 'games', {m:len(L[ids[0]]['families']['no_comm_mlp']['episodes'][m]) for m in('none','mech1','mech2')})
if 'notrial' not in sys.argv:
    n=bad=0; miss=set()
    W='hc/experiments/stage05/diagnose_hidden_comm/pilot/'
    for fn in ('games_comm','games_nocomm'):
        for line in gzip.open(W+fn+'.jsonl.gz','rt'):
            g=json.loads(line)
            if g['train_seed']!=1 or g['weights']!='chosen' or g['cond'] not in('normal','muted'): continue
            fam=g['family']+(' cut' if g['cond']=='muted' else '')
            idx=L[g['level']].setdefault('_i',{}); 
            if fam not in idx: idx[fam]={(m,e['seed'],e['theta']):e for m in('none','mech2') for e in L[g['level']]['families'][fam]['episodes'][m]}
            e=idx[fam].get((g['mech'],g['seed'],g['theta']))
            if e is None: miss.add((g['level'],fam,g['mech'])); continue
            n+=1; bad+=(e['win'],e['outcome'],e['steps'])!=(g['win'],g['outcome'],g['steps'])
    print('same games as the trial:',n,'different:',bad,'missing',miss)
