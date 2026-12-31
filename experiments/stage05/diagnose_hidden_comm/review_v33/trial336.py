"""New kernel with rule+REPORT on, against the trial kernel (hc) with diag.show + cfg.report. Run from rv."""
import hashlib, json, sys, time
from pathlib import Path
RV=Path.cwd(); HC=RV.parent/"hc"
sys.path.insert(0,str(RV/"tools"))
import numpy as np
import check_strict_v3 as ck, conflict_scenarios as cs, live_env as le, stage05_train as s5, strict_v3 as sv, batch_rollout as br, sidecar_events as se
assert Path(ck.__file__).is_relative_to(RV)
TRIALK=(HC/"tools/recorder/batch_rollout.js").read_text()
RULES=HC/"experiments/stage05/diagnose_nocomm/retrain"
rule=json.loads((RULES/"rule.json").read_text())["levels"]; ops=json.loads((RULES/"operators.json").read_text())["levels"]
def trial_rule(lv):
    none={"all":[],"gates":[]}; hid=ops[str(lv)]["hidden_from"]; g=cs.select_mech2_flip_group(lv)
    return {"mech1":rule[str(lv)]["mech1"],"mech2":{r:dict(none,gates=[x for x in g if x in hid[o]]) for r,o in (("fb","wg"),("wg","fb"))}}
def show(devs,h): return [{str(i):"hide" for i,d in enumerate(devs) if d["g"] is not None and (d["g"] in h[r]["all"] or (d["g"] in h[r]["gates"] and not d["trig"]))} for r in ("fb","wg")]
out={}
def one(i,lv):
    env=pool.open(i,lv,br.level_seed(lv)); H=s5.horizon(lv); w=ck.b64(br.random_weights_v3(lv))
    side=se.load_sidecar(lv); devs=[{"g":d.get("group"),"trig":d["role"]=="trigger"} for d in side["devices"]]; tr=trial_rule(lv)
    new,old,rng=[],[],np.random.default_rng([6000000,lv])
    for k in range(2):
        for (nm,c),(_,p) in zip(ck.scenarios(lv,k),ck.scenarios(lv,k,cs.PLAIN_FOG)):
            base={"seed":6000000+k,"jitter":s5._jitter_for(lv,6000000+k),"commActions":rng.integers(0,7,(H,2)).tolist()}
            if k: base["actions"]=np.stack([ck.wander(lv,r,H,rng) for r in (0,1)],1).tolist()
            new.append({**base,"conflict":c.to_js_config()})
            j=p.to_js_config(); m="mech2" if j.get("fog_enabled") else "mech1" if j.get("mask_remote_partner_signals") else None
            if m: 
                s=show(devs,tr[m])
                if s[0] or s[1]: j={**j,"diag":{"show":s,"poses":{}}}
            old.append({**base,"conflict":j})
    cfg={"maxSteps":H,"greedy":False,"obs":True,"travel":True,"dagNodes":br.serialize_dag_nodes(lv),"comm":True}
    run=lambda e,k:env._call("([w,c])=>window.__semaBatchRollout(w,c)",[w,{**cfg,"episodes":e,**k}])["episodes"]
    r=sv.kernel_rules(lv)
    a=run(new,{"protocol":"strict-v3.3","obsVersion":3,"rules":r})
    blind=run([{**e,"conflict":({**e["conflict"],"hidden":None,"hiding_rule":"plain-fog"} if e["conflict"] else None)} for e in new],{"protocol":"strict-v3.3","obsVersion":3,"rules":r})
    env._call("(s)=>{(0,eval)(s)}",TRIALK)
    b=run(old,{"protocol":"strict-v3.2","obsVersion":2,"rules":r,"report":True})
    diffs=[(n,k) for n,(x,y) in enumerate(zip(a,b)) for k in set(x)|set(y) if x.get(k)!=y.get(k)]
    dec=[br.decode(x,obs_dim=393) for x in a]
    return {"eps":len(a),"same":sum(x==y for x,y in zip(a,b)),"rule_matters":sum(x!=y for x,y in zip(a,blind)),"reports":sum(int(m[2]==6) for d in dec for m in d["messages"]),"diffs":diffs[:8],"fields":sorted(a[0])}
t=time.time()
def done(lv,r): out[lv]=r; print(lv,{k:v for k,v in r.items() if k!="fields"},round(time.time()-t),flush=True); return False
with le.LivePool(2) as pool: bad=pool.run(list(se.TRAIN_LEVELS),one,done)
print("failed",bad); print(out[15]["fields"])
print({k:sum(r[k] for r in out.values()) for k in ("eps","same","rule_matters","reports")})
