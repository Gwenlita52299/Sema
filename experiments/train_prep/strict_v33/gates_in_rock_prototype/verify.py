import sys; sys.path.insert(0,__import__('os').path.dirname(__file__)); from proto import *
import collections, dag_pbrs as dp
A=.5
def run(pool,page,lv):
    n=collections.Counter(); bad=[]
    L=sv.level_of(lv); ref=ck.REFS[str(lv)]['actions']
    for mech,th in (('mech2','A'),('mech2','B'),('mech1',None)):
        c=cs.build_conflict_scenario(lv,mech,seed=1,**({'theta':th} if th else {'tau_priv':0}))
        env=pool.open(page,lv,ck.br.level_seed(lv),conflict=c,jitter_px=(0,0)); steps=set(range(5,len(ref),STEP))
        for t,a in enumerate(ref):
            if env.get_step_record()['mechanisms']['terminal']: break
            if t in steps:
                b=env.bodies(); _,new=both(env,A)
                for k,(g,trig,_) in enumerate(L.devices):
                    if trig: continue
                    env._call(ck.TAKE_OUT_JS,[k,True]); _,wo=both(env,A); env._call(ck.TAKE_OUT_JS,[k,False]); env._frames=None
                    for r in le.ROLES:
                        i=1-le.ROLES.index(r); px=int((np.abs(new[i]-wo[i]).max(2)>0).sum())
                        far=math.dist(b['chars'][r],b['devices'][k])>192; hid=c.hides(r,g,False)
                        if far or hid:
                            n['untold']+=1; n['untold, near but hidden by the rule']+=hid and not far
                            if px: bad.append([lv,mech,th,t,r,k,g,px])
                        else: n['told']+=1; n['told and in the picture']+=px>200
            env.step(*a)
    return n,bad
if __name__=='__main__':
    lvs=[int(x) for x in sys.argv[2:]]; STEP=int(sys.argv[1]); N=collections.Counter(); B=[]
    with le.LivePool(3) as pool:
        print('failed',pool.run(lvs,lambda i,lv:run(pool,i,lv),lambda _j,r:(N.update(r[0]),B.extend(r[1])) and False))
    print(dict(N),'drawn though untold:',B[:10],len(B))
