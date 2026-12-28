"""Level 8 trial: the three seeds of `view` with the waypoint on the ball against the three on the button, on the same games.

  python tools/compare_l8_ball_trial.py BUTTON_DIR BALL_DIR OUT.json    # each holds s0, s1, s2 /view/level_08.{json,episodes.json.gz}
"""
import json,sys,gzip,collections,math,statistics as st
def binom(b,c):
    n=b+c; k=min(b,c)
    return min(1,2*sum(math.comb(n,i) for i in range(k+1))/2**n) if n else 1
out={}
for s in(0,1,2):
    got={}
    for w,base in(("button",f"{sys.argv[1]}/s{s}/view/level_08."),("ball",f"{sys.argv[2]}/s{s}/view/level_08.")):
        d=json.load(open(base+"json")); E=json.load(gzip.open(base+"episodes.json.gz")); c=d["chosen"]
        ep=next(x for x in E if x["steps"]==c["steps"] and x["temp"]==c["temp"])["episodes"]
        got[w]=ep,d
        print(s,w,"B_L",d["active_budget"],"P90",d["t_nom_view"],"chosen",c["steps"],c["temp"],{k:len(v) for k,v in ep.items()}, "candidates",[(x["steps"],{k:round(v,2) for k,v in x["confirm"].items()} if "confirm" in x else None) for x in d["candidates"]] )
        r=out.setdefault(f"seed {s}",{}).setdefault(w,{"B_L":d["active_budget"],"P90":d["t_nom_view"],"chosen_steps":c["steps"],"temp":c["temp"],"confirm":c["confirm"]})
        for k,v in ep.items():
            o=collections.Counter(e["outcome"] for e in v); ws=[e["steps"] for e in v if e["win"]]
            r.setdefault("games",{})[k]={"n":len(v),"win":sum(e["win"] for e in v),"active_win":sum(e["active_win"] for e in v),"outcome":dict(o),"median_win_steps":st.median(ws) if ws else None,"limits":sorted({e["active_budget"] for e in v})}
            print("   ",k,r["games"][k])
    for k in got["ball"][0]:
        for key in("win",):
            for th in((None,) if k=="none" else (0,80) if k=="mech1" else ("A","B")):
                a={e["seed"]:e[key] for e in got["button"][0][k] if th is None or th==(e["theta"] if k=="open" else e["tau"])}; b={e["seed"]:e[key] for e in got["ball"][0][k] if th is None or th==(e["theta"] if k=="open" else e["tau"])}
                com=set(a)&set(b); g=sum(b[x] and not a[x] for x in com); l=sum(a[x] and not b[x] for x in com)
                out[f"seed {s}"].setdefault("paired",{})[k+("" if th is None else "_"+str(th))]={"n":len(com),"gained":g,"lost":l,"p":binom(g,l)}
                print("  pair",k,th,len(com),"gained",g,"lost",l,"p",round(binom(g,l),4))
json.dump(out,open(sys.argv[3],"w"),indent=1)
