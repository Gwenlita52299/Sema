import json,gzip,sys
A='../hc/experiments/stage05/diagnose_nocomm/l15_long/weights/'
D=[(f,'experiments/stage05/teachers_v33/'+f+'/level_15') for f in ('oracle_comm','oracle_comm_gru','no_comm_mlp','no_comm_gru')]+[('long '+s+' '+f,A+s+'/'+f+'/level_15') for s in('s1','s2') for f in('oracle_comm_gru','no_comm_gru')]
for n,p in D:
    d=json.load(open(p+'.json')); print('\n==',n,{k:d.get(k) for k in('selection_win','max_steps','mix','distill','grad_steps','temperature','protocol','rl_mix')},d['selection'].get('steps'))
    if '-v' in sys.argv: print(d.keys())
    for h in d['history']: print(' ',h['steps'],h['win'],'T',h['temp'],'first',h.get('first'),'pace',h.get('pace'),'ok',h.get('ok'),'ent',h.get('ent'))
    print('  cand',[(c.get('steps'),c.get('temperature',c.get('temp')),[round(x,2) for x in (c.get('win') or c.get('screen') or {}).values()] if isinstance(c.get('win') or c.get('screen'),dict) else list(c)) for c in d['selection']['candidates']][::3])
