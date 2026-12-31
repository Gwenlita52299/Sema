"""Replays the winning games of swap_rest/swap/level_16_group_3.json from the start, under the hiding rule, and lists who pulled what."""
import sys,asyncio,json; sys.path.insert(0,'tools')
import numpy as np, diag_hideable as dh, diag_retrain_eval as de, diag_train as dt, stage05_train as s5
async def main():
  j=json.load(open('/tmp/claude-0/s/319177083035/scratchpad/hc/experiments/stage05/diagnose_hidden_comm/swap_rest/swap/level_16_group_3.json'))
  rule=dh.rule_for(16,'mech2',3,json.loads((de.D/'rule.json').read_text())['levels']); print(rule)
  S={(c.seed,c.phase_theta):dh.flipped(c,3) for _,c in s5.eval_set(16,'mech2',64,1299508000)}
  async with s5.LevelEnv(16,points=1) as env:
    for r in j['rows']:
      if not r['wins']: continue
      w=r['wins'][0]; c=S[r['seed'],r['busy']]
      e={"seed":c.seed,"conflict":c.to_js_config(),"jitter":s5._jitter_for(16,c.seed),"actions":w['actions']}
      z,=await env.play(None,[dt.with_rule(e,env.devices,rule)],comm=False,greedy=False,obs=True,protocol=None)
      print(r['seed'],r['busy'],z['outcome'],z['steps'],{k:w[k] for k in('strict','left_X','saw','pull','operator_pulled')},'know',r['t_know'])
      P=np.vstack([z['states'][:1],z['states']])
      for t,_f,k,v in z['events']:
        d=env.devices[k]
        if d['trig']: print('  ',t,'group',d['g'],d['type'],'v',v,'dist fb/wg',[round(float(np.hypot(P[t+1,4*q]-d['x'],P[t+1,4*q+1]-d['y']))) for q in(0,1)])
asyncio.run(main())
