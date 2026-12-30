"""count.py old|new FAMILY OUT STEPS: a short run through the unchanged scripts; counts what is trained on. Prints no result of the training."""
import json, runpy, sys, io, contextlib
from collections import Counter
from pathlib import Path
R = Path('/tmp/claude-0/s/327046145107/scratchpad/diag'); sys.path.insert(0, str(R/'tools'))
import report_trial as rt
which, fam, out, steps = sys.argv[1:5]
seen, C, state = {}, {'distill': Counter(), 'rl': Counter()}, {'in': 'rl', 'asked': None, 'batch': None}
first = rt.use_groups
def hook():
    first(); s5 = sys.modules['stage05_train']
    sc, pa, tr, di, t = s5.scenario, s5.paired_scenario, s5.Shaping.trace, s5.distill, s5.train
    def scenario(level, mech, *a, **k):
        e, c = sc(level, mech, *a, **k); seen[id(c)] = (mech, c); return e, c
    def paired(level, mech, *a, **k):
        ps = pa(level, mech, *a, **k)
        for _, c in ps: seen[id(c)] = (mech, c)
        C[state['in']][mech + '_draws'] += 1
        return ps
    def trace(self, ep, st=None, cc=None, **k):
        if cc is None and st is None: return tr(self, ep, **k)
        m = 'start_later' if st is not None else seen.get(id(cc), ('?',))[0]
        C[state['in']][m + '_games'] += 1; C[state['in']][m + '_steps'] += int(ep['steps'])
        if state['in'] == 'rl' and sum(v for n, v in C['rl'].items() if n.endswith('_steps')) > 0.95 * float(steps): raise Done
        return tr(self, ep, st, cc, **k)
    async def distill(*a, **k):
        state['in'], state['batch'] = 'distill', k.get('batch', 10000)
        try: return await di(*a, **k)
        finally: state['in'] = 'rl'
    async def train(*a, **k):
        state.update(asked=k['max_steps'], rounds=k['rounds'], MIX=s5.MIX); k['max_steps'] = float(steps); k['rounds'] = 2; return await t(*a, **k)
    s5.scenario, s5.paired_scenario, s5.Shaping.trace, s5.distill, s5.train = scenario, paired, trace, distill, train
class Done(BaseException): pass
rt.use_groups = hook
sys.argv = ['x', '--family', fam, '--seed', sys.argv[5], '--out', out] + (['--level', '31'] if which == 'old' else [])
script = R/'tools/report_train.py' if which == 'old' else R/'experiments/stage05/diagnose_hidden_comm/pilot/calm_train.py'
try:
    with contextlib.redirect_stdout(io.StringIO()): runpy.run_path(str(script), run_name='__main__')
except Done: pass
print(json.dumps({'which': which, 'family': fam, **{k: v for k, v in state.items() if k != 'in'}, **{k: dict(sorted(v.items())) for k, v in C.items()}}, indent=1))
