"""Weights for the rehearsal: the five levels of the trial (seed 1), the old v31 families on the other 19, all in the shape of now. Metadata made equal."""
import json,sys,shutil,torch
from pathlib import Path
sys.path.insert(0,'tools')
import pad_checkpoint as pc, stage05_train as s5, dag_pbrs as dp, teacher_obs as to
P=Path('experiments/stage05/diagnose_hidden_comm/pilot/weights/s1'); N=Path('experiments/stage05/diagnose_nocomm/retrain/weights/s1'); HC=Path('../hc')
import subprocess
def P5(f,lv):
    a='experiments/stage05/diagnose_hidden_comm/pilot/weights/s1' if f in s5.COMM else 'experiments/stage05/diagnose_nocomm/'+('report_trial' if lv in (17,27) else 'retrain')+'/weights/s1'
    o=Path('../reh_src')/f; o.mkdir(parents=True,exist_ok=True)
    for x in ('.pt','.json'):
        for r in ('origin/claude/stage05-diagnose-hidden-comm','origin/claude/stage05-diagnose-nocomm','origin/claude/strict-v33-mech2'):
            z=subprocess.run(['git','-C','../hc','show',f'{r}:{a}/{f}/level_{lv:02d}{x}'],capture_output=True)
            if not z.returncode: (o/f'level_{lv:02d}{x}').write_bytes(z.stdout); break
        else: print('none',f,lv,x)
    return o
O=Path('experiments/stage05/reh_teachers'); old=Path('../v31/experiments/stage05/teachers_v31')
for lv in dp.TRAIN_LEVELS:
    for f in (s5.VIEW,*s5.FAMILIES):
        src=(Path('experiments/stage05/teachers_v33_bases')/f if f==s5.VIEW else (P5(f,lv)) if lv in (15,17,21,27,31) else old/f)/f'level_{lv:02d}.pt'
        d=torch.load(src,map_location='cpu',weights_only=False)
        if d.get('obs_dim')!=to.OBS_DIM_V3: d=pc.pad(d)
        m=d['metadata']
        if f in s5.FAMILIES:
            m.update(scenario_rule=s5.SCENARIO_RULE,mix=[['none',.5],['mech1',.25],['mech2',.25]],distill=[18,16000],b_practice=None,backplay=True,seed=1,max_steps=800000,protocol=s5.PROTOCOL_STRICT if f in s5.COMM else None)
        (O/f).mkdir(parents=True,exist_ok=True); torch.save(d,O/f/f'level_{lv:02d}.pt')
        j=src.with_suffix('.json'); 
        if j.exists():
            q=json.loads(j.read_text()); q.update(seed=1,max_steps=800000); (O/f/j.name).write_text(json.dumps(q))
print(len(list(O.glob('*/*.pt'))), len(list(O.glob('*/*.json'))))
