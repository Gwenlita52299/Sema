"""The programs as they are, on seeds of the diagnosis and with the weights of the rehearsal.  python reh.py select|test ARGS   (in the clone `reh`)"""
import os,sys
sys.path.insert(0,'tools')
import stage05_bench as sb, stage05_conflict_set as cset, stage05_train as s5
assert s5.ROOT.name=='reh'
E=os.environ.get
cset.SET_SEED0=int(E('SEL','1299600000')); sb.TEST_SEED0=int(E('TST','1299502000'))
cset.NO_COMM_MAX=float(E('NC','0.7')); 
if E('PAIRS'): cset.SET_PAIRS=sb.TEST_PAIRS=int(E('PAIRS'))
assert max(cset.SET_SEED0,sb.TEST_SEED0)<1_299_900_000
what,sys.argv=sys.argv[1],['x','--teachers',E('T','experiments/stage05/reh_teachers'),*sys.argv[2:]]
if what=='select': sys.argv+=['--out','experiments/stage05/conflict_set.json']
print('return',(cset if what=='select' else sb).main())
