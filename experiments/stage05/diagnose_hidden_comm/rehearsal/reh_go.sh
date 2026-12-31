# whole path on the repaired programs, in the clone
cd /tmp/claude-0/s/319177083035/scratchpad/reh; export OMP_NUM_THREADS=1 SEMA_CHROMIUM=/opt/pw-browsers/chromium; S=experiments/stage05
X() { echo; echo "== $1 $(date -u +%H:%M:%S)"; shift; "$@" 2>&1 | grep -v "proxy\|gvt1\|Use the\|If a host\|^usage\|^  *\[-" | tail -${TAIL:-3} | cut -c1-500; }
save() { git add -A; git commit -qm "REHEARSAL $1"; [ "$2" = nopush ] || { git push -q origin HEAD:rehearsal; git fetch -q origin; }; }
P=".venv/bin/python ../reh.py"
rm -f $S/*opened.json $S/conflict_set*.json
git -C ../hc archive 74fee94a1d94fc9210807746885a0a250e4ef932 tools configs tests | tar x; save "code 74fee94"
TAIL=8 X "step 1" $P select
ls $S/*opened* $S/conflict*
X "channel, list not committed" $P select --channel
save list nopush; X "channel, not pushed" $P select --channel
git push -q origin HEAD:rehearsal; git fetch -q origin
X "channel, cut short" timeout -s KILL 40 $P select --channel; pkill -KILL -f "reh.py select"; sleep 2; ls $S/*opened*
X "channel again" $P select --channel
TAIL=30 X "channel resumed" $P select --channel --resume
X "test, families not committed" $P test
save families
X "test without approval" $P test
echo '{"seed0": 1500000000, "pairs": 128, "approved": "REHEARSAL"}' > $S/final_test_approved.json; save approval; X "approval of other seeds" $P test
echo '{"seed0": 1299502000, "pairs": 128, "approved": "REHEARSAL"}' > $S/final_test_approved.json; save approval2
printf x >> $S/reh_teachers/oracle_comm/level_15.pt; X "test, weights changed" $P test; git checkout -q $S/reh_teachers
X "report before games" $P test --report
X "test, cut short" timeout -s KILL 60 $P test; pkill -KILL -f "reh.py test"; sleep 2; ls $S/*opened*
X "test again" $P test
X "report half way" $P test --report
TAIL=12 X "test resumed" $P test --resume
echo "== end $(date -u +%H:%M:%S)"
X "resume when played" $P test --resume
X "test again when done" $P test
cp $S/oracle_delta.json ../first_report.json; save result
echo "# changed" >> tools/stage05_bench.py; X "report, code not committed" $P test --report; git checkout -q tools
TAIL=2 X "report anew" $P test --report
cp $S/episodes.json /tmp/ep; sed -i '1s/"win":true/"win":false/' $S/episodes.json; X "report, games changed" $P test --report; cp /tmp/ep $S/episodes.json
