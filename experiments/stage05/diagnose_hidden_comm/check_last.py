"""end_weights() of trial.py must give the finished weights, not the unscaled ones that last.pt holds. No game is played, no result is read.
The end weights are compared bit by bit with the finished .pt where the chosen step is the last one, and with what training itself screened (steps.pt)."""
import json
import torch
import trial as tr

n = {}
for root in ("trial", "scratch"):
    for f in sorted((tr.HERE / root).rglob("level_*.last.pt")):
        st = f.with_name(f.name[:-8])
        if not st.with_suffix(".done").exists():
            continue
        fam, lv = st.parent.name, int(st.name[-2:])
        js = json.loads(st.with_suffix(".json").read_text())
        mine = tr.end_weights(fam, st, lv)[0].state_dict()
        raw = torch.load(f, map_location="cpu", weights_only=False)["actor"]
        assert not all(torch.equal(mine[k], raw[k]) for k in mine)
        same = lambda other: all(torch.equal(mine[k], other[k]) for k in mine)  # noqa: E731
        if js["selection"]["steps"] == js["history"][-1]["steps"]:
            n.setdefault((root, "finished .pt"), []).append(same(tr.tt.TeacherPolicy.from_checkpoint(st.with_suffix(".pt"), device="cpu").actor.state_dict()))
        if st.with_suffix(".steps.pt").exists():
            n.setdefault((root, "as screened"), []).append(same(torch.load(st.with_suffix(".steps.pt"), map_location="cpu", weights_only=False)[-1]))
for k, v in n.items():
    print(*k, f"{sum(v)} of {len(v)} identical")
