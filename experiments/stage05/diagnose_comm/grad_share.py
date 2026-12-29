"""How much of a training step of a teacher with a channel goes to the channel? No training: gradients are measured, no weight is changed.

  .venv/bin/python experiments/stage05/diagnose_comm/grad_share.py

One batch of games as in training (seeds of the training generator, below 2^30 and modulo 1_000_000 for the scenario), with the schedules that
held at that step and two sets of weights: `last`, and `start` = right after the distillation, where that checkpoint was the selected one (the
only one kept). Its actor comes from the policy file with the input scaling taken out again; the critic is that of `view`, with which the
fine-tuning starts. For every minibatch of one epoch the gradient of
the actor is taken twice on the same data: with all losses (g) and with the movement losses alone (m). c = g - m belongs to the channel.
  share  |c| / |m| over the weights that both uses share (everything but the outputs of the messages)
  cos    cosine of c and m there: below 0 the two pull against each other
  clip   what is left of the movement gradient after clipping at 0.5, with and without the losses of the channel
"""
import asyncio
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import stage05_train as s5  # noqa: E402
import train_teacher as tt  # noqa: E402

T, LEVELS = ROOT / "experiments/stage05/teachers_v31", (11, 15, 17, 21, 23, 24, 27, 30)


class Done(Exception):
    pass


async def one(lv: int, fam: str, which: str, tmp: Path) -> dict:
    meta = json.loads((T / fam / f"level_{lv:02d}.json").read_text())
    steps = meta["selection"]["steps"] if which == "start" else meta["history"][-1]["steps"]
    frac = min(1.0, steps / 8e5)
    found: dict = {}

    async def no_distill(learner, *_, **__):
        if which == "last":
            st = torch.load(T / fam / f"level_{lv:02d}.last.pt", map_location="cpu", weights_only=False)
            learner.actor.load_state_dict(st["actor"]); learner.critic.load_state_dict(st["critic"])
            learner.mean, learner.var = st["norm"]
            return
        actor = tt.TeacherPolicy.from_checkpoint(T / fam / f"level_{lv:02d}.pt", device="cpu").actor
        learner.actor.load_state_dict(actor.state_dict())
        first = learner.actor.enc[0] if learner.gru else learner.actor.fc1
        with torch.no_grad():                              # the inverse of s5.merged()
            n = len(learner.k)
            first.weight[:, :n] /= learner.k
            first.bias += first.weight[:, :n] @ (learner.k * learner.c)
        x = torch.rand(5, n) * 2 - 1
        if not torch.allclose(actor(x)[0], s5.merged(learner.actor, learner.k, learner.c)(x)[0], atol=1e-3):
            raise RuntimeError("the input scaling was not taken out correctly")

    real, clip = s5.Learner.update, nn.utils.clip_grad_norm_

    def measure(learner, eps, **kw):
        kw.update(ent=0.005 * (1 - 0.8 * frac), ent_comm=0.04 * (1 - 0.85 * frac), msg_cost=s5.scheduled_msg_cost(frac), epochs=1,
                  alpha_listen=s5.annealed_listen_alpha(frac), alpha_sig=s5.annealed_sig_alpha(frac))
        state = (learner.mean, learner.var, learner.count)
        actor = list(learner.actor.parameters())
        grads: dict[bool, list] = {}

        def record(params, limit):
            params = list(params)
            if params[0] is actor[0]:                    # split_comm is off here
                grads[learner.comm].append([p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in actor])
            return torch.tensor(0.0)
        nn.utils.clip_grad_norm_ = record
        learner.opt.step = lambda *a, **k: None
        try:
            for on in (True, False):                       # the same minibatches: the same generator state and grouping of pairs
                learner.comm, grads[on] = on, []
                learner.mean, learner.var, learner.count = state
                learner.gen = np.random.default_rng(0)
                real(learner, [dict(e) for e in eps], **kw)
        finally:
            nn.utils.clip_grad_norm_, learner.comm = clip, True
        out = []
        for g, m in zip(grads[True], grads[False]):
            for x in (g, m):                               # the last two are weight and bias of the output layer: 10 actions, 6 messages
                x[-2], x[-1] = x[-2][:10], x[-1][:10]
            gn_all = math.sqrt(sum(float((a ** 2).sum()) for a in g))
            G, M = (torch.cat([a.flatten() for a in x]) for x in (g, m))
            C = G - M
            out.append((float(C.norm() / M.norm()), float(C @ M / (C.norm() * M.norm() + 1e-12)), gn_all, float(M.norm())))
        a = np.array(out)
        found.update(level=lv, family=fam, weights=which, steps=steps, minibatches=len(a), share=round(float(np.median(a[:, 0])), 3),
                     cos=round(float(np.median(a[:, 1])), 3), norm_all=round(float(np.median(a[:, 2])), 3), norm_move=round(float(np.median(a[:, 3])), 3),
                     clip_all=round(float(np.minimum(1, .5 / a[:, 2]).mean()), 3), clip_move=round(float(np.minimum(1, .5 / a[:, 3]).mean()), 3))
        raise Done

    s5.distill, s5.Learner.update = no_distill, measure
    try:
        await s5.train(lv, fam, tmp, max_steps=8e5, seed=0, batch=BATCH, init=T / "view" / f"level_{lv:02d}.raw.pt", log=lambda *_: None)
    except Done:
        return found
    finally:
        s5.Learner.update = real
    raise RuntimeError("no batch was measured")


BATCH = 4000                                               # the default of stage05_train.py, which the retraining used


async def main() -> None:
    import tempfile
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for lv in LEVELS:
            for fam in s5.COMM:
                steps = json.loads((T / fam / f"level_{lv:02d}.json").read_text())["selection"]["steps"]
                for which in (("start", "last") if steps < 2e4 else ("last",)):
                    rows.append(await one(lv, fam, which, Path(tmp)))
                    print(json.dumps(rows[-1]), flush=True)
    Path(__file__).with_name("grad_share.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
