"""Measure, on a real checkpoint, what one turn of history costs and what a chunk as one long sequence would do instead.

    python tools/check_history_window.py leak  --model models/GameScaling-0.8B-S3 --rows results/smoke_stage3/cpu-tiny/stage1/stage1_main.jsonl
    python tools/check_history_window.py cost  --model ... --rows ...
    python tools/check_history_window.py batch --model ... --rows ...

leak   change turn k-2 and look at the logits of step k: as train_sft.py trains it (one sequence per step), and in one sequence
       of all turns (there only the pictures change), plain and with full attention closed to older turns. Also step k against the context of playing.
cost   tokens, pictures and seconds of a chunk, both ways, forward and backward.
batch  answers of batch_sampler.BatchedCCG10 against ccg10.generate_ccg10 one at a time, in float32 and in bf16.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ccg10  # noqa: E402
import pack_sft as ps  # noqa: E402
import rl_grpo as rg  # noqa: E402
import train_sft as ts  # noqa: E402


def chunk_of(rows: list[dict], n: int) -> dict[str, Any]:
    """The first full chunk of n steps that starts inside an episode."""
    return next(c for c in ps.pack_trajectories(rows, chunk_size=n, history_window=1, mode="sema") if len(c["steps"]) == n and c.get("prefix_steps"))


def one_sequence(chunk: dict[str, Any], proc: Any) -> dict[str, Any]:
    """What was trained on before: system prompt, then every turn once."""
    w = [m for m, _ in ts.chunk_windows(chunk)]
    return dict(proc.apply_chat_template(w[0] + [x for m in w[1:] for x in m[-2:]], tokenize=True, return_dict=True, return_tensors="pt",
                                         add_generation_prompt=False))


def starts(ids: list[int], tag: list[int]) -> list[int]:
    return [i for i in range(len(ids)) if ids[i:i + len(tag)] == tag]


def leak(model: Any, proc: Any, rows: list[dict]) -> dict[str, Any]:
    import torch

    lab = ts.Labeller(proc.tokenizer, action_mask=True, action_space="ccg10")
    a = chunk_of(rows, 4)
    a["prefix_steps"] = []                                 # turns 0..3; step 3 may see 2, not 0 and 1
    b = copy.deepcopy(a)
    far = next(st for c in reversed(ps.pack_trajectories(rows, chunk_size=4, history_window=1, mode="sema")) for st in c["steps"]
               if c["role"] == a["role"] and st["ccg10_id"] != a["steps"][1]["ccg10_id"])
    b["steps"][1].update({k: far.get(k) for k in ("action", "msg", "cot", "ccg10_id", "global_image", "ego_image")})
    c = copy.deepcopy(a)                                   # other pictures only: every token stays where it is
    c["steps"][1].update({k: far[k] for k in ("global_image", "ego_image")})
    k, out = 3, {}
    with torch.no_grad():
        got = []
        for ch in (a, b):
            it = ts.PackedTrajectoryDataset([ch], proc, lab)[0]
            got.append((it, ts.model_forward(model, it)[it["packed_rows"] == k]))
        out["windows_max_logit_diff"] = float((got[0][1] - got[1][1]).abs().max())
        assert not torch.equal(got[0][0]["pixel_values"], got[1][0]["pixel_values"])
        assert got[0][0]["input_ids"].shape != got[1][0]["input_ids"].shape or not torch.equal(got[0][0]["input_ids"], got[1][0]["input_ids"])
        it, z = got[0]
        ids = it["target_ids"][it["packed_rows"] == k]
        w = ts.chunk_windows(a)[k][0]
        enc = proc.apply_chat_template(w, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False)
        at = int(it["packed_positions"][it["packed_rows"] == k][0])
        alone = model(**enc, use_cache=False).logits[0, at - 1:at - 1 + len(ids)]
        lp = lambda x: torch.log_softmax(x, -1).gather(1, ids[:, None])  # noqa: E731
        out["step_alone_max_logp_diff"] = float((lp(alone) - lp(z)).abs().max())

        tag, user = (proc.tokenizer.encode(f"<|im_start|>{r}\n", add_special_tokens=False) for r in ("assistant", "user"))
        for name, masked in (("one_sequence", False), ("one_sequence_attention_masked", True)):
            res = []
            for ch in (a, c):
                enc = one_sequence(ch, proc)
                ids_ = enc["input_ids"][0].tolist()
                n, u, s = len(ids_), starts(ids_, user), starts(ids_, tag)
                kw: dict[str, Any] = {}
                if masked:
                    full = torch.full((n, n), torch.finfo(torch.float32).min).triu(1)
                    for turn in range(2, len(u)):
                        full[u[turn]:, u[0]:u[turn - 1]] = torch.finfo(torch.float32).min
                    kw["attention_mask"] = {"full_attention": full[None, None], "linear_attention": None}
                pos, _ = model.model.get_rope_index(enc["input_ids"], image_grid_thw=enc["image_grid_thw"], mm_token_type_ids=enc["mm_token_type_ids"])
                emb = model.model.get_input_embeddings()(enc["input_ids"])
                pic = model.model.get_image_features(enc["pixel_values"], enc["image_grid_thw"], return_dict=True).pooler_output
                emb[enc["input_ids"] == model.config.image_token_id] = torch.cat(list(pic)).to(emb.dtype)
                h = model.model.language_model(inputs_embeds=emb, position_ids=pos, **kw).last_hidden_state
                tail = n - s[-1]
                res.append((tail, model.lm_head(h[0, s[-1] + len(tag) - 1:])))
            assert res[0][0] == res[1][0]
            out[f"{name}_max_logit_diff"] = float((res[0][1] - res[1][1]).abs().max())
            out[f"{name}_max_logp_diff"] = float((torch.log_softmax(res[0][1], -1) - torch.log_softmax(res[1][1], -1))
                                                 .gather(1, torch.tensor(enc["input_ids"][0].tolist()[-res[0][1].shape[0] + 1:] + [0])[:, None])[:-1].abs().max())
    return out


def cost(model: Any, proc: Any, rows: list[dict], sizes: list[int]) -> dict[str, Any]:
    import torch

    import smoke_models as sm

    lab = ts.Labeller(proc.tokenizer, action_mask=True, action_space="ccg10")
    fast = sm.bf16_autocast("cpu")
    for n, p in model.named_parameters():
        p.requires_grad_("visual" not in n)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    out = {}
    for m in sizes:
        ch = chunk_of(rows, m)
        win = ts.PackedTrajectoryDataset([ch], proc, lab)[0]
        old = one_sequence(ch, proc)
        ids = old["input_ids"][0].tolist()
        at = [p for s in starts(ids, proc.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))[1:] for p in range(s + 3, s + 40)]
        at = torch.tensor([p for p in at if p < len(ids) - 1])

        def new_step() -> None:
            ts.batch_loss(model, win).backward()

        def old_step() -> None:
            z = model(**old, logits_to_keep=at, use_cache=False).logits[0]
            torch.nn.functional.cross_entropy(z.float(), old["input_ids"][0][at + 1]).backward()

        secs: dict[str, float] = {}
        for _ in range(2):
            for name, f in (("windows", new_step), ("one_sequence", old_step)):
                t0 = time.perf_counter()
                with torch.autocast("cpu", torch.bfloat16, enabled=fast):
                    f()
                secs[name] = min(secs.get(name, 1e9), time.perf_counter() - t0)
                model.zero_grad(set_to_none=True)
        real, padded, long = int(win["attention_mask"].sum()), win["input_ids"].numel(), len(ids)
        out[f"{m}_steps"] = {"tokens_windows": real, "tokens_windows_with_padding": padded, "tokens_one_sequence": long, "token_ratio": round(real / long, 2),
                             "pictures_windows": len(win["image_grid_thw"]), "pictures_one_sequence": len(old["image_grid_thw"]),
                             "seconds": {k: round(v, 2) for k, v in secs.items()}, "autocast_bf16": fast, "time_ratio": round(secs["windows"] / secs["one_sequence"], 2)}
        print(json.dumps(out[f"{m}_steps"]), flush=True)
    return out


def batch(model: Any, proc: Any, rows: list[dict], n: int, max_tokens: int, dtypes: list[str]) -> dict[str, Any]:
    import torch

    import batch_sampler as bs

    gate, end = ccg10.build_gate(proc.tokenizer, "required")
    eos = rg._tokenizer_eos_ids(proc.tokenizer)
    reqs = []
    for i, ch in enumerate(ps.pack_trajectories(rows, chunk_size=1, history_window=1, mode="sema")[1:: max(1, len(rows) // n)][:n]):
        msgs = ts.chunk_windows(ch)[0][0][:-1] + [{"role": "assistant", "content": [{"type": "text", "text": "<think>"}]}]
        reqs.append(bs.Request(dict(proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False,
                                                             continue_final_message=True)), seed=i))
    out: dict[str, Any] = {"requests": len(reqs), "prompt_tokens": sorted({r.inputs["input_ids"].shape[1] for r in reqs})}
    for name, auto in (("float32", False), ("bf16", True)):
        if name not in dtypes:
            continue
        b = bs.BatchedCCG10(model, gate, end, eos, temperature=1.0, max_tokens=max_tokens, bf16_autocast=auto, pad_id=proc.tokenizer.pad_token_id)
        t0 = time.perf_counter()
        got = b.generate(reqs)
        t1 = time.perf_counter()
        ref = [b.generate([r])[0] for r in reqs]
        t2 = time.perf_counter()
        single = []
        if not auto:
            for r in reqs[:2]:
                with torch.no_grad():
                    record: dict[str, Any] = {}
                    single.append((ccg10.generate_ccg10(model, r.inputs, gate, end, eos, temperature=1.0, max_new_tokens=max_tokens, seed=r.seed,
                                                       keyed=True, record=record)[0], record["logps"]))
        agree = [next((k for k, (x, y) in enumerate(zip(a.ids, c.ids)) if x != y), min(len(a.ids), len(c.ids))) for a, c in zip(got, ref)]
        out[name] = {"answers_with_the_same_tokens": sum(a.ids == c.ids for a, c in zip(got, ref)), "tokens": sum(len(c.ids) for c in ref),
                     "tokens_until_the_first_difference": sum(agree),
                     "max_logp_diff": max(abs(p - q) for a, c, k in zip(got, ref, agree) for p, q in zip(a.logps[:k], c.logps[:k])),
                     "seconds_batched": round(t1 - t0, 1), "seconds_one_by_one": round(t2 - t1, 1)}
        if single:
            out[name]["generate_ccg10_same_tokens"] = [a.ids for a in ref[:2]] == [ids for ids, _ in single]
            out[name]["generate_ccg10_max_logp_diff"] = max(abs(p - q) for a, (_, lp) in zip(ref, single) for p, q in zip(a.logps, lp))
        print(name, json.dumps(out[name]), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("leak", "cost", "batch"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=Path, required=True, help="v3.1 rows of gen_teacher_data.py")
    ap.add_argument("--sizes", type=int, nargs="+", default=[4], help="cost: steps in a chunk")
    ap.add_argument("--n", type=int, default=6, help="batch: requests")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--dtypes", nargs="+", choices=("float32", "bf16"), default=["float32", "bf16"], help="batch")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = [json.loads(x) for x in a.rows.read_text(encoding="utf-8").splitlines() if x.strip()]
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32, use_kernels=False).eval()
    res = {"leak": lambda: leak(model, proc, rows), "cost": lambda: cost(model, proc, rows, a.sizes),
           "batch": lambda: batch(model, proc, rows, a.n, a.max_tokens, a.dtypes)}[a.what]()
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
