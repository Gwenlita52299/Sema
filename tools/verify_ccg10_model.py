"""CCG-10 against the real GameScaling-0.8B-S3 tokenizer and weights (docs/ARCHITECTURE_V3.md 2.1, 2.2).

    python tools/verify_ccg10_model.py --model <local checkpoint dir> --out results/stage0/ccg10_model.json

1. tokens: lengths, common prefix, branch positions, decisions per action, deterministic tokens.
2. likelihood: mean log P(action text | game frame, "</think>" [blank line]) of each action in the canonical spelling
   and in the two-space spelling of upstream's Action.to_text().
3. decoding: jump-ahead vs one token at a time vs generate() with the CCG-10 mask, greedy and sampled.
Uses only local files. Frames: --images, or the *_full.jpg frames of a training level.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ccg10  # noqa: E402
import sema_format as sf  # noqa: E402


def two_space(slots) -> str:
    return "<|action_start|>0 0 0 ; " + " ; ".join(slots) + "<|action_end|>"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--level", type=int, default=1, help="level named in the system prompt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--out", default="results/stage0/ccg10_model.json")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList

    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    tok = proc.tokenizer
    gate, end = ccg10.build_gate(tok)
    info = gate.trie.verify_structure()
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    decisions = []
    for seq in gate.trie.token_seqs:
        node, n = gate.trie.root, 0
        for t in seq:
            n += node.is_branch
            node = node.children[t]
        decisions.append(n)
    rep = {"model": Path(a.model).name, "device": a.device, "dtype": a.dtype, "tokens": {
        **info, "names": ccg10.CCG10_NAMES, "decisions": decisions,
        "deterministic_tokens": [n - d for n, d in zip(info["token_lengths"], decisions)],
        "two_space_token_lengths": [len(enc(two_space(s))) for s in ccg10.CCG10_SLOTS],
        "first_branch": {tok.decode([t]): t for t in gate.trie.jump_ahead(())[1].children},
        "after_idle_branch": len(gate.trie.token_seqs[0]) - 13}}
    print(json.dumps(rep["tokens"], ensure_ascii=False), flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=getattr(torch, a.dtype), local_files_only=True).to(a.device).eval()
    eos = [tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")]

    def inputs_for(image, tail: str):
        msgs = [{"role": "system", "content": [{"type": "text", "text": sf.system_prompt("wg", a.level, False, style="full")}]},
                {"role": "user", "content": [{"type": "text", "text": sf.USER_TURN_TEXT},
                                             {"type": "image", "image": image}]},
                {"role": "assistant", "content": [{"type": "text", "text": tail}]}]
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                        add_generation_prompt=False, continue_final_message=True).to(a.device)

    images = [sf.preprocess_image(Image.open(p).convert("RGB"), height=sf.IMAGE_HEIGHT, crop=False, mirror=False)
              for p in a.images]
    ll = {s: {n: [] for n in ccg10.CCG10_NAMES} for s in ("single_space", "two_space")}
    checks = []
    with torch.inference_mode():
        for path, im in zip(a.images, images):
            for tail in ("<think></think>", sf.THINK_EMPTY):
                base = inputs_for(im, tail)
                n0 = base["input_ids"].shape[1]
                for aid, slots in enumerate(ccg10.CCG10_SLOTS):
                    for name, text in (("single_space", ccg10.CCG10_STRINGS[aid]), ("two_space", two_space(slots))):
                        ids = torch.tensor([enc(text)], device=a.device)
                        kw = dict(base)
                        kw["input_ids"] = torch.cat([base["input_ids"], ids], 1)
                        kw["attention_mask"] = torch.ones_like(kw["input_ids"])
                        kw["mm_token_type_ids"] = torch.cat(
                            [base["mm_token_type_ids"], torch.zeros_like(ids, dtype=base["mm_token_type_ids"].dtype)], 1)
                        model.model.rope_deltas = None
                        lp = model(**kw, use_cache=False).logits[0, n0 - 1:-1].float().log_softmax(-1)
                        ll[name][ccg10.CCG10_NAMES[aid]].append(float(lp.gather(1, ids[0, :, None]).sum()))
            base = inputs_for(im, "<think>")
            n0 = base["input_ids"].shape[1]
            runs = [(0.0, None)] + [(1.0, s) for s in range(a.seeds)]
            for temp, seed in runs:
                r, sec = [], []
                for j in (True, False):
                    t0 = time.perf_counter()
                    ids, st = ccg10.generate_ccg10(model, base, gate, end, eos, temperature=temp, seed=seed,
                                                   max_new_tokens=256, jump_ahead=j)
                    sec.append(round(time.perf_counter() - t0, 2))
                    r.append((ids, st))
                row = {"image": Path(path).name, "temperature": temp, "seed": seed, "same_tokens": r[0][0] == r[1][0],
                       "action": None if r[0][1]["action_id"] is None else ccg10.CCG10_NAMES[r[0][1]["action_id"]],
                       "decisions": r[0][1]["decisions"], "action_forwards": [x[1]["action_forwards"] for x in r],
                       "new_tokens": len(r[0][0]), "seconds": sec}
                if temp == 0:
                    model.model.rope_deltas = None
                    mask = ccg10.make_ccg10_logits_processor(gate, end, eos, prompt_len=n0)
                    ref = model.generate(**base, do_sample=False, max_new_tokens=256, eos_token_id=eos,
                                         pad_token_id=eos[0], logits_processor=LogitsProcessorList([mask]))
                    ref = [t for t in ref[0, n0:].tolist() if t not in eos]
                    row["same_as_generate"] = ref == [t for t in r[0][0] if t not in eos]
                checks.append(row)
                print(json.dumps(row), flush=True)
    mean = {s: {k: round(sum(v) / len(v), 3) for k, v in d.items() if v} for s, d in ll.items()}
    rep["log_likelihood_nats"] = {**mean, "contexts": 2 * len(images), "images": [str(p) for p in a.images]}
    rep["decoding"] = checks
    rep["pass"] = bool(checks) and all(c["same_tokens"] and c.get("same_as_generate", True) for c in checks)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(mean, indent=1))
    print("PASS" if rep["pass"] else "FAIL", out)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
