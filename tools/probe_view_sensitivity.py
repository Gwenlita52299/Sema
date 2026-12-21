"""Does the SFT policy look at the screen? Probe the first action at the start of levels 4-7.

Same pipeline as the Q52 eval: eval_sema.build_messages / request_body (think prefill, temperature 1.0) and
serve_gamescaling_mps._generate with the W/A/D action mask. Frames are eval-time captures (stand still, steps
0..5) in _local_ops/diag/probe_frames/L<lv>_<hide_fb|hide_wg|full>_t<t>.jpg.

Conditions per (level, role):
  orig      own occluded frame at t0, empty history (= what the eval saw at step 0)
  mirror    same frame flipped left-right            -> if the image matters, L/R should flip
  gray      uniform gray frame                       -> image-free prior
  swaprole  same frame, the OTHER role's system prompt -> does the role prompt matter
  hist5     5 idle history turns (frames t0..t4) + current t5 (= training-format context)

  .venv/bin/python tools/probe_view_sensitivity.py --model checkpoints/sft_v1_msg/final_bf16
Writes results/probe/view_<ts>/{samples.jsonl,summary.md}. ~5 conditions x 4 levels x 2 roles x n=8 = 320 calls.
"""
import argparse, base64, datetime as dt, io, json, re, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
import eval_sema as E  # noqa: E402
import sema_format as sf  # noqa: E402
import serve_gamescaling_mps as S  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

FRAMES = ROOT / "_local_ops/diag/probe_frames"
EMPTY = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"
OTHER = {"wg": "fb", "fb": "wg"}
DEMO_DIR = {(4, "fb"): "L (mostly)", (4, "wg"): "L", (5, "fb"): "R", (5, "wg"): "L",
            (6, "fb"): "L", (6, "wg"): "R", (7, "fb"): "L", (7, "wg"): "L"}


def url_of(img: Image.Image) -> str:
    b = io.BytesIO(); img.save(b, "JPEG", quality=90)
    return E.data_url(base64.b64encode(b.getvalue()).decode())


def frame(lv: int, role: str, t: int) -> Image.Image:
    return Image.open(FRAMES / f"L{lv}_{E.FRAME_OF['occluded'][role]}_t{t}.jpg").convert("RGB")


def direction(text: str):
    m = re.search(r"<\|action_start\|>(.*?)<\|action_end\|>", text or "")
    if not m:
        return "unparsed", 0, 0
    slots = [p.split() for p in m.group(1).split(";")[1:7]]
    a = sum("A" in s for s in slots); d = sum("D" in s for s in slots)
    return ("idle" if a == d == 0 else "R" if d > a else "L" if a > d else "tie"), a, d


def load(model_path: str, device: str):
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    tok = processor.tokenizer
    eos = [i for s in S.EOS_STRINGS for i in [tok.convert_tokens_to_ids(s)] if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
    strings = [tok.decode([i], skip_special_tokens=False) for i in range(len(tok))]
    S.STATE.update(processor=processor, model=model, served_name="/model", eos_ids=eos, verbose=False,
                   grammar=S.ActionGrammar(strings, ["W", "A", "D"]))


HIST_ACTIONS = True                     # set from --hist-actions


def messages_for(cond: str, lv: int, role: str):
    prompt_role = OTHER[role] if cond == "swaprole" else role
    if cond == "hist5":
        hist = [{"url": url_of(frame(lv, role, t)), "extra": "", "action": EMPTY, "msg": None} for t in range(5)]
        return E.build_messages(prompt_role, lv, hist, url_of(frame(lv, role, 5)), "", hist_actions=HIST_ACTIONS)
    img = frame(lv, role, 0)
    if cond == "mirror":
        img = ImageOps.mirror(img)
    elif cond == "gray":
        img = Image.new("RGB", img.size, (128, 128, 128))
    return E.build_messages(prompt_role, lv, [], url_of(img), "", hist_actions=HIST_ACTIONS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/sft_v1_msg/final_bf16")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 5, 6, 7])
    ap.add_argument("--conds", nargs="+", default=["orig", "mirror", "gray", "swaprole", "hist5"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--hist-actions", choices=["full", "none"], default="full", help="must match the checkpoint (v3: none)")
    ap.add_argument("--out", default=f"results/probe/view_{dt.datetime.now():%Y%m%d-%H%M%S}")
    a = ap.parse_args()
    global HIST_ACTIONS
    HIST_ACTIONS = a.hist_actions != "none"
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    print(f"loading {a.model} on {a.device}", flush=True); load(str(ROOT / a.model), a.device)
    rows, t_all = [], time.time()
    total = len(a.levels) * 2 * len(a.conds) * a.n
    with (out / "samples.jsonl").open("w") as fh:
        for lv in a.levels:
            for role in ("wg", "fb"):
                for cond in a.conds:
                    msgs = messages_for(cond, lv, role)
                    for k in range(a.n):
                        torch.manual_seed(1000 * lv + 100 * k + hash(role + cond) % 97)
                        t0 = time.time()
                        r = S._generate(E.request_body(msgs, "/model", 1.0, 256))
                        text = E.finish_text(r["choices"][0]["message"]["content"])
                        dirn, na, nd = direction(text)
                        row = {"level": lv, "role": role, "cond": cond, "k": k, "dir": dirn, "A": na, "D": nd,
                               "text": text, "sec": round(time.time() - t0, 2)}
                        rows.append(row); fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
                        print(f"[{len(rows)}/{total}] L{lv} {role} {cond:8s} #{k}: {dirn:5s} A{na} D{nd} ({row['sec']}s)", flush=True)
    lines = ["# view-sensitivity probe", "", f"model `{a.model}`, n={a.n} per cell, T=1.0, W/A/D mask, {time.time()-t_all:.0f}s", "",
             "| level | role | demo first move | " + " | ".join(a.conds) + " |", "|---|---|---|" + "---|" * len(a.conds)]
    for lv in a.levels:
        for role in ("wg", "fb"):
            cells = []
            for cond in a.conds:
                c = Counter(r["dir"] for r in rows if (r["level"], r["role"], r["cond"]) == (lv, role, cond))
                cells.append(f"R{c['R']} L{c['L']} i{c['idle']}" + (f" ?{c['tie']+c['unparsed']}" if c['tie'] + c['unparsed'] else ""))
            lines.append(f"| {lv} | {role} | {DEMO_DIR.get((lv, role), '?')} | " + " | ".join(cells) + " |")
    lines += ["", "R/L = more D/A slots in the 6-slot window, i = all idle, ? = tie/unparsed."]
    (out / "summary.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines)); print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
