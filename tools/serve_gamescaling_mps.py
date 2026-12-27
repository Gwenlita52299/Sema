"""Minimal OpenAI-compatible server for GameScaling checkpoints on Apple Silicon (MPS).

vLLM (what GameScaling's official GameWorld connector expects) has no CUDA on macOS,
so this shim serves the checkpoint with transformers and implements the subset of
vLLM's /v1/chat/completions extensions the connector
(evaluation/bench_eval/gameworld/agents/mm_agents/qwen_3_vl_sft.py) sends:

  stop, stop_token_ids, include_stop_str_in_output, skip_special_tokens,
  continue_final_message, add_generation_prompt, temperature, max_tokens
(plus min_think_tokens: no </think> / EOS before that many new tokens -- tools/replay_step.py's forced-reasoning probe)

Usage:
  python tools/serve_gamescaling_mps.py --model /path/to/GameScaling-0.8B-S3 --port 8088
  ... --action-keys W,A,D   # SEMA per-role action mask: after </think>, constrain decoding to
                            # <|action_start|>0 0 0 ; groups of these keys ; ...<|action_end|> (tools/action_grammar.py)
  ... --ccg10               # after </think>, exactly one of the 10 CCG-10 actions, decoded with jump-ahead
                            # (tools/ccg10.py). A request can also choose: "action_space": "ccg10" | "keys".
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path
import threading
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccg10  # noqa: E402
import prompt_contract as pc  # noqa: E402
from action_grammar import ActionGrammar, make_logits_processor  # noqa: E402

EOS_STRINGS = ("<|im_end|>", "<|endoftext|>")

app = FastAPI()
STATE: dict[str, Any] = {}
LOCK = threading.Lock()


def _load_image(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return Image.open(url).convert("RGB")


def _convert_messages(messages: list[dict]) -> list[dict]:
    """OpenAI content parts -> HF processor chat-template parts."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                t = p.get("type")
                if t == "text":
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif t == "image_url":
                    parts.append({"type": "image", "image": _load_image(p["image_url"]["url"])})
                elif t == "image":
                    parts.append(p)
            out.append({"role": m["role"], "content": parts})
        else:
            out.append({"role": m["role"], "content": content or ""})
    return out


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": STATE["served_name"], "object": "model", "owned_by": "local", "root": STATE.get("path"),
                                        "sema_prompt": STATE.get("sema_prompt")}]}


@app.get("/health")
def health():
    return {"ok": True, "sema_prompt": STATE.get("sema_prompt")}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    try:
        return await _run_in_thread(body)
    except Exception as exc:  # surface errors to the client log
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


async def _run_in_thread(body: dict):
    import anyio

    return await anyio.to_thread.run_sync(_generate, body)


class MinThinkTokens:
    """Ban `ids` (</think> and EOS) for the first `k` generated tokens: the request's `min_think_tokens`."""

    def __init__(self, prompt_len: int, k: int, ids: list[int]):
        self.prompt_len, self.k, self.ids = prompt_len, k, [i for i in ids if i is not None and i >= 0]

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] - self.prompt_len < self.k:
            scores[:, self.ids] = float("-inf")
        return scores


def _ccg10_gate():
    """(gate, </think> id), built on the first use."""
    if STATE.get("ccg10_gate") is None:
        STATE["ccg10_gate"] = ccg10.build_gate(STATE["processor"].tokenizer, STATE.get("ccg10_separator", "optional"))
    return STATE["ccg10_gate"]


def _generate_ccg10(inputs, tok, body: dict, eos_ids: list[int], stop_strs: list[str], temperature: float,
                    max_new: int) -> tuple[list[int], dict]:
    gate, think_end = _ccg10_gate()
    min_think = int(body.get("min_think_tokens") or 0)
    banned = [think_end] + list(eos_ids)

    def score_hook(new_ids, logits):
        if len(new_ids) < min_think:
            logits = logits.clone()
            logits[banned] = float("-inf")
        return logits

    def stop_fn(new_ids):                    # stop strings inside the reasoning, as generate(stop_strings=...) does
        return any(tok.decode(new_ids[-32:], skip_special_tokens=False).endswith(s) for s in stop_strs)

    return ccg10.generate_ccg10(STATE["model"], inputs, gate, think_end, eos_ids, temperature=temperature,
                                close_think=bool(STATE.get("close_think")),
                                max_new_tokens=max_new, seed=body.get("seed"), score_hook=score_hook, stop_fn=stop_fn,
                                jump_ahead=bool(body.get("jump_ahead", True)))


def _generate(body: dict) -> dict:
    processor = STATE["processor"]
    model = STATE["model"]
    tok = processor.tokenizer

    messages = _convert_messages(body["messages"])
    cont = bool(body.get("continue_final_message", False))
    add_gen = bool(body.get("add_generation_prompt", not cont))
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=add_gen,
        continue_final_message=cont,
    ).to(model.device)

    temperature = float(body.get("temperature", 1.0))
    max_new = int(body.get("max_tokens") or 1024)
    stop_strs = [s for s in (body.get("stop") or []) if s]
    if isinstance(body.get("stop"), str):
        stop_strs = [body["stop"]]
    stop_ids = [int(i) for i in (body.get("stop_token_ids") or [])]
    eos_ids = list(STATE["eos_ids"]) + [i for i in stop_ids if i not in STATE["eos_ids"]]

    gen_kwargs: dict[str, Any] = dict(max_new_tokens=max_new, eos_token_id=eos_ids, pad_token_id=eos_ids[0])
    if temperature <= 0:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    if stop_strs:
        gen_kwargs.update(stop_strings=stop_strs, tokenizer=tok)
    procs = []
    min_think = int(body.get("min_think_tokens") or 0)
    if min_think > 0:                         # replay probe (tools/replay_step.py): make the model write reasoning
        end_think = tok.convert_tokens_to_ids("</think>")
        procs.append(MinThinkTokens(inputs["input_ids"].shape[1], min_think, [end_think] + list(eos_ids)))
    grammar = STATE.get("grammar")
    if grammar is not None:
        decode = lambda ids: tok.decode(ids, skip_special_tokens=False)  # noqa: E731
        prompt_len0 = inputs["input_ids"].shape[1]
        procs.append(make_logits_processor(grammar, decode, prompt_len0, eos_ids))
    if procs:
        gen_kwargs["logits_processor"] = LogitsProcessorList(procs)

    space = body.get("action_space") or ("ccg10" if STATE.get("ccg10") else "keys")
    if space not in ("ccg10", "keys"):
        raise ValueError(f"unknown action_space {space!r}")
    ccg10_stats = None
    seed = body.get("seed")                 # eval_sema --seed: reproducible sampling per (episode, step, role)
    t0 = time.perf_counter()
    with LOCK, torch.inference_mode():
        if space == "ccg10":
            new_ids, ccg10_stats = _generate_ccg10(inputs, tok, body, eos_ids, stop_strs, temperature, max_new)
        else:
            if seed is not None:
                torch.manual_seed(int(seed))
            out = model.generate(**inputs, **gen_kwargs)
            new_ids = out[0, inputs["input_ids"].shape[1]:].tolist()
    dt = time.perf_counter() - t0

    prompt_len = inputs["input_ids"].shape[1]
    skip_special = bool(body.get("skip_special_tokens", True))
    text = tok.decode(new_ids, skip_special_tokens=skip_special)

    hit_stop = bool(new_ids) and (new_ids[-1] in eos_ids or any(text.endswith(s) for s in stop_strs))
    finish = "stop" if hit_stop else "length"
    # vLLM never returns the natural EOS text; strip it unless explicitly requested as a stop.
    for eos in EOS_STRINGS:
        if text.endswith(eos) and eos not in stop_strs:
            text = text[: -len(eos)]
    if not body.get("include_stop_str_in_output", False):
        for s in stop_strs:
            if text.endswith(s):
                text = text[: -len(s)]

    if STATE["verbose"]:
        print(f"[serve] {prompt_len} prompt tok, {len(new_ids)} new tok, {dt:.1f}s, finish={finish}"
              f"{', reasoning cut' if ccg10_stats and ccg10_stats['think_closed'] else ''}", flush=True)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": STATE["served_name"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(new_ids), "total_tokens": prompt_len + len(new_ids)},
        **({"ccg10": ccg10_stats} if ccg10_stats is not None else {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default="/model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--action-keys", default="", help="comma-separated model-space keys for the action mask, e.g. W,A,D")
    ap.add_argument("--ccg10", action="store_true",
                    help="default action space = the 10 CCG-10 actions with jump-ahead decoding (tools/ccg10.py)")
    ap.add_argument("--close-think", action="store_true",
                    help="with --ccg10: end a reasoning that would use up max_tokens, so that every answer has an action. "
                         "Not for RL rollouts: that </think> is not sampled")
    ap.add_argument("--ccg10-separator", choices=ccg10.SEPARATORS, default="optional",
                    help="blank line between </think> and the action: model's choice, always (SFT format) or never")
    args = ap.parse_args()
    if args.ccg10 and args.action_keys:
        ap.error("--ccg10 and --action-keys are two different action masks; pass one")

    dtype = getattr(torch, args.dtype)
    if str(args.device).startswith("cuda"):
        # Same fix as train_sft.setup_backends: cuDNN SDPA rebuilds its plan on the CPU for every new sequence
        # length, i.e. every decode step here (~8 s per request on H100 vs ~3 s per two-role step without it).
        torch.backends.cuda.enable_cudnn_sdp(False)
    print(f"[serve] loading {args.model} on {args.device} ({args.dtype})", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    tok = processor.tokenizer
    eos_ids = []
    for s in EOS_STRINGS:
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            eos_ids.append(i)
    grammar = None
    if args.action_keys:
        keys = [k.strip() for k in args.action_keys.split(",") if k.strip()]
        t0 = time.perf_counter()
        strings = [tok.decode([i], skip_special_tokens=False) for i in range(len(tok))]
        grammar = ActionGrammar(strings, keys)
        if grammar.missing_chars:
            raise SystemExit(f"[serve] action mask impossible: no single-char tokens for {grammar.missing_chars}")
        n = sum(len(v) for v in grammar.buckets.values())
        print(f"[serve] action mask on: keys={keys}, {n} candidate tokens, built in {time.perf_counter()-t0:.1f}s",
              flush=True)
    STATE.update(processor=processor, model=model, served_name=args.served_model_name,
                 eos_ids=eos_ids, verbose=not args.quiet, grammar=grammar, ccg10=args.ccg10,
                 ccg10_separator=args.ccg10_separator, close_think=args.close_think,
                 path=str(Path(args.model).resolve()), sema_prompt=pc.read(args.model))
    # The messages come ready made, so the clients compare; see prompt_contract.check_server.
    print(f"[serve] trained with prompt {STATE['sema_prompt'] or '(the checkpoint does not say)'}", flush=True)
    if args.ccg10:
        _ccg10_gate()
        print(f"[serve] CCG-10 on: {STATE['ccg10_gate'][0].trie.verify_structure()}", flush=True)
    print(f"[serve] ready on http://{args.host}:{args.port}  eos_ids={eos_ids}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
