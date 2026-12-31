"""Stand-in models for smoke runs (scripts/smoke_stage2.sh). Random weights: they show that the code runs, nothing else.

    python tools/smoke_models.py teacher --out results/x/teacher.pt
        Stage 0.5 teacher with random weights, in the format of a trained one. Its checkpoint says `not_for_training`, and
        every sample made with it carries that mark.
    python tools/smoke_models.py tiny-vlm --base models/GameScaling-0.8B-S3 --out results/x/tiny
        Qwen3.5 of the same architecture as --base (linear and full attention layers, vision tower, tied embeddings), with
        ~10 M random weights and the real tokenizer and image processor.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def random_teacher(out: Path, seed: int) -> None:
    import torch
    import stage05_train as s5
    import strict_v3 as sv
    import train_teacher as tt

    torch.manual_seed(seed)
    policy = tt.TeacherPolicy(tt.OracleCommMLPActor(), None, mode="oracle_comm", device="cpu",
                              metadata={"not_for_training": True, "protocol": sv.PROTOCOL, "memory_rule": s5.MEMORY_RULE,
                                        "scenario_rule": s5.SCENARIO_RULE, "weights": f"random, seed {seed}"})
    policy.save_checkpoint(out, export_blob=False)
    print(f"random teacher -> {out}")


def bf16_autocast(device: str) -> bool:
    """Autocast in bf16 on CUDA, and on a CPU that has instructions for it: without them it is several times slower than
    float32. Off on MPS: slower and larger, but nothing depends on its bf16 kernels."""
    if device != "cpu":
        return device == "cuda"
    info = Path("/proc/cpuinfo")
    return info.exists() and any(flag in info.read_text(encoding="utf-8") for flag in ("avx512_bf16", "amx_bf16"))


def tiny_vlm(base: str, out: Path, seed: int) -> None:
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    cfg = AutoConfig.from_pretrained(base)
    t, v = cfg.text_config, cfg.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 32, 64, 4
    t.layer_types = list(t.layer_types)[:4]                # three linear attention layers and a full one
    t.head_dim, t.num_attention_heads, t.num_key_value_heads = 32, 2, 1
    t.linear_num_key_heads = t.linear_num_value_heads = 2
    t.linear_key_head_dim = t.linear_value_head_dim = 16
    t.rope_parameters = {**t.rope_parameters, "partial_rotary_factor": 1.0, "mrope_section": [6, 5, 5]}
    t.partial_rotary_factor = 1.0
    v.hidden_size, v.intermediate_size, v.num_heads, v.depth, v.out_hidden_size = 32, 64, 2, 2, t.hidden_size
    for c in (cfg, t, v):
        c.dtype = "float32"
    torch.manual_seed(seed)
    model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.float32)
    # Freshly drawn, the linear attention forgets within a few tokens, and no test would see a state that is carried where it
    # must not be. Trained ones remember; so do these.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.fill_(-7.0)
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(base).save_pretrained(out)
    print(f"tiny Qwen3.5, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M random parameters -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("teacher", "tiny-vlm"))
    ap.add_argument("--base", help="tiny-vlm: checkpoint that gives architecture, tokenizer and image processor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.kind == "teacher":
        random_teacher(a.out, a.seed)
    elif not a.base:
        ap.error("tiny-vlm needs --base")
    else:
        tiny_vlm(a.base, a.out, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
