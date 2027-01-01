# SEMA (v3.1)

End-to-end emergent and structured multi-agent communication for visual-keyboard GameScaling VLA agents in cooperative games (*Fireboy & Watergirl in The Forest Temple*).

## Architecture & Design

- [`docs/ARCHITECTURE_V3.md`](docs/ARCHITECTURE_V3.md): SEMA v3.1 master technical specification (`CCG-10` minimal GameScaling action grammar, Stage 0 deterministic Box2D snapshot kernel, uniform dual-frame dual-scale foveated vision, information-shielded privileged `CCG-10` teacher with `strict-v3` grounded `#n` protocol & COMA RL communication + snapshot-rewind DAgger, $\Delta J_{\mathrm{oracle}}$ Mech I/II conflict benchmark, and multi-step CRN $\widehat{\mathrm{VoI}}_H$ CTDE MARL).
- [`docs/REPO_MIGRATION_MANIFEST.md`](docs/REPO_MIGRATION_MANIFEST.md): Reusable foundation inventory migrated from `Sema-archive`.
- [`docs/LITERATURE_SURVEY.md`](docs/LITERATURE_SURVEY.md): Multi-agent communication literature survey (learned vs rule-coded protocols).

## Repository Layout

| Path | Description |
|---|---|
| `configs/sidecars/` | 32 official Forest Temple level geometry/device sidecars (24 train / 8 strict zero-touch holdout `{10,13,14,18,22,25,29,32}`). |
| `configs/skeletons/` | Keystroke-free empirical mechanism precedence DAG skeletons for the 24 training levels (`0` raw keys retained). |
| `configs/gameworld/` | GameWorld benchmark suite and level 5–8 task definitions. |
| `tools/recorder/` | Page-injected deterministic simulation clock, mechanism reflector, seeded PRNG, and OffscreenCanvas triple-frame occlusion capture. |
| `tools/` | Core protocol format, `ActionGrammar`, `StaticCache` CUDA graph decoder, route/terrain geometry engine, evaluation harness, SFT trainer, and GRPO/CTDE MARL modules. |
| `scripts/` | `setup_workspace.sh` standalone environment installer and GameWorld baseline utilities. |
| `experiments/` | Stage 0.5 redesign reports, Box2D solvability audit, and `strict-v3` pilot results (`experiments/stage05/`); Stage 0 acceptance, Stage 2/3 smoke runs, train-prep reports, and prior zero-shot / `wasdmask` ($p = 0.008$) baselines. |
| `tests/` | Standalone unit test suite (`python -m unittest discover -s tests -v`). |

## Standalone Setup

```bash
bash scripts/setup_workspace.sh
```

## Generating data on the real game

`tools/live_env.py` puts the real game (headless Chromium, Stage 0 kernel) behind the synchronous environment interface that
Stage 1 and Stage 2 use. Training levels only.

```bash
# Stage 1: teacher trajectories and message twins (requires the strict-v3.3 teachers of Stage 0.5).
# Started again with the same settings, it continues where it stopped.
python tools/gen_teacher_data.py --teacher-ckpt <directory of the teachers> --pages 4 --max-twins-per-episode 8 --out results/sft/v33_stage1

# The same pipeline without a teacher, on the Stage 0 reference episodes. A test, not training data.
python tools/gen_teacher_data.py --smoke-ref --levels 6 12 --pages 2 --target-steps 200 --target-twins 0 --out results/sft/smoke

# Stage 2: a served model plays, the teacher takes over 10-15 steps before each failure.
python tools/dagger_rewind.py --round 1 --teacher-ckpt <checkpoint> --base-url http://127.0.0.1:8088/v1 --out results/sft/v3_dagger_r1
```

SFT, DAgger, evaluation, serving, RL and Stage 4 use one prompt (`tools/prompt_contract.py`): system prompt `v3`, one past turn
with its action and reasoning, two views. Checkpoints carry `sema_prompt.json`, and every tool that asks a model stops when that
differs from what it would send. Base weights and older checkpoints do not have the file: pass `--unchecked-prompt`.

The formal runs, step by step, with time and size: `experiments/stage1_3_v33_smoke/RUNBOOK.md`.

## Smoke run of Stage 2 and 2.5

```bash
bash scripts/smoke_stage2.sh                    # CPU, about 20 minutes on 4 cores, 14 GB of memory
bash scripts/smoke_stage2.sh --device mps       # Apple Silicon; not tested on MPS yet
```

Runs data generation, packing, SFT, evaluation, serving, a DAgger round and the VoI / critic calibration on each other's output,
and ends with a table of what worked. An interrupted run continues where it stopped. Its data and weights are marked
`not_for_training`, and `train_sft.py` refuses them by default. Results: `experiments/stage2_smoke/summary.md`.
