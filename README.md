# SEMA (v3.1)

End-to-end emergent and structured multi-agent communication for visual-keyboard GameScaling VLA agents in cooperative games (*Fireboy & Watergirl in The Forest Temple*).

## Architecture & Design

- [`docs/ARCHITECTURE_V3.md`](docs/ARCHITECTURE_V3.md): SEMA v3.1 master technical specification (`CCG-10` minimal GameScaling action grammar, Stage 0 deterministic Box2D snapshot kernel, uniform dual-frame dual-scale foveated vision, information-shielded privileged `CCG-10` teacher + snapshot-rewind DAgger, $\Delta J_{\mathrm{oracle}}$ conflict benchmark, and multi-step CRN $\widehat{\mathrm{VoI}}_H$ CTDE MARL).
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
| `experiments/` | Statistical summaries of prior zero-shot and role-relative `wasdmask` ($p = 0.008$) baselines. |
| `tests/` | Standalone unit test suite (`python -m unittest discover -s tests -v`). |

## Standalone Setup

```bash
bash scripts/setup_workspace.sh
```
