#!/usr/bin/env bash
# Standalone workspace installer for SEMA v3.1 (clones third_party repos, builds fresh Python 3.12 .venv, runs tests).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

echo "== [1/4] Cloning standalone third_party dependencies (GameScaling + GameWorld-Games) =="
mkdir -p third_party
if [ ! -d third_party/GameScaling/.git ]; then
  git clone --depth 1 https://github.com/THUSI-Lab/GameScaling.git third_party/GameScaling
fi
GW="$ROOT/third_party/GameScaling/evaluation/bench_eval/gameworld"
if [ ! -d "$GW/games/gameworld-games/.git" ]; then
  git clone --depth 1 https://github.com/gameworld-project/GameWorld-Games.git "$GW/games/gameworld-games"
fi
ln -sfn gameworld-games/benchmark "$GW/games/benchmark"
cp configs/gameworld/tasks/12_fireboy-and-watergirl/*.yaml "$GW/catalog/tasks/12_fireboy-and-watergirl/"
test -f "$GW/games/benchmark/12_fireboy-and-watergirl/index.html"

echo "== [2/4] Creating fresh standalone Python 3.12 virtual environment (.venv) =="
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi
rm -rf .venv
uv venv --python 3.12 .venv
source .venv/bin/activate

echo "== [3/4] Installing Python packages & Playwright Chromium =="
uv pip install -r "$GW/requirements.txt"
uv pip install torch torchvision "transformers>=5.2" accelerate fastapi "uvicorn[standard]" anyio regex pytest psutil matplotlib
python -m playwright install chromium

echo "== [4/4] Running standalone SEMA unit test suite =="
python -m unittest discover -s tests -v
echo "== SEMA v3.1 standalone workspace ready =="
