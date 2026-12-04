#!/usr/bin/env bash
# One entry point for the CPU side of the pipeline. Usage: bash run.sh [setup|bfcl|sample|data|test|render|selftest|all]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
BFCL_URL=https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main
CATS="simple multiple parallel parallel_multiple irrelevance live_simple live_multiple live_parallel live_parallel_multiple live_irrelevance live_relevance java javascript multi_turn_base multi_turn_miss_func multi_turn_miss_param multi_turn_long_context"

case "${1:-all}" in
  setup)  [ -x .venv/bin/python ] || python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt ;;
  bfcl)   mkdir -p data/raw/bfcl/possible_answer
          for c in $CATS; do
            curl -sfL -o data/raw/bfcl/BFCL_v3_$c.json "$BFCL_URL/BFCL_v3_$c.json" || echo "no $c"
            curl -sfL -o data/raw/bfcl/possible_answer/BFCL_v3_$c.json "$BFCL_URL/possible_answer/BFCL_v3_$c.json" \
              || rm -f data/raw/bfcl/possible_answer/BFCL_v3_$c.json
          done ;;
  sample) $PY -m toolrl.build --limit 2000 --out-dir data/sample ;;
  data)   $PY -m toolrl.build --out-dir data/processed ;;          # full build; xLAM-60k only with HF_TOKEN
  test)   $PY -m pytest -q tests ;;
  render) $PY scripts/check_render.py --data-dir "${DATA_DIR:-data/sample}" ;;
  selftest) $PY eval/bfcl_eval.py --selftest --out results/bfcl-gold-selftest.json ;;
  all)    bash run.sh setup && bash run.sh bfcl && bash run.sh sample && bash run.sh test && bash run.sh selftest ;;
  *) echo "unknown target $1"; exit 2 ;;
esac
