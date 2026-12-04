#!/usr/bin/env bash
# Bigger-model reference points for the score chart, via OpenRouter (OpenAI-compatible). Costs API credits:
# run only with the user's OPENROUTER_API_KEY and their go-ahead. Model ids: check openrouter.ai/models first.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
for m in ${MODELS:-"qwen/qwen3-235b-a22b-2507 openai/gpt-oss-120b"}; do
  python eval/bfcl_eval.py --endpoint https://openrouter.ai/api/v1 --model "$m" --api-key-env OPENROUTER_API_KEY \
    --seeds 0 --temperature 0 --limit "${LIMIT:-100}" --out "results/bfcl-openrouter-${m//\//_}.json"
done
