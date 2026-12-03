#!/usr/bin/env bash
# Reproduce usecases/real_ckpt/results/qwen3.5-4b-base from scratch.
#   needs: gcc (AVX2), python3 + venv (numpy, tokenizers), gh (authenticated), ~22 GB disk peak.
#   time on a 2-core / 4 GB box: ~25 min download, ~5 min forward (T=4096), ~5 min benches.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
W=${W:-/tmp/q35}; PY=${PY:-/tmp/venv/bin/python}; OUT=${OUT:-$HERE/results/qwen3.5-4b-base}
[ -x "$PY" ] || { python3 -m venv "$(dirname "$(dirname "$PY")")"; "$PY" -m pip install -q numpy tokenizers; }
mkdir -p "$W" "$OUT"
gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp "$HERE/u4k_real.c" -o "$W/u4k_real" -lm
gcc -O3 -mavx2 -mbmi2 -mfma "$HERE/v7_real.c" -o "$W/v7_real" -lm
# 1. weights: FP32 container -> per-tensor BF16 (bit-exact check of every tensor)
"$PY" "$HERE/q35_fetch.py" 2
for f in tokenizer.json config.json; do
  curl -s -H "Accept: application/vnd.github.raw" -H "Authorization: token $(gh auth token)" -o "$W/$f" \
    "https://api.github.com/repos/YONEK0/llm-hybrid-loop/contents/export/hybridloop-v0.1-hf/$f"
done
# 2. real forward pass on a real long prompt (repo docs, first 4096 tokens) + GPL-3 sanity check
cat "$REPO/README.md" "$REPO"/docs/XENO_SYSTEM.md "$REPO"/docs/XENO_WILD.md "$REPO"/docs/XENO_OS_lazy.md "$REPO"/docs/XENO_OS_llm_asm.md > "$W/prompt.txt"
"$PY" "$HERE/qwen35_forward.py" --config "$W/config.json" --tokenizer "$W/tokenizer.json" --prompt /usr/share/common-licenses/GPL-3 \
      --tokens 256 --eval_last 200 --out "$W/rungpl" --dump_act_layers "" | tail -1
"$PY" "$HERE/qwen35_forward.py" --config "$W/config.json" --tokenizer "$W/tokenizer.json" --prompt "$W/prompt.txt" \
      --tokens 4096 --eval_last 512 --out "$W/run" | tee "$OUT/forward_T4096.log"
# 3. Hölder KV-page pruning on the real KV cache
"$PY" "$HERE/holder_kv_eval.py" --run "$W/run" --queries 64
# 4. Unified-4K on weights (BF16-exact tensors only), KV cache and down_proj inputs; v7 baseline
EX=(); for f in "$W"/run/K_L*.bf16; do EX+=(--extra "KV-K:$(basename "$f" .bf16)=$f"); done
for f in "$W"/run/V_L*.bf16; do EX+=(--extra "KV-V:$(basename "$f" .bf16)=$f"); done
for f in "$W"/run/ACT_*.bf16; do EX+=(--extra "ACT-down_in:$(basename "$f" .bf16)=$f"); done
"$PY" "$HERE/u4k_driver.py" "$W/u4k_real" "$W/t" "$OUT/u4k_results.json" "${EX[@]}" > "$OUT/u4k_per_tensor.log"
"$W/v7_real" $(for f in "$W"/t/model.layers.{0,7,20,31}.mlp.down_proj.weight.bf16 "$W"/run/K_L*.bf16 "$W"/run/V_L*.bf16 "$W"/run/ACT_*.bf16; do
  echo "$(basename "$f" .bf16)=$f"; done) > "$OUT/v7_baseline.log"
cp "$W"/run/{holder_eval.json,eval.json,act_stats.json} "$OUT/"
echo "results in $OUT"
