#!/usr/bin/env bash
# Reproduce usecases/real_ckpt/results/qwen3-0.6b from scratch.
#   needs: gcc (AVX2), python3 + venv (numpy, tokenizers), gh (authenticated), ~4 GB disk.
#   time on a 2-core / 4 GB box: ~2 min download, ~1.5 min forward (T=4096), ~1 min codecs,
#   ~35 min Hölder evaluation (28 layers x 16 heads x 64 decode positions, pure NumPy).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
W=${W:-/tmp/q06}; PY=${PY:-/tmp/venv/bin/python}; OUT=${OUT:-$HERE/results/qwen3-0.6b}
[ -x "$PY" ] || { python3 -m venv "$(dirname "$(dirname "$PY")")"; "$PY" -m pip install -q numpy tokenizers; }
mkdir -p "$W" "$OUT"
gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp "$HERE/u4k_real.c" -o "$W/u4k_real" -lm
gcc -O3 -mavx2 -mbmi2 -mfma "$HERE/v7_real.c" -o "$W/v7_real" -lm
# 1. official Qwen/Qwen3-0.6B, byte-identical mirror stored as 72 plain git blobs; SHA-256 must match HF
[ -f "$W/t/model.safetensors" ] || "$PY" "$HERE/gh_split_fetch.py" lsb/Qwen3-0.6B trunk model.safetensors.part. "$W/t" \
    f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b config.json tokenizer.json
"$PY" "$HERE/st_split.py" "$W/t/model.safetensors" "$W/w"          # native BF16, bytes copied verbatim
ARGS=(--weights "$W/w" --config "$W/t/config.json" --tokenizer "$W/t/tokenizer.json")
# 2. sanity checks of the forward pass, then the real 4096-token prompt (repo docs)
head -c 1500 "$REPO/README.md" > "$W/rep.txt"; head -c 1500 "$REPO/README.md" >> "$W/rep.txt"
printf 'The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Japan is Tokyo. The capital of Canada is Ottawa. The capital of Egypt is Cairo. The capital of Russia is Moscow.' > "$W/cap.txt"
"$PY" "$HERE/llama_forward.py" "${ARGS[@]}" --prompt /usr/share/common-licenses/GPL-3 --tokens 256 --eval_last 200 --out "$W/rungpl" --dump_act_layers "" | tail -1
"$PY" "$HERE/llama_forward.py" "${ARGS[@]}" --prompt "$W/rep.txt" --tokens 2000 --eval_last 150 --out "$W/runrep" --dump_act_layers "" | tail -1
"$PY" "$HERE/llama_forward.py" "${ARGS[@]}" --prompt "$W/cap.txt" --tokens 2000 --eval_last 40 --out "$W/runcap" --dump_act_layers "" | tail -1
"$PY" -c "import json,sys; w=sys.argv[1]; json.dump({k: json.load(open(w+'/'+d+'/eval.json')) for k, d in [('gpl3_T256_last200','rungpl'),('repeated_text_T952_last150_induction','runrep'),('capitals_T56_last40','runcap')]}, open(sys.argv[2],'w'), indent=1)" "$W" "$OUT/sanity_evals.json"
cat "$REPO/README.md" "$REPO"/docs/XENO_SYSTEM.md "$REPO"/docs/XENO_WILD.md "$REPO"/docs/XENO_OS_lazy.md "$REPO"/docs/XENO_OS_llm_asm.md > "$W/prompt.txt"
"$PY" "$HERE/llama_forward.py" "${ARGS[@]}" --prompt "$W/prompt.txt" --tokens 4096 --eval_last 512 --out "$W/run" \
      --dump_act_layers 0,2,7,14,27 | tee "$OUT/forward_T4096.log"
# 3. Unified-4K on every weight (tied lm_head counted once), the 28-layer KV cache and down_proj inputs; v7 baseline
EX=(); for f in "$W"/run/K_L*.bf16; do EX+=(--extra "KV-K:$(basename "$f" .bf16)=$f"); done
for f in "$W"/run/V_L*.bf16; do EX+=(--extra "KV-V:$(basename "$f" .bf16)=$f"); done
for f in "$W"/run/ACT_*.bf16; do EX+=(--extra "ACT-down_in:$(basename "$f" .bf16)=$f"); done
"$PY" "$HERE/u4k_driver.py" "$W/u4k_real" "$W/w" "$OUT/u4k_results.json" "${EX[@]}" > "$OUT/u4k_per_tensor.log"
"$W/v7_real" $(for f in "$W"/w/model.layers.{0,7,14,27}.mlp.down_proj.weight.bf16 "$W"/run/K_L*.bf16 "$W"/run/V_L*.bf16 "$W"/run/ACT_*.bf16; do
  echo "$(basename "$f" .bf16)=$f"; done) > "$OUT/v7_baseline.log"
# 4. Hölder KV-page pruning on the real KV cache of all 28 layers
"$PY" "$HERE/holder_kv_eval.py" --run "$W/run" --nh 16 --nkv 8 --hd 128 --queries 64
cp "$W"/run/{holder_eval.json,eval.json,act_stats.json} "$OUT/"; cp "$W/w/SHA256SUMS" "$OUT/tensor_sha256.txt"
echo "results in $OUT"
