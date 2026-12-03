#!/usr/bin/env bash
# apply.sh <checkout llm.asm> — greffe XENO (XNF2 + BF16) sur llm.asm/00-engine.
#   1. git apply llm.asm-xeno.patch (loader BF16, xeno_unwrap dans gpu_model / CLI / pilote de test)
#   2. copie les sources NASM XENO dans 00-engine/kernels/sm86/dense/xeno/
#   3. copie les tests CPU (test_xeno_gguf.py, test_xeno_cli.py) à côté de test_gguf_loader.py
# Patch établi contre alesha-pro/llm.asm @ cb3d23cc96f0e5e1274bc9c92691125b34b912f4.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
dst="${1:?usage: apply.sh <llm.asm checkout>}"
dense="$dst/00-engine/kernels/sm86/dense"
[ -f "$dense/gguf_loader.asm" ] || { echo "pas un checkout llm.asm : $dst" >&2; exit 1; }
if git -C "$dst" apply --reverse --check "$here/llm.asm-xeno.patch" 2>/dev/null; then
    echo "patch déjà appliqué"
else
    git -C "$dst" apply --whitespace=nowarn "$here/llm.asm-xeno.patch"
fi
mkdir -p "$dense/xeno"
cp "$here/xeno_unwrap.asm" "$root/osfs/asm/xeno_v7_dec_nasm.asm" "$dense/xeno/"
cp "$here/test_xeno_gguf.py" "$here/test_xeno_cli.py" "$here/xeno_fixtures.py" "$dense/"
echo "XENO greffé dans $dst (dense : $dense/xeno/)"
