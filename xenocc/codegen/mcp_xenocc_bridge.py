#!/usr/bin/env python3
"""SuperSpear MCP -> XENO-CC Kernel Compiler & Numerical Parity Verifier."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path


def _pick_compiler() -> str:
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    for candidate in ("gcc", "clang", "cc"):
        if shutil.which(candidate):
            return candidate
    raise RuntimeError("No C99 compiler found on PATH (tried gcc, clang, cc)")


def compile_and_audit_mcp_kernel(kernel_spec: dict, workdir: Path) -> dict:
    ymm_regs = int(kernel_spec.get("ymm_regs_used", 0))
    if ymm_regs > 8:
        raise ValueError(f"YMM register budget exceeded: {ymm_regs} > 8")
    name = str(kernel_spec["name"])
    if not name.replace("_", "").isalnum():
        raise ValueError(f"Invalid C identifier for kernel name: {name!r}")

    c_code = f"""#include <immintrin.h>
#include <math.h>
#include <stdio.h>

static inline __m256 {name}(__m256 x) {{
    const __m256 c1 = _mm256_set1_ps(0.69314718f);
    const __m256 c2 = _mm256_set1_ps(0.24022651f);
    const __m256 c3 = _mm256_set1_ps(0.05550411f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_l2e = _mm256_set1_ps(-1.4426950408889634f);
    __m256 z = _mm256_max_ps(_mm256_set1_ps(-20.0f), _mm256_min_ps(_mm256_set1_ps(20.0f), _mm256_mul_ps(x, neg_l2e)));
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(z, n);
    __m256 p = _mm256_fmadd_ps(c3, f, c2);
    p = _mm256_fmadd_ps(p, f, c1);
    p = _mm256_fmadd_ps(p, f, one);
    __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    __m256 e = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23)));
    __m256 sig = _mm256_rcp_ps(_mm256_add_ps(one, e));
    return _mm256_mul_ps(x, sig);
}}

int main(void) {{
    double max_err = 0.0;
    for (int i = -4000; i <= 4000; i += 8) {{
        float xs[8], os[8];
        for (int k = 0; k < 8; k++) xs[k] = (float)(i + k) * 0.001f;
        _mm256_storeu_ps(os, {name}(_mm256_loadu_ps(xs)));
        for (int k = 0; k < 8; k++) {{
            double ref = (double)xs[k] / (1.0 + exp(-(double)xs[k]));
            double err = fabs((double)os[k] - ref);
            if (err > max_err) max_err = err;
        }}
    }}
    printf("kernel=%s max_abs_err=%.3e\\n", "{name}", max_err);
    return (max_err < 1e-2) ? 0 : 1;
}}
"""
    cc = _pick_compiler()
    exe_suffix = ".exe" if platform.system() == "Windows" else ""
    c_file = workdir / f"{name}.c"
    exe_file = workdir / f"{name}{exe_suffix}"
    c_file.write_text(c_code, encoding="utf-8")
    subprocess.run(
        [cc, "-O3", "-mavx2", "-mfma", "-std=c99", "-Wall", "-Wextra", "-Werror", str(c_file), "-lm", "-o", str(exe_file)],
        check=True,
    )
    out = subprocess.run([str(exe_file)], capture_output=True, text=True, check=True).stdout.strip()
    return {"status": "COMPILED_AND_VERIFIED", "compiler": cc, "ymm_regs_used": ymm_regs, "report": out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile and audit a SuperSpear MCP kernel via XENO-CC")
    parser.add_argument("--name", default="spear_mcp_silu_probe", help="Kernel C identifier")
    parser.add_argument("--ymm-regs", type=int, default=6, help="Static YMM register count (must be <= 8)")
    args = parser.parse_args()

    spec = {"name": args.name, "ymm_regs_used": args.ymm_regs}
    with tempfile.TemporaryDirectory() as td:
        res = compile_and_audit_mcp_kernel(spec, Path(td))
        print("=== V6.2B : SUPERSPEAR MCP -> XENO-CC LIVE COMPILE & AUDIT ===")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
