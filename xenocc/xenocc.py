#!/usr/bin/env python3
"""xenocc.py - XENO-CC source-to-source pass.

Packs a BF16 tensor with XENO-SIMD v7, emits the blob + a decode-on-the-fly GEMV
header, and substitutes the /*@XENO_TENSOR@*/ marker in a C template.

Usage: python xenocc.py <template.c.in> <tensor.bf16> <rows> <cols> <name> <out.c>
The template may use @ROWS@ and @COLS@ tokens. Run xeno_pack.exe from this folder.
"""
import os
import subprocess
import sys

def main():
    tpl, tensor, rows, cols, name, out = sys.argv[1:7]
    here = os.path.dirname(os.path.abspath(__file__))
    packer = os.path.join(here, "xeno_pack.exe")
    xeno = name + ".xeno"
    subprocess.check_call([packer, tensor, xeno, rows, cols])

    with open(name + "_blob.c", "w") as f:
        f.write('__asm__(\n'
                '".section .rdata,\\"dr\\"\\n"\n'
                '".globl %s_blob\\n"\n'
                '"%s_blob:\\n"\n'
                '".incbin \\"%s\\"\\n"\n'
                '".globl %s_blob_end\\n"\n'
                '"%s_blob_end:\\n"\n'
                '".text\\n");\n' % (name, name, xeno, name, name))

    with open(name + "_xeno.h", "w") as f:
        f.write('#pragma once\n#include <stdint.h>\n#include <string.h>\n'
                'extern const unsigned char %s_blob[], %s_blob_end[];\n'
                'static const unsigned %s_rows = %s, %s_cols = %s;\n'
                'static inline void %s_gemv(const float *x, float *y) {\n'
                '    const unsigned char *p = %s_blob; uint32_t nb; memcpy(&nb, p + 12, 4);\n'
                '    unsigned rpb = XENO_V7_BLK / %s_cols;\n'
                '    for (uint32_t b = 0; b < nb; b++) {\n'
                '        uint32_t o; memcpy(&o, p + 16 + 4 * b, 4);\n'
                '        xeno_v7_gemv_blk(p + o, x, %s_cols, y + b * rpb);\n'
                '    }\n}\n' % (name, name, name, rows, name, cols, name, name, name, name))

    src = open(tpl).read().replace("/*@XENO_TENSOR@*/", '#include "%s_xeno.h"' % name)
    src = src.replace("@ROWS@", rows).replace("@COLS@", cols)
    with open(out, "w") as f:
        f.write(src)
    print("[xenocc] %s -> %s (blob %s, header %s_xeno.h)" % (tpl, out, xeno, name))

if __name__ == "__main__":
    main()
