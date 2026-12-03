"""Synthetic BF16 weights for the XENO / llm.asm tests (no upstream dependency)."""
import array


def bf16_words(values):
    """float list -> list of BF16 words (round-to-nearest-even), NaN-free inputs."""
    bits = array.array("I", array.array("f", values).tobytes())
    return [((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF for u in bits]


def gauss_values(n, rnd, sigma, mean=0.0, outliers=0.0, zero_rows=None, cols=None):
    out = [rnd.gauss(mean, sigma) for _ in range(n)]
    if outliers:
        for i in range(n):
            if rnd.random() < outliers:  # exponents outside the top-15 LUT -> v7 exceptions
                out[i] *= rnd.choice((1e4, 1e-6, 3e7))
    if zero_rows and cols:
        for r in zero_rows:  # all-zero 32-blocks exercise the zero-scale branch
            out[r * cols:(r + 1) * cols] = [0.0] * cols
    return out
