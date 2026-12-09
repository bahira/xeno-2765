#!/usr/bin/env python3
"""Charts de comparaison PyTorch (baseline) vs XENO+SPEAR — donnees de la session."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path("charts")
OUT.mkdir(exist_ok=True)

# Palette
C_TORCH = "#4C72B0"   # bleu = baseline PyTorch
C_XENO  = "#DD8452"   # orange = XENO+SPEAR
C_XOLD  = "#C44E52"   # rouge = XENO AVX2 (avant optimisation)
C_ACCENT = "#55A868"  # vert = progression

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130,
})

# ─────────────────────────────────────────────────────────────
# Chart 1 : progression du ratio global
# ─────────────────────────────────────────────────────────────
steps = ["AVX2\nbaseline", "+ fwd GEMM\nbloqué", "+ bwd_dx\nbloqué",
         "+ bwd_dw\nhybride", "+ fwd\nhybride", "+ fwd2/bwd2\n& cache cursors",
         "+ cache w_dec\ndecodé"]
ratios = [0.27, 0.48, 0.57, 0.62, 0.65, 0.68, 0.71]

fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(steps, ratios, color=C_ACCENT, edgecolor="white", width=0.65)
bars[0].set_color(C_XOLD)
bars[-1].set_color(C_XENO)
for b, r in zip(bars, ratios):
    ax.text(b.get_x() + b.get_width()/2, r + 0.012, f"{r:.2f}x",
            ha="center", fontweight="bold", fontsize=12)
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.text(6.4, 1.01, "parité torch", ha="right", fontsize=9, color="gray")
ax.set_ylabel("Ratio de vitesse (PyTorch / XENO) — plus = mieux")
ax.set_title("Progression du ratio de vitesse au fil des optimisations")
ax.set_ylim(0, 1.12)
fig.tight_layout()
fig.savefig(OUT / "1_progression_ratio.png", bbox_inches="tight")
plt.close(fig)

# ─────────────────────────────────────────────────────────────
# Chart 2 : par-kernel, torch vs XENO (B=512, OMP=2)
# ─────────────────────────────────────────────────────────────
# 2 phases : Fwd | Bwd (dx+dw). Torch bwd = (fwd+bwd) - fwd.
data = {
    "512 → 1536 (gate/up)": {
        "torch_fwd": 5.09, "torch_bwd": 14.79 - 5.09,
        "old_fwd": 24.60,
        "xeno_fwd": 7.80, "xeno_dx": 7.85, "xeno_dw": 8.17,
    },
    "1536 → 512 (down)": {
        "torch_fwd": 5.03, "torch_bwd": 14.72 - 5.03,
        "old_fwd": 32.87,
        "xeno_fwd": 11.59, "xeno_dx": 11.79, "xeno_dw": 9.39,
    },
}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, (title, d) in zip(axes, data.items()):
    x = np.arange(2)  # 0 = Fwd, 1 = Bwd
    w = 0.26
    # torch
    ax.bar(x[0] - w, d["torch_fwd"], w, color=C_TORCH, label="PyTorch")
    ax.bar(x[1] - w, d["torch_bwd"], w, color=C_TORCH)
    ax.text(x[0] - w, d["torch_fwd"] + 0.3, f"{d['torch_fwd']:.1f}",
            ha="center", fontsize=9, color=C_TORCH, fontweight="bold")
    ax.text(x[1] - w, d["torch_bwd"] + 0.3, f"{d['torch_bwd']:.1f}",
            ha="center", fontsize=9, color=C_TORCH, fontweight="bold")
    # XENO AVX2 (fwd seul)
    ax.bar(x[0], d["old_fwd"], w, color=C_XOLD, alpha=0.55, label="XENO AVX2 (avant)")
    ax.text(x[0], d["old_fwd"] + 0.3, f"{d['old_fwd']:.1f}",
            ha="center", fontsize=9, color=C_XOLD, fontweight="bold")
    # XENO final : fwd / bwd empilé (dx + dw)
    ax.bar(x[0] + w, d["xeno_fwd"], w, color=C_XENO, label="XENO final")
    ax.bar(x[1] + w, d["xeno_dx"], w, color=C_XENO)
    ax.bar(x[1] + w, d["xeno_dw"], w, bottom=d["xeno_dx"], color=C_XENO, alpha=0.55)
    ax.text(x[0] + w, d["xeno_fwd"] + 0.3, f"{d['xeno_fwd']:.1f}",
            ha="center", fontsize=9, fontweight="bold")
    ax.text(x[1] + w, d["xeno_dx"] + d["xeno_dw"] + 0.3,
            f"{d['xeno_dx'] + d['xeno_dw']:.1f}", ha="center",
            fontsize=9, fontweight="bold")
    ax.text(x[1] + w, d["xeno_dx"] / 2, f"dx {d['xeno_dx']:.1f}",
            ha="center", fontsize=8, color="white")
    ax.text(x[1] + w, d["xeno_dx"] + d["xeno_dw"] / 2, f"dw {d['xeno_dw']:.1f}",
            ha="center", fontsize=8, color="white")
    ax.set_xticks(x, ["Forward", "Backward (dx+dw)"])
    ax.set_title(title)
    ax.set_ylabel("ms par appel (B=512)")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("Par phase : PyTorch vs XENO (plus bas = plus rapide)",
             fontweight="bold", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT / "2_kernels_torch_vs_xeno.png", bbox_inches="tight")
plt.close(fig)

# ─────────────────────────────────────────────────────────────
# Chart 3 : global ms/step empilé + débit
# ─────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

names = ["Baseline\nPyTorch", "XENO + SPEAR\n(final)"]
fwd_bwd = [645.16, 945.69]
opt_pack = [23.63, 37.88]
x = np.arange(2)
b1 = ax1.bar(x, fwd_bwd, 0.5, color=[C_TORCH, C_XENO], label="Fwd+Bwd")
b2 = ax1.bar(x, opt_pack, 0.5, bottom=fwd_bwd, color=[C_TORCH, C_XENO],
             alpha=0.4, label="Opt+Pack (AdamW + re-pack)")
for xi, fb, op in zip(x, fwd_bwd, opt_pack):
    ax1.text(xi, fb + op + 15, f"{fb + op:.0f} ms/step",
             ha="center", fontweight="bold", fontsize=11)
    ax1.text(xi, fb / 2, f"{fb:.0f}", ha="center", color="white", fontsize=10)
ax1.set_xticks(x, names)
ax1.set_ylabel("ms par step (plus bas = mieux)")
ax1.set_title("Temps d'entraînement par step")
ax1.legend(fontsize=8, loc="upper left")
ax1.set_ylim(0, 1150)

toks = [3062.2, 2082.2]
bars = ax2.bar(x, toks, 0.5, color=[C_TORCH, C_XENO])
for b, t in zip(bars, toks):
    ax2.text(b.get_x() + b.get_width()/2, t + 40, f"{t:.0f} tok/s",
             ha="center", fontweight="bold", fontsize=11)
ax2.set_xticks(x, names)
ax2.set_ylabel("Débit (tokens/s — plus haut = mieux)")
ax2.set_title("Débit d'entraînement")
ax2.set_ylim(0, 3600)
ax2.text(0.5, 0.92, "ratio final : 0.68x", transform=ax2.transAxes,
         ha="center", fontsize=12, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e0", ec=C_XENO))

fig.suptitle("Benchmark global Mini-LLaMA (12 steps, corpus intégré)",
             fontweight="bold", fontsize=13, y=1.03)
fig.tight_layout()
fig.savefig(OUT / "3_global_ms_debit.png", bbox_inches="tight")
plt.close(fig)

# ─────────────────────────────────────────────────────────────
# Chart 4 : FFN par micro-step — avant vs après
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.4))
cats = ["AVX2\nbaseline", "XENO final"]
# AVX2 : fwd mesuré (4×24.60 + 2×32.87) ; total FFN AVX2 mesuré = 557 ms
# → bwd = 557 - fwd
old_fwd = 4 * 24.60 + 2 * 32.87          # 164 ms
old_bwd = 557 - old_fwd                  # 393 ms
new_fwd = 4 * 7.80 + 2 * 11.59           # 54 ms
new_bwd = 4 * (7.85 + 8.17) + 2 * (11.79 + 9.39)  # 107 ms

x = np.arange(2)
w = 0.45
ax.bar(x, [old_fwd, new_fwd], w, color=C_XOLD, alpha=0.75, label="Fwd (FFN)")
ax.bar(x, [old_bwd, new_bwd], w, bottom=[old_fwd, new_fwd],
       color=C_XENO, label="Bwd dx+dw (FFN)")
for xi, f, b in zip(x, [old_fwd, new_fwd], [old_bwd, new_bwd]):
    ax.text(xi, f + b + 12, f"{f + b:.0f} ms", ha="center",
            fontweight="bold", fontsize=12)
    ax.text(xi, f / 2, f"{f:.0f}", ha="center", color="white", fontsize=10)
    ax.text(xi, f + b / 2, f"{b:.0f}", ha="center", color="white", fontsize=10)
ax.set_xticks(x, cats)
ax.set_ylabel("ms par micro-step FFN (4+2 couches, B=512)")
ax.set_title("FFN complet par micro-step : 557 → 161 ms  (×3.4 plus rapide)")
ax.legend(fontsize=10)
ax.set_ylim(0, 640)
fig.tight_layout()
fig.savefig(OUT / "4_ffn_avant_apres.png", bbox_inches="tight")
plt.close(fig)

print("charts générés :")
for f in sorted(OUT.glob("*.png")):
    print(" ", f)
