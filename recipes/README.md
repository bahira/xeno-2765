# Recipes

Runnable setups for the XENO artifacts, each honest about what works on which
hardware.

| Recipe | Target | What it shows |
|---|---|---|
| [dgx-spark](dgx-spark/README.md) | DGX Spark (GB10, 128 GB unified, Arm64) | inspect the `.xnt` artifact, serve, benchmark, charts, Arm64 status |
| [quantization](quantization/README.md) | any machine, from a 16 GB laptop to a 141 GB H100 | which quantization fits which memory budget, how to produce it, and where XENO stops helping |

`quantization/plan.py` answers "what can I run with N GB?" without downloading
anything:

```bash
python recipes/quantization/plan.py --memory 16
```
