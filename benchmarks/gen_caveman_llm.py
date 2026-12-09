"""Generate Pareto-Caveman training pairs with an LLM (OpenAI-compatible API).

Writes JSONL {"verbose": ..., "caveman": ...} and appends the rendered pairs to the
char-level corpus used by train_lm_benchmark.py.

Env: SUBQ_API_KEY (required), SUBQ_BASE_URL (default https://api.subq.ai/v1),
     SUBQ_MODEL (default subq-savant-1.4).

usage: python benchmarks/gen_caveman_llm.py --calls 20 --per-call 12
"""
import argparse
import json
import os
import random
import time
import urllib.request

SYSTEM = (
    "You write training data for a tiny language model that learns Pareto-Caveman style: "
    "compress a verbose request into the 20% that matters, in caveman primitives "
    "(want/do/check/skip/good/done), max 5 words per thought. "
    "Reply ONLY with a JSON array of objects {\"verbose\": str, \"caveman\": str}. "
    "No markdown, no commentary."
)

TOPICS = [
    "debugging a race condition", "writing a REST API", "reviewing a pull request",
    "planning a migration", "optimizing a SQL query", "designing a cache",
    "handling a production incident", "writing tests", "refactoring a parser",
    "setting up CI", "profiling a slow function", "explaining a stack trace",
    "budgeting a project", "summarizing a meeting", "cooking a recipe",
    "planning a trip", "negotiating a contract", "triaging a bug report",
    "writing documentation", "onboarding a new teammate", "choosing a database",
    "shipping a release", "responding to an outage page", "training a small model",
]

USER = (
    "Write {n} pairs about: {topic}. French or English, varied lengths and tones. "
    "The verbose side is a realistic long-winded request; the caveman side keeps every "
    "decision that matters and drops everything else. JSON array only."
)


def call_once(base, key, model, n, topic):
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(n=n, topic=topic)},
        ],
        "temperature": 1.0,
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    text = data["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    pairs = json.loads(text)
    return [p for p in pairs if isinstance(p, dict) and p.get("verbose") and p.get("caveman")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--per-call", type=int, default=12)
    ap.add_argument("--out", default="benchmarks/data/caveman_llm.jsonl")
    ap.add_argument("--corpus", default="benchmarks/data/caveman_synth_api.txt")
    args = ap.parse_args()

    key = os.environ["SUBQ_API_KEY"]
    base = os.environ.get("SUBQ_BASE_URL", "https://api.subq.ai/v1")
    model = os.environ.get("SUBQ_MODEL", "subq-savant-1.4")
    rng = random.Random(7)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    pairs = []
    for i in range(args.calls):
        topic = rng.choice(TOPICS)
        for attempt in range(2):
            try:
                got = call_once(base, key, model, args.per_call, topic)
                pairs.extend(got)
                print(f"[{i+1}/{args.calls}] {topic}: +{len(got)} ({len(pairs)} total)")
                break
            except Exception as e:  # noqa: BLE001 - API flaky, retry once
                print(f"[{i+1}/{args.calls}] {topic}: echec ({e}), essai {attempt+1}/2")
                time.sleep(3)

    with open(args.out, "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(args.corpus, "w", encoding="utf-8", newline="") as fh:
        for p in pairs:
            fh.write(f"task: {p['verbose']}\n=> {p['caveman']}\n\n")
    print(f"wrote {args.out} ({len(pairs)} pairs) and {args.corpus}")


if __name__ == "__main__":
    main()
