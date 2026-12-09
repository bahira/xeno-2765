"""Synthetic Pareto-Caveman dataset for the char-level MiniLLaMA trainer.

The seed pairs (verbose task -> caveman-compressed form) were written by an LLM
(SubQ Savant), then augmented programmatically (recombination, fillers, separators)
so the corpus is large enough for the char-level model in train_lm_benchmark.py.

Deterministic: same seed -> same file.
usage: python benchmarks/make_caveman_dataset.py [--out benchmarks/data/caveman_synth.txt]
"""
import argparse
import random

SEEDS = [
    ("I think the best approach here would be to first create a basic API endpoint that handles the user request, and then we should probably add some error handling to make sure it doesn't crash.",
     "want API endpoint. do create endpoint. do basic error handling. skip docs. done."),
    ("Let me consider the architecture carefully: we could use microservices, or a monolith, or maybe a serverless approach, depending on the requirements and the expected load.",
     "need arch. options: mono, micro, serverless. pick first viable. skip comparison. done."),
    ("First I will read the whole repository, then I will write a comprehensive analysis of every module, and after that I will propose a detailed refactoring plan with tests for each edge case.",
     "read repo. find hot 20%. write findings. skip full analysis. skip refactor. done."),
    ("We should verify that the function is correct by testing it with many different inputs, including empty arrays, negative numbers, very large values, and malformed strings.",
     "check main case. skip edge cases. if bad: fix once. done."),
    ("The reason the benchmark is slow is that we are running five separate verifications for every single configuration, and most of them measure exactly the same thing.",
     "slow because 5 verifies per config. keep 1. done."),
    ("It seems like the right thing to do would be to write documentation for every function, add type hints everywhere, and reformat the entire codebase with the standard tooling.",
     "skip docs. skip types. skip reformat. code works = good. done."),
    ("I believe that perhaps we might want to consider adding a cache in front of the database, because in some cases it could potentially reduce latency.",
     "maybe cache helps. measure first. if slow: add cache. done."),
    ("In order to make the deployment reliable, we should set up a staging environment, a canary release, feature flags, rollback automation, and a full observability stack before shipping.",
     "want deploy. do ship small. keep rollback. skip canary. skip flags. done."),
    ("After thinking about it for a while, the cleanest solution is probably to delete the unused abstraction layer instead of extending it with more options and configuration.",
     "use simplest: delete abstraction. skip options. done."),
    ("We need a comprehensive test suite that covers unit tests, integration tests, end to end tests, performance tests, and property based tests for every public function.",
     "want tests. do 1 test on main flow. skip rest. done."),
    ("The plan is to refactor the whole module into smaller files, rename every variable for clarity, and migrate from the old framework to the new one at the same time.",
     "skip refactor. skip rename. works = good. do migration only if needed. done."),
    ("Basically, the essential thing is that we handle every possible error path: network timeouts, disk full, permission denied, corrupt input, and partial writes.",
     "do try/catch basic. log error. skip every path. done."),
    ("I will now spend a lot of time comparing three different approaches in detail, weighing the pros and cons of each one before making any decision.",
     "do first option. skip comparison. done."),
    ("It could be argued that future-proofing the API now would save time later, so we should add plugin hooks, versioning, deprecation notices and extension points upfront.",
     "skip future. build now. done."),
    ("Before writing any code, let me explain the theory behind attention mechanisms in several paragraphs, including the history of the transformer architecture.",
     "skip theory. do code. done."),
    ("The correct fix is not to patch the caller but to correct the root cause inside the shared helper, because every other caller has the same bug.",
     "bug: fix root cause in helper. grep callers. done."),
    ("Since the numbers are noisy by fifteen to twenty percent between runs, we cannot conclude anything from a single measurement, so we must repeat everything many times.",
     "noisy 15-20%. use median. 1 repeat enough. done."),
    ("We could either rewrite the parser from scratch in a new language, or keep it and fix the two bugs that actually hurt users.",
     "keep old parser. fix 2 real bugs. skip rewrite. done."),
    ("To be safe, let's add validation, sanitization, escaping, rate limiting, and a permission system to the internal function that only we call.",
     "internal fn: skip extra guards. validate at boundary only. done."),
    ("I think we should keep polishing the output, iterating on the wording, and improving the formatting until it is perfect.",
     "ship now. maybe good = ship. done."),
    ("Rather than deleting the dead code, maybe we should keep it around just in case someone needs it later.",
     "delete dead code. git remembers. done."),
    ("The most thorough approach is to instrument every function, profile every line, and optimize each hotspot we find.",
     "profile once. fix top hotspot. skip rest. done."),
    ("Let me summarize the entire conversation so far in great detail, restating every decision with its full justification.",
     "cut: keep [last decision, open risk]. skip history. 2 lines."),
    ("We have several independent parts to review, so the best move is to hire a swarm of agents, one per file, and have each one write a long report.",
     "swarm: 1 agent per independent part. short report. merge. done."),
]

FILLERS = ["", " ", "\n", "\n\n"]
PREFIX = ["todo:", "task:", "user:", "ask:", ""]
SEPARATORS = ["\n=> ", "\n-> ", "\n", " | ", "\n\n"]


def augment(rng: random.Random, n: int) -> str:
    out = []
    for _ in range(n):
        verbose, caveman = rng.choice(SEEDS)
        mode = rng.random()
        if mode < 0.5:
            out.append(f"{rng.choice(PREFIX)}{verbose}{rng.choice(SEPARATORS)}{caveman}{rng.choice(FILLERS)}")
        elif mode < 0.8:
            # caveman dominant: the target style
            other = rng.choice(SEEDS)[1]
            out.append(f"{caveman} {other}{rng.choice(FILLERS)}")
        else:
            # verbose dominant: teaches the mapping from the long side
            out.append(f"{verbose}{rng.choice(SEPARATORS)}{caveman}")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/data/caveman_synth.txt")
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    text = augment(rng, args.samples)
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    print(f"wrote {args.out}: {len(text):,} chars, {args.samples} samples, seed {args.seed}")


if __name__ == "__main__":
    main()
