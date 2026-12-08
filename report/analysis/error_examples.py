"""Pick error-analysis examples from committed outputs (no model is re-run).

Usage: python error_examples.py <proj repo> [lang] [rho] > examples.md
Reads results/compress and results/reader from origin/main via `git show`.
"""
import json
import subprocess
import sys

REPO, LANG, RHO = sys.argv[1], (sys.argv[2:3] or ["zh"])[0], (sys.argv[3:4] or ["0.33"])[0]
REF = "origin/main"
READER = "Qwen2.5-7B-Instruct"
METHODS = ["m0", "m4", "m1"]
CONFIG = {"en": "eng_Latn", "zh": "zho_Hans"}[LANG]


def jsonl(path):
    out = subprocess.run(["git", "-c", "safe.directory=*", "-C", REPO, "show", f"{REF}:{path}"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    return [json.loads(l) for l in out.splitlines() if l.strip()]


comp = {m: {r["passage_id"]: r["compressed_text"] for r in jsonl(f"results/compress/{m}__{LANG}__rho{RHO}.jsonl")}
        for m in METHODS}
reads = {m: {r["question_index"]: r for r in jsonl(f"results/reader/{READER}__{m}__{LANG}__rho{RHO}.jsonl")}
         for m in METHODS}

from datasets import load_dataset  # noqa: E402  (slow import, after git reads succeed)
ds = load_dataset("facebook/belebele", CONFIG, split="test", revision="7899cdfa4e1e0d733fd77c848e2c273cb1d32be2")

# self-check: accuracies must match Table 2 of the report
acc = {m: sum(r["correct"] for r in reads[m].values()) / len(reads[m]) for m in METHODS}
print(f"<!-- acc {LANG} rho={RHO}: " + ", ".join(f"{m}={a:.3f}" for m, a in acc.items()) + " -->")
assert len(ds) == len(reads["m1"]) == 900

groups = {
    "M1 right, M0 and M4 wrong": lambda c: c["m1"] and not c["m0"] and not c["m4"],
    "M1 wrong, M0 right": lambda c: not c["m1"] and c["m0"],
}
for title, pred in groups.items():
    hits = [i for i in range(900) if pred({m: reads[m][i]["correct"] for m in METHODS})]
    hits.sort(key=lambda i: len(ds[i]["flores_passage"]))  # short passages are easier to show in a paper
    print(f"\n## {title}: {len(hits)} questions\n")
    for i in hits[:8]:
        row, pid = ds[i], reads["m1"][i]["passage_id"]
        print(f"### q{i} ({pid})\n")
        print(f"**Q:** {row['question']}  ")
        for k in range(1, 5):
            print(f"{'ABCD'[k-1]}. {row[f'mc_answer{k}']}  ")
        print(f"**Gold:** {reads['m1'][i]['gold_letter']}\n")
        print(f"- **Original:** {row['flores_passage']}")
        for m in METHODS:
            r = reads[m][i]
            print(f"- **{m.upper()}** (pred {r['pred_letter']}{' ✓' if r['correct'] else ' ✗'}): {comp[m][pid]}")
        print()
