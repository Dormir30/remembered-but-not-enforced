"""Verify the scoring pipeline before real annotation starts.

Generates three synthetic annotators, runs score.py against them in a scratch
directory, and prints the resulting statistics. The synthetic annotators are
built to track judge1, so the judge1 numbers it prints are NOT a result --
this only checks that the pipeline runs and the statistics are computable.

Usage: python3 humaneval/selftest.py
"""
import json, random, shutil, subprocess, sys, tempfile
from pathlib import Path

HE = Path(__file__).resolve().parent
key = json.loads((HE / "answer_key.json").read_text())
rng = random.Random(5)
made = []
for who, noise in [("A", 0.06), ("B", 0.10), ("C", 0.14)]:
    ans = {}
    for k in key["items"]:
        truth = k["j1"]
        if rng.random() < noise:
            truth = not truth
        a = {"used": "yes" if truth else "no",
             "confidence": str(rng.choice([3, 3, 2, 2, 1]))}
        if truth:
            a["channel"] = k["j1_channel"] if k["j1_channel"] != "none" else "direct"
        ans[k["id"]] = a
    f = HE / f"annotations_{who}.json"
    if f.exists():
        sys.exit(f"refusing to overwrite real annotations: {f}")
    f.write_text(json.dumps({"annotator": who, "n_items": len(ans), "answers": ans}))
    made.append(f)
try:
    subprocess.run([sys.executable, str(HE / "score.py")], check=True)
finally:
    for f in made:
        f.unlink()
    print("\n[selftest] synthetic annotations removed; "
          "delete results/analysis/human_* before scoring real data")
