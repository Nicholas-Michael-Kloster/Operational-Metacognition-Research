#!/usr/bin/env python3
"""Check that every relative link in TIMELINE.md resolves and that all media, proofs, and benchmarks are linked."""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = open(os.path.join(ROOT, "TIMELINE.md"), encoding="utf-8").read()
targets = set(re.findall(r"\]\(\./([^)#]+)\)", text))
broken = sorted(t for t in targets if not os.path.exists(os.path.join(ROOT, t)))

def covered(folder, suffix):
    names = sorted(f for f in os.listdir(os.path.join(ROOT, folder)) if f.endswith(suffix))
    hit = [n for n in names if f"{folder}/{n}" in targets]
    return len(hit), len(names), [n for n in names if n not in hit]

checks = [
    ("screenshots", "media/captures/screenshots", ".png"),
    ("screencasts", "media/captures/screencasts", ".mp4"),
    ("proof scripts", "proofs", ".py"),
    ("benchmarks", "benchmarks", ".jsonl"),
]
ok = not broken
for label, folder, suffix in checks:
    h, n, missing = covered(folder, suffix)
    print(f"{label}: {h}/{n}")
    if missing:
        ok = False
        print("  not linked:", ", ".join(missing))
em = text.count("\u2014")
print(f"links checked: {len(targets)}; broken: {len(broken)}; em dashes: {em}")
for b in broken:
    print("  broken:", b)
sys.exit(0 if ok and em == 0 else 1)
