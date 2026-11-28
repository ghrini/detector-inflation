"""Compare a fresh run with reference files: python code/compare_results.py <ref results dir> [<ref paper dir>]"""
import glob, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref, paper = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
TOL = 1e-6
bad = n = 0


def worst_difference(x, y):
    w = 0.0
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            diff = ~((u == v) | (np.isnan(u) & np.isnan(v)))
            if diff.any():
                d = np.abs(u[diff] - v[diff])
                w = max(w, float("inf") if np.isnan(d).any() else float(d.max()))
        elif not x[c].astype(str).equals(y[c].astype(str)):
            w = float("inf")
    return w


for a in sorted(glob.glob(os.path.join(ref, "*.csv")) + glob.glob(os.path.join(ref, "*.parquet"))):
    name = os.path.basename(a)
    b = os.path.join(ROOT, "results", name)
    if not os.path.exists(b):
        print("MISSING", name); bad += 1; continue
    rd = pd.read_csv if a.endswith(".csv") else pd.read_parquet
    x, y = rd(a), rd(b)
    n += 1
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        print("SHAPE DIFFERS", name, x.shape, y.shape); bad += 1; continue
    w = worst_difference(x, y)
    bad += w >= TOL
    print("ok  " if w < TOL else "DIFF", name, f"max |difference| {w:.1e}")
if paper:
    for f in ["numbers.tex"] + ["tables/" + os.path.basename(p) for p in sorted(glob.glob(os.path.join(paper, "tables", "*.tex")))]:
        x, y = (open(os.path.join(d, f), encoding="utf8").read().splitlines() for d in (paper, os.path.join(ROOT, "paper")))
        d = [(u, v) for u, v in zip(x, y) if u != v]
        ok = not d and len(x) == len(y)
        n += 1; bad += not ok
        print("ok  " if ok else "DIFF", "paper/" + f, "" if ok else f"{len(d)} lines differ ({len(x)} vs {len(y)} lines), e.g. {d[:2]}")
print(f"{n} files compared, {bad} problems")
sys.exit(int(bad > 0))
