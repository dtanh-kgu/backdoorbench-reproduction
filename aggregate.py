#!/usr/bin/env python3
"""Tong hop results/*/ thanh bang so lieu (results/summary/*.csv) va hinh.

Moi con so deu doc tu file CSV do BackdoorBench ghi ra; khong nhap tay.
So lieu bai goc: results/paper_cifar10.csv (tai lieu bo sung cua Wu et al., 2022).
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results"); S = R / "summary"; S.mkdir(exist_ok=True)
FINAL = {"": "attack_df.csv", "ft": "ft_df.csv", "ft-sam": "log/d-sam_df.csv", "clp": "clp_df_summary.csv",
         "anp": "anp_df_summary.csv", "fp": "finetune_df.csv"}
M = ["test_acc", "test_asr", "test_ra"]

rows, sweep = [], []
for d in sorted(p for p in R.iterdir() if (p / "DONE").exists()):
    m = re.fullmatch(r"(clean|badnet|blended)(?:_p(\d+))?_s(\d+)(?:__([a-z-]+)(_\w+)?)?", d.name)
    if not m:
        continue
    att, p, seed, df, var = m[1], m[2], int(m[3]), m[4] or "", m[5] or ""
    f = next(iter(sorted(d.rglob(Path(FINAL[df]).name))), None)
    if f is None:
        print("THIEU", d.name); continue
    t = pd.read_csv(f)
    r = dict(attack=att, pratio=int(p) if p else 0, seed=seed, defense=(df + var) or "none")
    r.update({k: 100 * float(t[k].iloc[-1]) if k in t else np.nan for k in M})
    rows.append(r)
    if df == "anp":
        w = pd.read_csv(next(d.rglob("threshold_df.csv")))
        for _, x in w.iterrows():
            sweep.append(dict(attack=att, pratio=int(p), seed=seed, threshold=round(x.threshold, 2),
                              **{k: 100 * x[k] for k in M}))
raw = pd.DataFrame(rows); raw.to_csv(S / "raw.csv", index=False)
sw = pd.DataFrame(sweep); sw.to_csv(S / "anp_sweep.csv", index=False)

# ANP: chon nguong kieu benchmark (nhin ASR tren tap kiem thu) va kieu nguoi phong thu (chi nhin C-Acc)
sel = []
base = raw[raw.defense == "none"].set_index(["attack", "pratio", "seed"])
for key, g in sw.groupby(["attack", "pratio", "seed"]) if len(sw) else []:
    a0 = base.loc[key, "test_acc"]; g = g.sort_values("threshold")
    for rule, tol in [("oracle", 10), ("cacc_drop2", 2), ("cacc_drop5", 5), ("cacc_drop10", 10)]:
        ok = g[(a0 - g.test_acc) / a0 * 100 < tol]
        if rule == "oracle":
            x = ok.loc[ok.test_asr.idxmin()] if len(ok) else g.iloc[0]
        else:                                  # cat manh nhat ma C-Acc con trong muc cho phep, dung khi vuot
            bad = np.flatnonzero(((a0 - g.test_acc) / a0 * 100 >= tol).values)
            x = g.iloc[max((bad[0] if len(bad) else len(g)) - 1, 0)]
        sel.append(dict(zip(["attack", "pratio", "seed"], key), rule=rule, threshold=x.threshold, **{k: x[k] for k in M}))
sel = pd.DataFrame(sel); sel.to_csv(S / "anp_selection.csv", index=False)


def ms(df, by):
    g = df.groupby(by)[M].agg(["mean", "std", "count"]); g.columns = ["_".join(c) for c in g.columns]
    return g.drop(columns=[f"{k}_count" for k in M[1:]]).rename(columns={"test_acc_count": "n"}).reset_index()


t = ms(raw, ["attack", "pratio", "defense"])
pf = R / "paper_cifar10.csv"
if pf.exists():
    t = t.merge(pd.read_csv(pf), how="left", on=["attack", "pratio", "defense"])
t.to_csv(S / "summary.csv", index=False)
if len(sel):
    ms(sel, ["attack", "pratio", "rule"]).to_csv(S / "anp_selection_summary.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 30)
print(t.round(2).to_string())
if len(sel): print(ms(sel, ["attack", "pratio", "rule"]).round(2).to_string())
