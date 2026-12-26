# -*- coding: utf-8 -*-
"""O6: 逐叶规则一致率与过渡带审计，支撑命题 P4。"""
import os
import sys
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import spearmanr, pearsonr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
MSG_LO, MSG_HI = 0.52, 0.68
DFC_LO, DFC_HI = 0.46, 0.59


def main():
    tr = S.sample_training_states(seed=100, env=S.STD, conservative=True, strength="mild")
    X = tr[S.FULL_FEATURES]
    y = tr["label"]
    ens = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                             learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                             bagging_fraction=0.85, bagging_freq=5,
                             random_state=0, verbosity=-1).fit(X, y)
    pseudo = ens.predict(X)
    dist = DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                  random_state=0).fit(X, pseudo)
    ens_pred = ens.predict(X)
    rule_pred = dist.predict(X)
    tree = dist.tree_
    feat = S.FULL_FEATURES

    leaves = []
    stack = [(0, [])]
    while stack:
        node, conds = stack.pop()
        l, r = tree.children_left[node], tree.children_right[node]
        if l == r:
            leaves.append((node, conds))
            continue
        f = feat[tree.feature[node]]
        thr = float(tree.threshold[node])
        stack.append((l, conds + [(f, "<=", thr)]))
        stack.append((r, conds + [(f, ">", thr)]))

    rows = []
    for node, conds in leaves:
        mask = np.ones(len(tr), dtype=bool)
        for f, op, thr in conds:
            vals = tr[f].values
            mask &= (vals <= thr) if op == "<=" else (vals > thr)
        n = int(mask.sum())
        if n == 0:
            continue
        agree = float((ens_pred[mask] == rule_pred[mask]).mean())
        in_band = ((MSG_LO <= tr.loc[mask, "mastery"].mean() <= MSG_HI) or
                   (DFC_LO <= tr.loc[mask, "difficulty"].mean() <= DFC_HI))
        rows.append(dict(node=node, n=n, coverage=n / len(tr), agree=agree,
                         mastery_mean=float(tr.loc[mask, "mastery"].mean()),
                         difficulty_mean=float(tr.loc[mask, "difficulty"].mean()),
                         action=int(np.bincount(rule_pred[mask], minlength=4).argmax()),
                         n_conds=len(conds), in_transition_band=bool(in_band),
                         conditions=" 且 ".join(f"{f} {op} {thr:.2f}" for f, op, thr in conds)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "rules_audit_v9.csv"), index=False, encoding="utf-8-sig")

    rho_cov, p_cov = spearmanr(df.coverage, df.agree)
    inb = df[df.in_transition_band]
    outb = df[~df.in_transition_band]

    def band_stats(mask):
        bi, bo = df[mask], df[~mask]
        return dict(n=int(mask.sum()),
                    agree_in=float(bi.agree.mean()) if len(bi) else None,
                    agree_out=float(bo.agree.mean()) if len(bo) else None,
                    frac_below_in=float((bi.agree < 0.60).mean()) if len(bi) else None,
                    frac_below_out=float((bo.agree < 0.60).mean()) if len(bo) else None)

    mmean = df.mastery_mean.values
    t1, t2 = [float(x) for x in np.quantile(mmean, [1 / 3, 2 / 3])]
    band_rob = dict(
        definition="叶节点样本平均掌握度落在 [0.52, 0.68]，或平均难度落在 [0.46, 0.59]",
        narrow=dict(range=[0.57, 0.63],
                    **band_stats((mmean >= 0.57) & (mmean <= 0.63))),
        wide=dict(range=[0.47, 0.73],
                  **band_stats((mmean >= 0.47) & (mmean <= 0.73))),
        tercile=dict(range=[round(t1, 4), round(t2, 4)],
                     **band_stats((mmean >= t1) & (mmean <= t2))),
    )
    out = dict(n_leaves=len(df), n_in_band=int(len(inb)), n_out_band=int(len(outb)),
               agree_in_band=float(inb.agree.mean()) if len(inb) else None,
               agree_out_band=float(outb.agree.mean()) if len(outb) else None,
               coverage_agreement_spearman=float(rho_cov), p=float(p_cov),
               agree_min=float(df.agree.min()), agree_max=float(df.agree.max()),
               frac_below_060=float((df.agree < 0.60).mean()),
               frac_below_060_in_band=float((inb.agree < 0.60).mean()) if len(inb) else None,
               frac_below_060_out_band=float((outb.agree < 0.60).mean()) if len(outb) else None,
               weighted_agree=float((df.agree * df.coverage).sum()),
               exact_fidelity=float((ens_pred == rule_pred).mean()),
               band_robustness=band_rob)
    json.dump(out, open(os.path.join(OUT, "rules_audit_v9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(df.sort_values("coverage", ascending=False).head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
