# -*- coding: utf-8 -*-
"""导出蒸馏树图与前 10 条规则（覆盖率、精度、与集成一致率）。"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.tree import DecisionTreeClassifier, plot_tree
import lightgbm as lgb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.join(BASE, "revision_v8")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

FONT = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

FEAT_ZH = {
    "ability": "能力", "prior": "先验", "interest": "兴趣", "difficulty": "难度",
    "stage_id": "阶段", "mastery": "掌握度", "fatigue": "疲劳",
    "last_success": "上次成功", "backtracks": "回退",
    "mastery_diff": "掌握×难度", "ability_fatigue": "能力×疲劳",
    "prior_stage": "先验×阶段", "last_success_diff": "成功×难度",
    "backtracks_mastery": "回退×掌握", "interest_stage": "兴趣×阶段",
}
ACTION_ZH = {0: "强支架", 1: "中等支架", 2: "弱支架", 3: "放手挑战"}


def main():
    tr = S.sample_training_states(seed=100, env=S.STD, conservative=True, strength="mild")
    X = tr[S.FULL_FEATURES]
    y = tr["label"]

    full = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                              learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                              bagging_fraction=0.85, bagging_freq=5,
                              random_state=0, verbosity=-1).fit(X, y)
    pseudo = full.predict(X)
    dist = DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                  random_state=0).fit(X, pseudo)

    ens = full.predict(X)
    rule_pred = dist.predict(X)
    fidelity = float((ens == rule_pred).mean())

    # 叶子规则
    tree = dist.tree_
    feat = S.FULL_FEATURES
    rules = []

    def walk(node, conds):
        if tree.children_left[node] == tree.children_right[node]:
            rules.append((node, list(conds)))
            return
        f = feat[tree.feature[node]]
        thr = float(tree.threshold[node])
        conds.append((f, "<=", thr))
        walk(tree.children_left[node], conds)
        conds[-1] = (f, ">", thr)
        walk(tree.children_right[node], conds)
        conds.pop()

    walk(0, [])
    rows = []
    n_total = len(tr)
    for node, conds in rules:
        mask = np.ones(n_total, dtype=bool)
        for f, op, thr in conds:
            vals = tr[f].values
            mask &= (vals <= thr) if op == "<=" else (vals > thr)
        n = int(mask.sum())
        if n == 0:
            continue
        cls = int(np.bincount(rule_pred[mask], minlength=4).argmax())
        order = [ACTION_ZH[i] for i in range(4)]
        path = []
        for f, op, thr in conds:
            path.append(f"{FEAT_ZH.get(f, f)} {op} {thr:.2f}")
        precision = float((rule_pred[mask] == cls).mean())
        agree = float((ens[mask] == rule_pred[mask]).mean())
        rows.append(dict(
            rule_id=node, conditions=" 且 ".join(path), action=cls, action_zh=ACTION_ZH[cls],
            coverage=n / n_total, n=n, precision=precision, ensemble_agreement=agree))
    rdf = pd.DataFrame(rows).sort_values(["coverage", "precision"], ascending=False)
    rdf.to_csv(os.path.join(OUT, "distilled_top_rules.csv"), index=False, encoding="utf-8-sig")
    top10 = rdf.head(10)
    top10.to_csv(os.path.join(OUT, "distilled_top10_rules.csv"), index=False, encoding="utf-8-sig")

    # 树图：前两层概览，保证缩放到版心后字号不小于 6 pt
    from matplotlib.patches import FancyBboxPatch

    tree = dist.tree_
    levels = [[0]]
    for _ in range(2):
        nxt = []
        for node in levels[-1]:
            l, r = tree.children_left[node], tree.children_right[node]
            if l != r:
                nxt.extend([l, r])
        levels.append(nxt)

    def depth2_node(row):
        node = 0
        for _ in range(2):
            l, r = tree.children_left[node], tree.children_right[node]
            if l == r:
                return node
            f = tree.feature[node]
            node = l if row[f] <= tree.threshold[node] else r
        return node

    Xv = X.values
    anc = np.array([depth2_node(Xv[i]) for i in range(len(Xv))])

    pos = {0: (0.5, 0.84)}
    for d, k, y in ((1, 2, 0.56), (2, 4, 0.20)):
        for x, node in zip(np.linspace(0.14, 0.86, k), levels[d]):
            pos[node] = (float(x), y)

    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 0.98)
    ax.axis("off")
    for d in (0, 1):
        for node in levels[d]:
            l, r = tree.children_left[node], tree.children_right[node]
            if l == r or l not in pos or r not in pos:
                continue
            x0, y0 = pos[node]
            for ch in (l, r):
                x1, y1 = pos[ch]
                ax.annotate("", xy=(x1, y1 + 0.095), xytext=(x0, y0 - 0.075),
                            arrowprops=dict(arrowstyle="-|>", color="#4a5a6a", lw=1.1))
    for d in (0, 1, 2):
        for node in levels[d]:
            x, y = pos[node]
            if d < 2:
                f = tree.feature[node]
                txt = "%s≤%.2f" % (FEAT_ZH.get(S.FULL_FEATURES[f], S.FULL_FEATURES[f]),
                                   tree.threshold[node])
                fc, w, h, fs = "#eef3f8", 0.19, 0.10, 9.8
            else:
                mask = anc == node
                cov = float(mask.mean())
                act = int(np.bincount(rule_pred[mask], minlength=4).argmax())
                agree = float((ens[mask] == rule_pred[mask]).mean())
                txt = "→%d %s\n覆盖 %.1f%%｜一致 %.2f" % (act, ACTION_ZH[act], cov * 100, agree)
                fc, w, h, fs = "#ffffff", 0.215, 0.155, 9.4
            ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                        boxstyle="round,pad=0.008,rounding_size=0.015",
                                        linewidth=1.0, edgecolor="#31506e", facecolor=fc))
            ax.text(x, y, txt, ha="center", va="center", fontsize=fs,
                    color="#1f2d3d", linespacing=1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "distilled_tree.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 整树保真度（训练样本）
    json.dump(dict(fidelity_train=round(fidelity, 4), n_train=int(n_total),
                   n_leaves=len(rdf), depth=5),
              open(os.path.join(OUT, "tree_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("fidelity", round(fidelity, 4), "leaves", len(rdf), flush=True)
    print(top10[["conditions", "action_zh", "coverage", "precision", "ensemble_agreement"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
