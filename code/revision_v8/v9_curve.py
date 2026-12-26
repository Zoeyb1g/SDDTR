# -*- coding: utf-8 -*-
"""O1: 蒸馏深度—保真度—性能曲线（20 种子，深度 2–7）。"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
FONT = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

DEPTHS = [2, 3, 4, 5, 6, 7]


def node_depths(tree):
    depths = np.zeros(tree.node_count, dtype=int)
    stack = [(0, 0)]
    while stack:
        n, d = stack.pop()
        depths[n] = d
        l, r = tree.children_left[n], tree.children_right[n]
        if l != r:
            stack.append((l, d + 1))
            stack.append((r, d + 1))
    return depths


def leaf_info(dist):
    tree = dist.tree_
    depths = node_depths(tree)
    leaves = [n for n in range(tree.node_count)
              if tree.children_left[n] == tree.children_right[n]]
    return len(leaves), float(np.mean([depths[n] for n in leaves]))


def main(n_seeds):
    t0 = time.time()
    rows = []
    for seed in range(n_seeds):
        tr = S.sample_training_states(seed=100 + seed, env=S.STD,
                                      conservative=True, strength="mild")
        X = tr[S.FULL_FEATURES]
        y = tr["label"]
        ens = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                 learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                 bagging_fraction=0.85, bagging_freq=5,
                                 random_state=seed, verbosity=-1).fit(X, y)
        pseudo = ens.predict(X)
        policies = {"SDDTR": S.make_model_policy(ens, S.FULL_FEATURES),
                    "fixed": S.pol_fixed}
        meta = {}
        for d in DEPTHS:
            dist = DecisionTreeClassifier(max_depth=d, class_weight="balanced",
                                          random_state=seed).fit(X, pseudo)
            policies[f"dist_d{d}"] = S.make_model_policy(dist, S.FULL_FEATURES)
            n_leaf, mean_len = leaf_info(dist)
            fid = float((ens.predict(X) == dist.predict(X)).mean())
            meta[d] = dict(leaves=n_leaf, mean_rule_len=mean_len, fidelity=fid)

        ep, _ = S.evaluate_seed(seed, None, env=S.STD, n_eval=S.N_EVAL,
                                policies=policies)
        g = ep.groupby("policy").agg(
            success=("episode_success", "mean"),
            reward=("total_reward", "mean"),
            backtracks=("total_backtracks", "mean"),
            time=("total_time", "mean")).reset_index()
        for _, r in g.iterrows():
            pol = r.policy
            d = int(pol.split("dist_d")[1]) if pol.startswith("dist_d") else None
            rows.append(dict(seed=seed, policy=pol, depth=d,
                             success=float(r.success), reward=float(r.reward),
                             backtracks=float(r.backtracks), time=float(r.time),
                             leaves=(meta[d]["leaves"] if d else None),
                             mean_rule_len=(meta[d]["mean_rule_len"] if d else None),
                             fidelity=(meta[d]["fidelity"] if d else 1.0)))
        print(f"[seed {seed:02d}] done {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "distill_depth_v9.csv"), index=False, encoding="utf-8-sig")

    agg = df[df.policy.str.startswith("dist_d")].groupby("depth").agg(
        success=("success", "mean"), success_sd=("success", "std"),
        reward=("reward", "mean"), backtracks=("backtracks", "mean"),
        leaves=("leaves", "mean"), mean_rule_len=("mean_rule_len", "mean"),
        fidelity=("fidelity", "mean"), fidelity_sd=("fidelity", "std")).reset_index()
    base_mean = df.loc[df.policy == "SDDTR", ["success", "reward"]].mean()
    base_success, base_reward = float(base_mean["success"]), float(base_mean["reward"])
    agg["succ_loss_pp"] = (base_success - agg.success) * 100
    agg["reward_loss_pct"] = (base_reward - agg.reward) / base_reward * 100
    agg.to_csv(os.path.join(OUT, "distill_depth_summary_v9.csv"), index=False, encoding="utf-8-sig")
    print(agg.round(4).to_string(index=False), flush=True)

    # 双面板图
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300)
    ax = axes[0]
    ax.errorbar(agg.fidelity, agg.success, yerr=agg.success_sd / np.sqrt(n_seeds),
                marker="o", color="#2c6e9b", lw=1.4, ms=5, capsize=2.5)
    for _, r in agg.iterrows():
        ax.annotate(f"d{int(r.depth)}", (r.fidelity, r.success),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.axhline(base_success, color="#888", ls="--", lw=1)
    ax.set_xlabel("与集成模型一致率（保真度）", fontsize=8.5)
    ax.set_ylabel("回合成功率", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_title("(a) 保真度—成功率", fontsize=9)
    ax = axes[1]
    ax.errorbar(agg.leaves, agg.success, yerr=agg.success_sd / np.sqrt(n_seeds),
                marker="s", color="#b5651d", lw=1.4, ms=5, capsize=2.5)
    for _, r in agg.iterrows():
        ax.annotate(f"d{int(r.depth)}", (r.leaves, r.success),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.axhline(base_success, color="#888", ls="--", lw=1)
    ax.set_xlabel("叶节点（规则）数", fontsize=8.5)
    ax.set_ylabel("回合成功率", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_title("(b) 规则数—成功率", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_depth.png"), bbox_inches="tight")
    plt.close(fig)

    json.dump(dict(n_seeds=n_seeds, base_success=base_success,
                   base_reward=base_reward,
                   runtime_s=round(time.time() - t0, 1)),
              open(os.path.join(OUT, "distill_depth_meta_v9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    main(a.seeds)
