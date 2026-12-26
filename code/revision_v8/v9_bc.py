# -*- coding: utf-8 -*-
"""同数据监督基线：在与 IQL 相同的 DVM epsilon-贪心轨迹上做行为克隆（BC）。

目的：区分 IQL 的低表现来自“奖励信号难学”还是“数据支持集窄”。
BC 使用与 IQL 完全相同的轨迹与特征，只用动作标签做多分类。
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sddtr_revision_experiments as S  # noqa: E402
from v9_iql import rollout, FEATS  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))


def bca_ci(x, n_resamples=9999):
    x = np.asarray(x, dtype=float)
    if np.allclose(x, x[0]):
        return float(x[0]), float(x[0])
    r = stats.bootstrap((x,), np.mean, method="BCa", n_resamples=n_resamples,
                        confidence_level=0.95, random_state=2026)
    return float(r.confidence_interval.low), float(r.confidence_interval.high)


def main(n_seeds):
    t0 = time.time()
    rows = []
    for seed in range(n_seeds):
        tr = S.sample_training_states(seed=100 + seed, env=S.STD,
                                      conservative=True, strength="mild")
        ens = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                 learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                 bagging_fraction=0.85, bagging_freq=5,
                                 random_state=seed, verbosity=-1).fit(tr[FEATS], tr["label"])
        Xo, Ao, _, _, _ = rollout(seed)
        bc = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                bagging_fraction=0.85, bagging_freq=5,
                                random_state=seed, verbosity=-1).fit(Xo, Ao)
        policies = {"SDDTR": S.make_model_policy(ens, FEATS),
                    "BC": S.make_model_policy(bc, FEATS)}
        ep, _ = S.evaluate_seed(seed, None, env=S.STD, n_eval=S.N_EVAL, policies=policies)
        g = ep.groupby("policy").agg(
            success=("episode_success", "mean"), reward=("total_reward", "mean"),
            backtracks=("total_backtracks", "mean"), time=("total_time", "mean"),
            mastery=("final_mastery", "mean")).reset_index()
        g["seed"] = seed
        rows.append(g)
        print(f"[seed {seed:02d}] done {time.time()-t0:.0f}s", flush=True)

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, "bc_v9.csv"), index=False, encoding="utf-8-sig")

    out = {"n_seeds": n_seeds}
    for pol in ["BC", "SDDTR"]:
        d = df[df.policy == pol]
        for metric in ["success", "reward", "backtracks", "time", "mastery"]:
            out[f"{pol}_{metric}"] = float(d[metric].mean())

    piv_s = df.pivot(index="seed", columns="policy", values="success")
    diff = piv_s["BC"].values - piv_s["SDDTR"].values
    t, p = stats.ttest_rel(piv_s["BC"].values, piv_s["SDDTR"].values)
    lo, hi = bca_ci(diff)
    out["success_diff"] = float(diff.mean())
    out["success_ci"] = [lo, hi]
    out["p_success"] = float(p)
    out["dz_success"] = float(diff.mean() / (diff.std(ddof=1) + 1e-12))

    piv_r = df.pivot(index="seed", columns="policy", values="reward")
    dr = piv_r["BC"].values - piv_r["SDDTR"].values
    tr_, pr = stats.ttest_rel(piv_r["BC"].values, piv_r["SDDTR"].values)
    lor, hir = bca_ci(dr)
    out["reward_diff"] = float(dr.mean())
    out["reward_ci"] = [lor, hir]
    out["p_reward"] = float(pr)
    out["dz_reward"] = float(dr.mean() / (dr.std(ddof=1) + 1e-12))

    with open(os.path.join(OUT, "bc_paired_v9.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    main(a.seeds)
