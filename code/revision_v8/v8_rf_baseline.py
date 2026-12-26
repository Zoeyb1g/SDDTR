# -*- coding: utf-8 -*-
"""R2: random-forest baseline for the reviewer comment "缺代表性树模型".

Same training states, same labels, same seeds and same evaluation students as
run_v8.py; only the learner is replaced by a standard random forest.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sddtr_revision_experiments as S  # noqa: E402
import run_v8 as R  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
N_SEEDS = 20
N_EVAL = 2000


def run_seed(seed):
    tr = S.sample_training_states(seed=100 + seed, env=S.STD,
                                  conservative=True, strength="mild")
    rf = RandomForestClassifier(n_estimators=220, min_samples_leaf=20,
                                max_features="sqrt", n_jobs=1,
                                random_state=seed)
    rf.fit(tr[S.FULL_FEATURES], tr["label"])
    pol = S.make_model_policy(rf, S.FULL_FEATURES)
    ep, _ = S.evaluate_seed(seed, {"rf": rf}, env=S.STD, n_eval=N_EVAL,
                            policies={"random_forest": pol})
    g = ep.groupby("policy").agg(
        success=("episode_success", "mean"), reward=("total_reward", "mean"),
        time=("total_time", "mean"), backtracks=("total_backtracks", "mean"),
        mastery=("final_mastery", "mean")).reset_index()
    return dict(seed=seed, success=float(g.success.iloc[0]),
                reward=float(g.reward.iloc[0]), time=float(g.time.iloc[0]),
                backtracks=float(g.backtracks.iloc[0]),
                mastery=float(g.mastery.iloc[0]))


def main():
    t0 = time.time()
    seed_sum = pd.read_csv(os.path.join(OUT, "seed_level_summary_v8.csv"),
                           encoding="utf-8-sig")
    sd = seed_sum[seed_sum.policy == "SDDTR"].set_index("seed")

    rows = Parallel(n_jobs=6, verbose=5)(delayed(run_seed)(s)
                                         for s in range(N_SEEDS))
    rows.sort(key=lambda r: r["seed"])
    for r in rows:
        print(f"[seed {r['seed']:02d}] succ={r['success']:.4f} "
              f"rew={r['reward']:.1f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "rf_seed_v8.csv"), index=False, encoding="utf-8-sig")

    out = {}
    for metric, col in (("success", "success"), ("reward", "reward")):
        a = df[col].values
        b = sd.loc[df.seed, col].values
        diff = a - b
        t, p = stats.ttest_rel(a, b)
        lo, hi = R.bca_ci(diff)
        out[metric] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)),
                           diff_sddtr_minus_rf=float(-diff.mean()),
                           t=float(t), p=float(p),
                           dz=float(diff.mean() / (diff.std(ddof=1) + 1e-12)),
                           ci_low=float(lo), ci_high=float(hi))
    out["mean"] = dict(success=float(df.success.mean()), reward=float(df.reward.mean()),
                       time=float(df.time.mean()), backtracks=float(df.backtracks.mean()),
                       mastery=float(df.mastery.mean()))
    out["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "rf_baseline_v8.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
