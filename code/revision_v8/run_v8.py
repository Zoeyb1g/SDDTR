# -*- coding: utf-8 -*-
"""B 类补充实验：20 个种子、ZPD 强规则基线、效应量与 Holm 校正。

不修改原脚本；复用 sddtr_revision_experiments 的环境与模型，仅增加策略并改统计口径。
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.join(BASE, "revision_v8")
os.makedirs(OUT, exist_ok=True)

N_SEEDS = 20
N_EVAL = 2000
METRICS = ["episode_success", "total_reward", "total_backtracks", "final_mastery"]


def pol_zpd(state, rng):
    """ZPD 阈值规则（无迟滞）：低掌握给强支架，高掌握给挑战。"""
    m = state["mastery"]
    if m < 0.35:
        return 0
    if m < 0.55:
        return 1
    if m < 0.75:
        return 2
    return 3


def pol_zpd_hysteresis(state, rng):
    """ZPD 阈值 + 回退/失败迟滞的强规则基线。"""
    m, f = state["mastery"], state["fatigue"]
    bt, ls, st = state["backtracks"], state["last_success"], state["stage_id"]
    if m < 0.35:
        a = 0
    elif m < 0.55:
        a = 1
    elif m < 0.75:
        a = 2
    else:
        a = 3
    # 迟滞：连续回退或失败时提高支架强度（动作值下调）
    if bt >= 2:
        a = max(0, a - 1)
    if ls == 0 and st >= 1:
        a = max(0, a - 1)
    # 渐退：高掌握、低疲劳且无回退时允许提高挑战（动作值上调）
    if m >= 0.85 and f < 0.5 and bt == 0:
        a = min(3, a + 1)
    return int(a)


def build_policies(models, env):
    pols = S.build_policies(models, env)
    pols["zpd_rule"] = pol_zpd
    pols["zpd_hysteresis"] = pol_zpd_hysteresis
    return pols


def bca_ci(x, n_resamples=9999):
    x = np.asarray(x, dtype=float)
    if np.allclose(x, x[0]):
        return float(x[0]), float(x[0])
    try:
        r = stats.bootstrap((x,), np.mean, method="BCa", n_resamples=n_resamples,
                            confidence_level=0.95, random_state=2026)
        return float(r.confidence_interval.low), float(r.confidence_interval.high)
    except Exception:
        r = stats.bootstrap((x,), np.mean, method="percentile", n_resamples=n_resamples,
                            confidence_level=0.95, random_state=2026)
        return float(r.confidence_interval.low), float(r.confidence_interval.high)


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def main():
    t0 = time.time()
    seed_rows, env_rows = [], []
    for seed in range(N_SEEDS):
        print(f"[seed {seed:02d}] start {time.strftime('%H:%M:%S')}", flush=True)
        tr_c = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=True, strength="mild")
        tr_p = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=False)
        tr_s = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=True, strength="strong")
        models = S.fit_models(tr_c, tr_p, seed=seed, train_strong=tr_s)

        ep, _ = S.evaluate_seed(seed, models, env=S.STD, n_eval=N_EVAL,
                                policies=build_policies(models, S.STD))
        g = ep.groupby("policy").agg(
            success=("episode_success", "mean"),
            reward=("total_reward", "mean"),
            time=("total_time", "mean"),
            backtracks=("total_backtracks", "mean"),
            mastery=("final_mastery", "mean"),
            gain=("mastery_gain", "mean"),
        ).reset_index()
        g["seed"] = seed
        seed_rows.append(g)

        for env_name in ["undersupport", "shifted_ideal", "harder"]:
            env = S.ENVS[env_name]
            ep2, _ = S.evaluate_seed(seed, models, env=env, n_eval=1000,
                                     policies=build_policies(models, env))
            r = ep2.groupby("policy")["total_reward"].mean().reset_index()
            r = r.rename(columns={"total_reward": "reward"})
            r["env"] = env_name
            r["seed"] = seed
            env_rows.append(r)
        print(f"[seed {seed:02d}] done  {time.strftime('%H:%M:%S')}  elapsed={time.time()-t0:.0f}s", flush=True)

    seed_sum = pd.concat(seed_rows, ignore_index=True)
    seed_sum.to_csv(os.path.join(OUT, "seed_level_summary_v8.csv"), index=False, encoding="utf-8-sig")

    # 总体汇总（种子均值 + BCa 95%CI）
    rows = []
    for pol, d in seed_sum.groupby("policy"):
        for m in ["success", "reward", "time", "backtracks", "mastery", "gain"]:
            lo, hi = bca_ci(d[m].values)
            rows.append(dict(policy=pol, metric=m, mean=d[m].mean(), sd=d[m].std(ddof=1),
                             ci_low=lo, ci_high=hi, n_seeds=len(d)))
    final = pd.DataFrame(rows)
    final.to_csv(os.path.join(OUT, "final_summary_v8.csv"), index=False, encoding="utf-8-sig")

    # 种子级配对检验 + Cohen's dz + Holm + 差值的 BCa CI
    map_metric = {"episode_success": "success", "total_reward": "reward",
                  "total_backtracks": "backtracks", "final_mastery": "mastery"}
    baselines = ["zpd_hysteresis", "zpd_rule", "heuristic", "fixed", "random",
                 "no_conservative", "strong_conservative", "no_profile", "no_feedback",
                 "no_interactions", "shallow_tree", "distilled_dt5", "mlp_blackbox", "oracle"]
    test_rows = []
    for metric in METRICS:
        col = map_metric[metric]
        piv = seed_sum.pivot(index="seed", columns="policy", values=col)
        fam = []
        for b in baselines:
            if b not in piv.columns:
                continue
            a_, b_ = piv["SDDTR"].values, piv[b].values
            diff = a_ - b_
            t, p = stats.ttest_rel(a_, b_)
            try:
                w = stats.wilcoxon(a_, b_)
                pw = float(w.pvalue)
            except Exception:
                pw = float("nan")
            dz = diff.mean() / (diff.std(ddof=1) + 1e-12)
            lo, hi = bca_ci(diff)
            fam.append(dict(metric=metric, baseline=b, mean_SDDTR=a_.mean(), mean_base=b_.mean(),
                            mean_diff=diff.mean(), ci_low=lo, ci_high=hi, t=t, p=p,
                            p_wilcoxon=pw, cohens_dz=dz, n_seeds=len(diff)))
        if fam:
            adj = holm_adjust([r["p"] for r in fam])
            for r, pa in zip(fam, adj):
                r["p_holm"] = float(pa)
                test_rows.append(r)
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(os.path.join(OUT, "paired_tests_v8.csv"), index=False, encoding="utf-8-sig")

    # 跨环境鲁棒性表
    env_df = pd.concat(env_rows, ignore_index=True)
    env_df.to_csv(os.path.join(OUT, "robustness_v8_raw.csv"), index=False, encoding="utf-8-sig")
    rob = env_df.groupby(["policy", "env"])["reward"].mean().reset_index().pivot(
        index="policy", columns="env", values="reward")
    std = seed_sum.groupby("policy")["reward"].mean()
    rob["standard"] = std
    rob = rob[["standard", "undersupport", "shifted_ideal", "harder"]]
    rob["decay_harder"] = 1 - rob["harder"] / rob["standard"]
    rob["decay_undersupport"] = 1 - rob["undersupport"] / rob["standard"]
    rob.to_csv(os.path.join(OUT, "robustness_v8.csv"), encoding="utf-8-sig")

    meta = dict(n_seeds=N_SEEDS, n_eval=N_EVAL, runtime_s=round(time.time() - t0, 1),
                numpy=np.__version__, pandas=pd.__version__, scipy=stats.__version__ if hasattr(stats, "__version__") else "")
    with open(os.path.join(OUT, "run_v8_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("ALL DONE", meta, flush=True)


if __name__ == "__main__":
    main()
