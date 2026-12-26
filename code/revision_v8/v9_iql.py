# -*- coding: utf-8 -*-
"""O2: 离线强化学习基线（离散动作 IQL），20 种子。

行为数据由 DVM 策略 ε-贪心在标准环境中 rollout 得到（状态—动作—奖励—下一状态）。
IQL 使用奖励信号训练，不使用专家动作标签。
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
from sklearn.tree import DecisionTreeClassifier  # noqa: F401

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
FEATS = S.FULL_FEATURES
GAMMA = 0.90
TAU = 0.70
ITERS = 6
N_ROLL = 2400
EPS = 0.15


def state_features(ability, prior, interest, difficulty, stage_id, mastery,
                   fatigue, last_success, backtracks):
    return [ability, prior, interest, difficulty, stage_id, mastery, fatigue,
            last_success, backtracks,
            mastery * difficulty, ability * fatigue, prior * stage_id,
            last_success * difficulty, backtracks * mastery, interest * stage_id]


def rollout(seed, env=S.STD, n=N_ROLL):
    """用 ε-贪心 DVM 策略 rollout，记录 (s,a,r,s',done)。"""
    rng = S.make_rng(seed + 3000)
    students = S.sample_eval_students(seed + 3000, n)
    X, A, R, X2, D = [], [], [], [], []
    for st in students.itertuples(index=False):
        m = S.clip01(0.25 + 0.45 * st.prior + 0.25 * st.ability + rng.normal(0, 0.05))
        f = S.clip01(0.18 + 0.30 * (1 - st.interest) + 0.08 * st.difficulty + rng.normal(0, 0.04))
        last_success, backtracks = 1, 0
        success_count = 0
        for stage_id in range(S.STAGES):
            ed = S.eff_diff(st.difficulty, stage_id, env)
            state = dict(ability=st.ability, prior=st.prior, interest=st.interest,
                         difficulty=st.difficulty, stage_id=stage_id, mastery=m,
                         fatigue=f, last_success=last_success, backtracks=backtracks)
            x = state_features(**{k: state[k] for k in
                                  ["ability", "prior", "interest", "difficulty", "stage_id",
                                   "mastery", "fatigue", "last_success", "backtracks"]})
            # 行为策略：DVM + ε 随机
            if rng.random() < EPS:
                a = int(rng.integers(0, 4))
            else:
                a = S.oracle_action(state, env)
            desired = S.desired_action(state, env)
            match = 1.0 - abs(a - desired) / 3.0
            p = S.sigmoid(env["sp_match"] * match + env["sp_mastery"] * m +
                          env["sp_ability"] * st.ability + env["sp_interest"] * st.interest +
                          env["sp_effdiff"] * ed + env["sp_fatigue"] * f + env["sp_stage"] * stage_id)
            success = int(rng.random() < p)
            gain = (env["sg_base"] + env["sg_match"] * match + env["sg_ability"] * st.ability +
                    env["sg_interest"] * st.interest + env["sg_success"] * success +
                    env["sg_effdiff"] * ed + env["sg_fatigue"] * f)
            gain = float(np.clip(gain, env["sg_lo"], env["sg_hi"]))
            tc = max(0.8, env["st_base"] + env["st_matchbad"] * (1 - match) +
                     env["st_effdiff"] * ed + env["st_fatigue"] * f +
                     env["st_action"] * a + rng.normal(0, 0.35))
            ebt = max(0.02, env["sb_base"] + env["sb_matchbad"] * (1 - match) +
                      env["sb_effdiff"] * ed + env["sb_mastery"] * m)
            bt = int(rng.poisson(ebt))
            r = 100.0 * success + 120.0 * gain - 3.5 * tc - 10.0 * bt - 15.0 * (1 - success)
            success_count += success
            m2 = S.clip01(m + gain + 0.03 * success - 0.02 * bt - 0.02 * f)
            f2 = S.clip01(f + 0.06 + 0.05 * (1 - match) + 0.03 * ed - 0.04 * st.interest)
            x2 = state_features(st.ability, st.prior, st.interest, st.difficulty,
                                stage_id + 1, m2, f2, success, bt)
            done = 0
            if stage_id == S.STAGES - 1:
                ep_success = int((success_count >= env["succ_count"]) and (m2 >= env["mastery_thresh"]))
                r += 40.0 * ep_success
                done = 1
            X.append(x); A.append(a); R.append(r); X2.append(x2); D.append(done)
            m, f, last_success, backtracks = m2, f2, success, bt
    return (np.asarray(X), np.asarray(A), np.asarray(R), np.asarray(X2), np.asarray(D))


def expectile_obj(tau):
    def obj(preds, data):
        y = data.get_label()
        e = y - preds
        w = np.where(e >= 0, tau, 1.0 - tau)
        return -2.0 * w * e, 2.0 * w
    return obj


def fit_expectile(X, y, tau=TAU):
    ds = lgb.Dataset(X, label=y)
    params = dict(objective=expectile_obj(tau), metric="None", learning_rate=0.06,
                  num_leaves=15, min_data_in_leaf=40, feature_fraction=0.9,
                  bagging_fraction=0.9, bagging_freq=1, verbose=-1, num_threads=4)
    return lgb.train(params, ds, num_boost_round=150)


def fit_q(X, y):
    return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.06, num_leaves=15,
                             min_child_samples=30, subsample=0.9, colsample_bytree=0.9,
                             random_state=0, verbosity=-1, n_jobs=4).fit(X, y)


def train_iql(X, A, R, X2, D):
    n = len(R)
    Q = [np.zeros(n) for _ in range(4)]
    models = None
    for _ in range(ITERS):
        qsel = np.column_stack(Q)[np.arange(n), A]
        V = fit_expectile(X, qsel)
        v2 = V.predict(X2)
        target = R + GAMMA * v2 * (1.0 - D)
        models = []
        for a in range(4):
            idx = A == a
            models.append(fit_q(X[idx], target[idx]))
    return models


def iql_policy(models):
    def _p(state, rng):
        x = np.array([state[c] for c in FEATS], dtype=float).reshape(1, -1)
        return int(np.argmax([m.predict(x)[0] for m in models]))
    return _p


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
        Xtr = tr[FEATS]
        y = tr["label"]
        ens = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                 learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                 bagging_fraction=0.85, bagging_freq=5,
                                 random_state=seed, verbosity=-1).fit(Xtr, y)
        Xo, Ao, Ro, X2o, Do = rollout(seed)
        models = train_iql(Xo, Ao, Ro, X2o, Do)
        policies = {"SDDTR": S.make_model_policy(ens, FEATS),
                    "IQL": iql_policy(models)}
        ep, _ = S.evaluate_seed(seed, None, env=S.STD, n_eval=S.N_EVAL, policies=policies)
        g = ep.groupby("policy").agg(
            success=("episode_success", "mean"), reward=("total_reward", "mean"),
            backtracks=("total_backtracks", "mean"), time=("total_time", "mean"),
            mastery=("final_mastery", "mean")).reset_index()
        g["seed"] = seed
        rows.append(g)
        print(f"[seed {seed:02d}] done {time.time()-t0:.0f}s", flush=True)

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, "iql_v9.csv"), index=False, encoding="utf-8-sig")
    agg = df.groupby("policy").agg(success=("success", "mean"), reward=("reward", "mean"),
                                   backtracks=("backtracks", "mean"), time=("time", "mean"),
                                   mastery=("mastery", "mean"))
    print(agg.round(4).to_string(), flush=True)

    piv = df.pivot(index="seed", columns="policy", values="success")
    diff = piv["IQL"].values - piv["SDDTR"].values
    t, p = stats.ttest_rel(piv["IQL"].values, piv["SDDTR"].values)
    dz = float(diff.mean() / (diff.std(ddof=1) + 1e-12))
    lo, hi = bca_ci(diff)
    piv_r = df.pivot(index="seed", columns="policy", values="reward")
    dr = piv_r["IQL"].values - piv_r["SDDTR"].values
    tr_, pr = stats.ttest_rel(piv_r["IQL"].values, piv_r["SDDTR"].values)
    dzz = float(dr.mean() / (dr.std(ddof=1) + 1e-12))
    lor, hir = bca_ci(dr)
    out = dict(success_diff=float(diff.mean()), ci=[float(lo), float(hi)], p=float(p),
               dz=dz, reward_diff=float(dr.mean()), reward_ci=[float(lor), float(hir)],
               p_reward=float(pr), dz_reward=dzz, n_seeds=n_seeds)
    json.dump(out, open(os.path.join(OUT, "iql_paired_v9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(out, flush=True)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    main(a.seeds)
