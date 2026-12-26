# -*- coding: utf-8 -*-
"""O4: 用 ASSISTments 校准成功概率与掌握度更新的仿真层。

校准内容：题级成功概率的 logistic 系数、掌握度更新（Δmastery）系数、
初始状态分布（学生抽样自真实状态）；动作效应与奖励结构保持假设设定。
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import matplotlib  # noqa: F401
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(BASE, "revision_v7", "real_sequence", "real_states_test.csv")
PFEAT = ["mastery", "ability", "prior", "interest", "effdiff", "fatigue",
         "stage_id", "last_success", "bt_count"]
GFEAT = ["mastery", "ability", "prior", "interest", "effdiff", "fatigue", "stage_id", "y"]
MATCH_COEF = 2.6      # 动作效应：沿用标准环境的假设
GAIN_MATCH = 0.10
TARGET_P = 0.6765     # ASSISTments 测试状态的实际正确率
RISK_MTHR = 0.5       # 高风险状态定义（与护栏默认阈值一致）
RISK_BTHR = 2


def pol_zpd(state, rng):
    m = state["mastery"]
    if m < 0.35:
        return 0
    if m < 0.55:
        return 1
    if m < 0.75:
        return 2
    return 3


def pol_zpd_hysteresis(state, rng):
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
    if bt >= 2:
        a = max(0, a - 1)
    if ls == 0 and st >= 1:
        a = max(0, a - 1)
    if m >= 0.85 and f < 0.5 and bt == 0:
        a = min(3, a + 1)
    return int(a)


def make_zpd_q(t1, t2, t3):
    def _p(state, rng):
        m = state["mastery"]
        if m < t1:
            return 0
        if m < t2:
            return 1
        if m < t3:
            return 2
        return 3
    return _p


def make_zpd_hysteresis_q(t1, t2, t3):
    def _p(state, rng):
        m, f = state["mastery"], state["fatigue"]
        bt, ls, st = state["backtracks"], state["last_success"], state["stage_id"]
        if m < t1:
            a = 0
        elif m < t2:
            a = 1
        elif m < t3:
            a = 2
        else:
            a = 3
        if bt >= 2:
            a = max(0, a - 1)
        if ls == 0 and st >= 1:
            a = max(0, a - 1)
        if m >= 0.85 and f < 0.5 and bt == 0:
            a = min(3, a + 1)
        return int(a)
    return _p


def make_heuristic_q(t1, t2, t3, tf):
    def _p(state, rng):
        if state["last_success"] == 0 or state["mastery"] < t1:
            return 0
        if state["mastery"] < t2:
            return 1
        if state["mastery"] < t3:
            return 2
        return 3 if state["fatigue"] < tf else 2
    return _p


def load_real():
    d = pd.read_csv(REAL).sort_values(["user", "t"])
    d["bt_count"] = np.rint(d.backtracks.values * 4).astype(int)
    d["effdiff"] = np.clip(d.difficulty.values +
                           d.stage_id.map({0: 0.0, 1: .08, 2: .18, 3: .12, 4: -.02}).values, 0, 1)
    return d


def fit_calibration(d):
    lr = LogisticRegression(max_iter=3000, C=1e6).fit(d[PFEAT].values, d["y"].values)
    pcoef = dict(zip(PFEAT, lr.coef_[0].tolist()))
    pbias = float(lr.intercept_[0])
    d = d.copy()
    d["dm"] = d.groupby("user")["mastery"].shift(-1) - d.mastery
    e = d.dropna(subset=["dm"])
    Xg = np.column_stack([np.ones(len(e)), e[GFEAT].values])
    gcoef, *_ = np.linalg.lstsq(Xg, e.dm.values, rcond=None)
    g = dict(zip(["bias"] + GFEAT, gcoef.tolist()))
    return dict(pcoef=pcoef, pbias=pbias, gcoef=g)


def sample_real_states(d, seed, n):
    rng = np.random.default_rng(seed + 7000)
    idx = rng.choice(len(d), size=n, replace=True)
    return d.iloc[idx]


def simulate_cal(row, policy_fn, base_seed, cal, delta):
    rng = S.make_rng(base_seed)
    ability, prior, interest = float(row.ability), float(row.prior), float(row.interest)
    difficulty = float(row.difficulty)
    mastery, fatigue = float(row.mastery), float(row.fatigue)
    last_success = int(row.last_success)
    backtracks = int(min(row.bt_count, 4))
    total_reward = total_time = total_backtracks = success_count = 0.0
    a_counts = [0, 0, 0, 0]
    risky_n = chal = 0
    pc, gc = cal["pcoef"], cal["gcoef"]
    for stage_id in range(S.STAGES):
        ed = S.eff_diff(difficulty, stage_id, S.STD)
        state = dict(ability=ability, prior=prior, interest=interest, difficulty=difficulty,
                     stage_id=stage_id, mastery=mastery, fatigue=fatigue,
                     last_success=last_success, backtracks=backtracks,
                     mastery_diff=mastery * difficulty, ability_fatigue=ability * fatigue,
                     prior_stage=prior * stage_id, last_success_diff=last_success * difficulty,
                     backtracks_mastery=backtracks * mastery, interest_stage=interest * stage_id)
        action = int(policy_fn(state, rng))
        a_counts[action] += 1
        if mastery < RISK_MTHR and backtracks >= RISK_BTHR:
            risky_n += 1
            if action == 3:
                chal += 1
        desired = S.desired_action(state, S.STD)
        match = 1.0 - abs(action - desired) / 3.0
        lp = (cal["pbias"] + pc["mastery"] * mastery + pc["ability"] * ability +
              pc["prior"] * prior + pc["interest"] * interest + pc["effdiff"] * ed +
              pc["fatigue"] * fatigue + pc["stage_id"] * stage_id +
              pc["last_success"] * last_success + pc["bt_count"] * backtracks +
              delta + MATCH_COEF * match)
        p_success = float(S.sigmoid(lp))
        success = int(rng.random() < p_success)
        gain = (gc["bias"] + gc["mastery"] * mastery + gc["ability"] * ability +
                gc["prior"] * prior + gc["interest"] * interest + gc["effdiff"] * ed +
                gc["fatigue"] * fatigue + gc["stage_id"] * stage_id + gc["y"] * success +
                GAIN_MATCH * match)
        gain = float(np.clip(gain, -0.25, 0.25))
        tc = max(0.8, S.STD["st_base"] + S.STD["st_matchbad"] * (1 - match) +
                 S.STD["st_effdiff"] * ed + S.STD["st_fatigue"] * fatigue +
                 S.STD["st_action"] * action + rng.normal(0, 0.35))
        ebt = max(0.02, S.STD["sb_base"] + S.STD["sb_matchbad"] * (1 - match) +
                  S.STD["sb_effdiff"] * ed + S.STD["sb_mastery"] * mastery)
        bt = int(rng.poisson(ebt))
        total_reward += (100.0 * success + 120.0 * gain - 3.5 * tc - 10.0 * bt - 15.0 * (1 - success))
        total_time += tc
        total_backtracks += bt
        success_count += success
        mastery = S.clip01(mastery + gain + 0.03 * success - 0.02 * bt - 0.02 * fatigue)
        fatigue = S.clip01(fatigue + 0.06 + 0.05 * (1 - match) + 0.03 * ed - 0.04 * interest)
        last_success, backtracks = success, bt
    ep_success = int((success_count >= S.STD["succ_count"]) and (mastery >= S.STD["mastery_thresh"]))
    total_reward += 40.0 * ep_success
    return dict(episode_success=ep_success, total_reward=total_reward,
                total_time=total_time, total_backtracks=total_backtracks,
                final_mastery=mastery, mastery_gain=mastery - float(row.mastery),
                a0=a_counts[0], a1=a_counts[1], a2=a_counts[2], a3=a_counts[3],
                risky_n=risky_n, chal=chal)


def compute_delta(d, cal, seed=0, n=4000):
    """在真实抽样学生、desired 动作（match=1）下，把成功概率的边缘调到 TARGET_P。"""
    rows = sample_real_states(d, seed, n)
    lp = []
    for r in rows.itertuples(index=False):
        ed = S.clip01(r.difficulty + S.STD["stage_offsets"][0])
        lp.append(cal["pbias"] + cal["pcoef"]["mastery"] * r.mastery +
                  cal["pcoef"]["ability"] * r.ability + cal["pcoef"]["prior"] * r.prior +
                  cal["pcoef"]["interest"] * r.interest + cal["pcoef"]["effdiff"] * ed +
                  cal["pcoef"]["fatigue"] * r.fatigue +
                  cal["pcoef"]["last_success"] * r.last_success +
                  cal["pcoef"]["bt_count"] * min(r.bt_count, 4) + MATCH_COEF)
    target = np.log(TARGET_P / (1 - TARGET_P))
    return float(target - np.mean(lp))


def main(n_seeds, n_eval):
    t0 = time.time()
    d = load_real()
    cal = fit_calibration(d)
    delta = compute_delta(d, cal)
    json.dump(dict(cal=cal, delta=delta, target_p=TARGET_P),
              open(os.path.join(OUT, "calibration_v9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("delta", round(delta, 4), flush=True)

    m25, m50, m75 = [float(x) for x in np.quantile(d.mastery.values, [0.25, 0.5, 0.75])]
    fat75 = float(np.quantile(d.fatigue.values, 0.75))
    print("quantile thresholds", m25, m50, m75, fat75, flush=True)

    rows = []
    for seed in range(n_seeds):
        tr_c = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=True, strength="mild")
        tr_p = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=False)
        tr_s = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=True, strength="strong")
        models = S.fit_models(tr_c, tr_p, seed=seed, train_strong=tr_s)
        pols = S.build_policies(models, S.STD)
        pols["zpd_rule"] = pol_zpd
        pols["zpd_hysteresis"] = pol_zpd_hysteresis
        pols["zpd_q_rule"] = make_zpd_q(m25, m50, m75)
        pols["zpd_q_hysteresis"] = make_zpd_hysteresis_q(m25, m50, m75)
        pols["heuristic_q"] = make_heuristic_q(m25, m50, m75, fat75)
        students = sample_real_states(d, seed + 2000, n_eval)
        for name, fn in pols.items():
            s_acc = r_acc = bt_acc = tm_acc = 0.0
            a_acc = [0, 0, 0, 0]
            risky_acc = chal_acc = 0
            for j, st in enumerate(students.itertuples(index=False)):
                out = simulate_cal(st, fn, seed * 100000 + j * 13, cal, delta)
                s_acc += out["episode_success"]
                r_acc += out["total_reward"]
                bt_acc += out["total_backtracks"]
                tm_acc += out["total_time"]
                for k in range(4):
                    a_acc[k] += out["a%d" % k]
                risky_acc += out["risky_n"]
                chal_acc += out["chal"]
            rows.append(dict(seed=seed, policy=name, success=s_acc / n_eval,
                             reward=r_acc / n_eval, backtracks=bt_acc / n_eval,
                             time=tm_acc / n_eval,
                             share0=a_acc[0] / (5 * n_eval), share1=a_acc[1] / (5 * n_eval),
                             share2=a_acc[2] / (5 * n_eval), share3=a_acc[3] / (5 * n_eval),
                             risky_n=risky_acc, chal=chal_acc,
                             chal_rate=chal_acc / risky_acc if risky_acc else 0.0))
        print(f"[seed {seed:02d}] {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "calibrated_v9.csv"), index=False, encoding="utf-8-sig")
    agg = df.groupby("policy").agg(success=("success", "mean"), reward=("reward", "mean"),
                                   backtracks=("backtracks", "mean"), time=("time", "mean"),
                                   share0=("share0", "mean"), share1=("share1", "mean"),
                                   share2=("share2", "mean"), share3=("share3", "mean"),
                                   risky_n=("risky_n", "mean"), chal=("chal", "mean"),
                                   chal_rate=("chal_rate", "mean")).reset_index()

    # 与标准环境的排序一致性
    std = pd.read_csv(os.path.join(OUT, "final_summary_v8.csv"))
    std_r = std[std.metric == "reward"].set_index("policy")["mean"]
    common = [p for p in agg.policy if p in std_r.index]
    rho_r, p_r = spearmanr([agg.set_index("policy").loc[p, "reward"] for p in common],
                           [std_r[p] for p in common])
    std_s = std[std.metric == "success"].set_index("policy")["mean"]
    rho_s, p_s = spearmanr([agg.set_index("policy").loc[p, "success"] for p in common],
                           [std_s[p] for p in common])
    agg = agg.sort_values("reward", ascending=False)
    agg.to_csv(os.path.join(OUT, "calibrated_summary_v9.csv"), index=False, encoding="utf-8-sig")
    meta = dict(n_seeds=n_seeds, n_eval=n_eval, delta=delta,
                m25=m25, m50=m50, m75=m75, fat75=fat75,
                spearman_reward=float(rho_r), p_reward=float(p_r),
                spearman_success=float(rho_s), p_success=float(p_s),
                runtime_s=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(OUT, "calibrated_meta_v9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(agg.round(4).to_string(index=False), flush=True)
    print(meta, flush=True)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=1000)
    a = ap.parse_args()
    main(a.seeds, a.n_eval)
