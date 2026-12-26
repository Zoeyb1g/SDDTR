# -*- coding: utf-8 -*-
"""按《三条修改方案（除教师审核外）》补做三组实验。

mode=second  三阶段数学建模任务（probit 成功、乘性掌握度、负二项回退）深度 2—7
mode=scan    动作效应扫描（匹配系数 0/0.5/1.0/2.6/4.0）+ 标签打乱负对照
mode=hetero  异结构环境（probit / 乘性 / 负二项 单开关）稳健性

所有脚本只读 sddtr_revision_experiments 的环境与模型，不改动原文件。
"""
import os
import sys
import json
import math
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402
import run_v8 as R8  # noqa: E402  提供 pol_zpd_hysteresis 强规则基线

OUT = os.path.dirname(os.path.abspath(__file__))
FEATS = S.FULL_FEATURES
N_TRAIN = 12000
N_EVAL = 2000
SEEDS = 20

# 第二任务：三阶段数学建模（审题—建模—求解）
SECOND_STAGES = 3
SECOND_OFFSETS = (0.00, 0.10, 0.04)
SECOND_SUCC_COUNT = 2
SECOND_MASTERY_THRESH = 0.60   # pilot 标定：整合模型成功率≈0.89，接近原任务 0.92 且留出区分空间

ENV_SECOND = dict(S.STD)
ENV_SECOND.update(stage_offsets=SECOND_OFFSETS, succ_count=SECOND_SUCC_COUNT,
                  mastery_thresh=SECOND_MASTERY_THRESH)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def state_with_inter(ability, prior, interest, difficulty, stage_id, mastery,
                     fatigue, last_success, backtracks):
    return dict(ability=ability, prior=prior, interest=interest, difficulty=difficulty,
                stage_id=stage_id, mastery=mastery, fatigue=fatigue,
                last_success=last_success, backtracks=backtracks,
                mastery_diff=mastery * difficulty,
                ability_fatigue=ability * fatigue,
                prior_stage=prior * stage_id,
                last_success_diff=last_success * difficulty,
                backtracks_mastery=backtracks * mastery,
                interest_stage=interest * stage_id)


def nb_draw(rng, mu, r=2.0):
    mu = max(0.02, float(mu))
    p = r / (r + mu)
    return int(rng.negative_binomial(r, p))


def sample_training_states_struct(seed, n, env, stages, bt_mode="nb"):
    """结构变体上的训练状态；标签仍由 DVM（信念系数）生成，保守修正+12% 噪声。"""
    rng = S.make_rng(seed)
    rows = []
    for _ in range(n):
        ability = S.clip01(rng.beta(2.2, 2.0))
        prior = S.clip01(0.55 * ability + rng.normal(0, 0.18))
        interest = S.clip01(rng.beta(2.5, 2.2))
        difficulty = S.clip01(rng.choice([0.25, 0.45, 0.65, 0.85], p=[.20, .35, .30, .15]) +
                              rng.normal(0, 0.03))
        stage_id = int(rng.integers(0, stages))
        mastery = S.clip01(0.25 + 0.55 * prior + 0.20 * ability + rng.normal(0, 0.08))
        fatigue = S.clip01(0.18 + 0.25 * (1 - interest) + 0.15 * difficulty + rng.normal(0, 0.06))
        last_success = int(rng.random() < np.clip(0.45 + 0.25 * mastery - 0.10 * difficulty,
                                                  0.05, 0.95))
        mu_bt = max(0.05, 0.40 + 0.90 * difficulty - 0.50 * mastery)
        backtracks = nb_draw(rng, mu_bt) if bt_mode == "nb" else int(rng.poisson(mu_bt))
        state = state_with_inter(ability, prior, interest, difficulty, stage_id,
                                 mastery, fatigue, last_success, backtracks)
        label = S.oracle_action(state, env)
        if label == 3 and backtracks > 1:
            label = 2
        elif label == 2 and backtracks > 2:
            label = 1
        noisy = int(np.clip(label + rng.integers(-1, 2) if rng.random() < 0.12 else label, 0, 3))
        state["label"] = noisy
        rows.append(state)
    return pd.DataFrame(rows)


def simulate_struct(student, policy_fn, base_seed, env, stages,
                    success_mode="logit", mastery_mode="additive", bt_mode="poisson"):
    rng = S.make_rng(base_seed)
    mastery = S.clip01(0.25 + 0.45 * student["prior"] + 0.25 * student["ability"] +
                       rng.normal(0, 0.05))
    fatigue = S.clip01(0.18 + 0.30 * (1 - student["interest"]) +
                       0.08 * student["difficulty"] + rng.normal(0, 0.04))
    last_success, backtracks = 1, 0
    total_reward = total_time = 0.0
    total_backtracks = success_count = 0
    initial_mastery = mastery

    for stage_id in range(stages):
        ed = S.eff_diff(student["difficulty"], stage_id, env)
        state = state_with_inter(student["ability"], student["prior"], student["interest"],
                                 student["difficulty"], stage_id, mastery, fatigue,
                                 last_success, backtracks)
        action = int(policy_fn(state, rng))
        desired = S.desired_action(state, env)
        match = 1.0 - abs(action - desired) / 3.0

        z = (env["sp_match"] * match + env["sp_mastery"] * mastery +
             env["sp_ability"] * student["ability"] + env["sp_interest"] * student["interest"] +
             env["sp_effdiff"] * ed + env["sp_fatigue"] * fatigue + env["sp_stage"] * stage_id)
        p_success = S.sigmoid(z) if success_mode == "logit" else norm_cdf(z)
        success = int(rng.random() < p_success)

        gain = (env["sg_base"] + env["sg_match"] * match + env["sg_ability"] * student["ability"] +
                env["sg_interest"] * student["interest"] + env["sg_success"] * success +
                env["sg_effdiff"] * ed + env["sg_fatigue"] * fatigue)
        gain = float(np.clip(gain, env["sg_lo"], env["sg_hi"]))

        time_cost = max(0.8, env["st_base"] + env["st_matchbad"] * (1 - match) +
                        env["st_effdiff"] * ed + env["st_fatigue"] * fatigue +
                        env["st_action"] * action + rng.normal(0, 0.35))

        exp_bt = max(0.02, env["sb_base"] + env["sb_matchbad"] * (1 - match) +
                     env["sb_effdiff"] * ed + env["sb_mastery"] * mastery)
        if bt_mode == "nb":
            bt = nb_draw(rng, exp_bt)
        else:
            bt = int(rng.poisson(exp_bt))

        stage_reward = (100.0 * success + 120.0 * gain - 3.5 * time_cost -
                        10.0 * bt - 15.0 * (1 - success))
        total_reward += stage_reward
        total_time += time_cost
        total_backtracks += bt
        success_count += success

        if mastery_mode == "multiplicative":
            mastery = S.clip01(mastery + gain * (1.0 - mastery))
        else:
            mastery = S.clip01(mastery + gain + 0.03 * success - 0.02 * bt - 0.02 * fatigue)
        fatigue = S.clip01(fatigue + 0.06 + 0.05 * (1 - match) + 0.03 * ed -
                           0.04 * student["interest"])
        last_success, backtracks = success, bt

    episode_success = int((success_count >= env["succ_count"]) and
                          (mastery >= env["mastery_thresh"]))
    total_reward += 40.0 * episode_success
    return dict(episode_success=episode_success, total_reward=total_reward,
                total_time=total_time, total_backtracks=total_backtracks,
                initial_mastery=initial_mastery, final_mastery=mastery,
                mastery_gain=mastery - initial_mastery)


def evaluate_struct(seed, policies, env, stages, n_eval=N_EVAL,
                    success_mode="logit", mastery_mode="additive", bt_mode="poisson"):
    students = S.sample_eval_students(seed + 1000, n_eval)
    rows = []
    for st in students.itertuples(index=False):
        sd = dict(student_id=int(st.student_id), ability=float(st.ability),
                  prior=float(st.prior), interest=float(st.interest),
                  difficulty=float(st.difficulty))
        for name, fn in policies.items():
            summ = simulate_struct(sd, fn, seed * 100000 + sd["student_id"] * 13,
                                   env, stages, success_mode, mastery_mode, bt_mode)
            summ.update(seed=seed, policy=name)
            rows.append(summ)
    return pd.DataFrame(rows)


def leaf_depths(tree):
    depths = [0]
    stack = [(0, 0)]
    while stack:
        node, d = stack.pop()
        left, right = tree.children_left[node], tree.children_right[node]
        if left == -1 and right == -1:
            depths.append(d)
        else:
            stack.append((left, d + 1))
            stack.append((right, d + 1))
    return np.array(depths[1:], dtype=float)


def fit_ensemble(tr, seed):
    return lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                              learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                              bagging_fraction=0.85, bagging_freq=5,
                              random_state=seed, verbosity=-1).fit(tr[FEATS], tr["label"])


def distill_tree(ens, tr, depth, seed):
    pseudo = ens.predict(tr[FEATS])
    dt = DecisionTreeClassifier(max_depth=depth, class_weight="balanced",
                                random_state=seed).fit(tr[FEATS], pseudo)
    fid = float((dt.predict(tr[FEATS]) == pseudo).mean())
    return dt, fid, int(dt.get_n_leaves()), float(leaf_depths(dt.tree_).mean())


# ------------------------------------------------------------------
# mode=second
# ------------------------------------------------------------------
def run_second(n_seeds=SEEDS, n_eval=N_EVAL, thresholds=(0.62,)):
    rows, ens_rows = [], []
    for seed in range(n_seeds):
        tr = sample_training_states_struct(100 + seed, N_TRAIN, ENV_SECOND,
                                           SECOND_STAGES, bt_mode="nb")
        ens = fit_ensemble(tr, seed)
        pols = {"ensemble": S.make_model_policy(ens, FEATS)}
        meta = {}
        for depth in range(2, 8):
            dt, fid, leaves, mlen = distill_tree(ens, tr, depth, seed)
            pols[f"d{depth}"] = S.make_model_policy(dt, FEATS)
            meta[depth] = dict(fidelity=fid, leaves=leaves, mean_rule_len=mlen)
        ep = evaluate_struct(seed, pols, ENV_SECOND, SECOND_STAGES, n_eval,
                             success_mode="probit", mastery_mode="multiplicative",
                             bt_mode="nb")
        g = ep.groupby("policy").agg(success=("episode_success", "mean"),
                                     reward=("total_reward", "mean"),
                                     backtracks=("total_backtracks", "mean")).reset_index()
        g["seed"] = seed
        ens_rows.append(g)
        for r in g.itertuples(index=False):
            if r.policy == "ensemble":
                continue
            depth = int(r.policy[1:])
            rows.append(dict(seed=seed, depth=depth, success=r.success, reward=r.reward,
                             backtracks=r.backtracks, **meta[depth]))
        print(f"[second seed {seed:02d}] done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "second_task_raw.csv"), index=False, encoding="utf-8-sig")
    ens = pd.concat(ens_rows, ignore_index=True)
    ens.to_csv(os.path.join(OUT, "second_task_ensemble.csv"), index=False, encoding="utf-8-sig")
    base_s = float(ens[ens.policy == "ensemble"].success.mean())
    base_r = float(ens[ens.policy == "ensemble"].reward.mean())
    summ = df.groupby("depth").agg(
        success=("success", "mean"), success_sd=("success", "std"),
        reward=("reward", "mean"), backtracks=("backtracks", "mean"),
        leaves=("leaves", "mean"), mean_rule_len=("mean_rule_len", "mean"),
        fidelity=("fidelity", "mean"), fidelity_sd=("fidelity", "std")).reset_index()
    summ["succ_loss_pp"] = (base_s - summ.success) * 100
    summ["reward_loss_pct"] = (base_r - summ.reward) / base_r * 100
    summ.to_csv(os.path.join(OUT, "second_task_summary.csv"), index=False, encoding="utf-8-sig")
    meta = dict(n_seeds=n_seeds, n_eval=n_eval, stages=SECOND_STAGES,
                offsets=list(SECOND_OFFSETS), succ_count=SECOND_SUCC_COUNT,
                mastery_thresh=SECOND_MASTERY_THRESH,
                ensemble_success=base_s, ensemble_reward=base_r,
                success_mode="probit", mastery_mode="multiplicative", bt_mode="nb")
    json.dump(meta, open(os.path.join(OUT, "second_task_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(summ.round(4).to_string(index=False), flush=True)
    print("META", meta, flush=True)


# ------------------------------------------------------------------
# mode=scan
# ------------------------------------------------------------------
def scan_env(coef):
    alpha = coef / S.STD["sp_match"]
    e = dict(S.STD)
    e.update(sp_match=S.STD["sp_match"] * alpha,
             sg_match=S.STD["sg_match"] * alpha,
             st_matchbad=S.STD["st_matchbad"] * alpha,
             sb_matchbad=S.STD["sb_matchbad"] * alpha,
             st_action=S.STD["st_action"] * alpha)
    return e


def run_scan(n_seeds=SEEDS, n_eval=1000,
             coefs=(0.0, 0.5, 1.0, 2.6, 4.0)):
    import v9_iql as I  # 复用离线 IQL 的 rollout 与训练

    rows = []
    for seed in range(n_seeds):
        tr = S.sample_training_states(seed=100 + seed, env=S.STD,
                                      conservative=True, strength="mild")
        ens = fit_ensemble(tr, seed)
        mlp_scaler = __import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler()
        Xs = mlp_scaler.fit_transform(tr[FEATS])
        from sklearn.neural_network import MLPClassifier
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=seed,
                            early_stopping=True, n_iter_no_change=20).fit(Xs, tr["label"])
        # 标签打乱负对照
        rng = S.make_rng(seed + 777)
        y_shuf = rng.permutation(tr["label"].values)
        shuf = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                  learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                  bagging_fraction=0.85, bagging_freq=5,
                                  random_state=seed, verbosity=-1).fit(tr[FEATS], y_shuf)
        # 离线 IQL（标准环境训练，跨系数迁移）
        Xo, Ao, Ro, X2o, Do = I.rollout(seed)
        iql_models = I.train_iql(Xo, Ao, Ro, X2o, Do)

        base_pols = {
            "SDDTR": S.make_model_policy(ens, FEATS),
            "rule": R8.pol_zpd_hysteresis,
            "DVM": S.make_oracle_policy(S.STD),
            "MLP": S.make_model_policy(mlp, FEATS, mlp_scaler),
            "IQL": I.iql_policy(iql_models),
            "shuffled": S.make_model_policy(shuf, FEATS),
        }
        for coef in coefs:
            env = scan_env(coef)
            ep, _ = S.evaluate_seed(seed, None, env=env, n_eval=n_eval, policies=base_pols)
            g = ep.groupby("policy").agg(success=("episode_success", "mean"),
                                         reward=("total_reward", "mean")).reset_index()
            g["seed"] = seed
            g["coef"] = coef
            rows.append(g)
        print(f"[scan seed {seed:02d}] done", flush=True)

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, "action_scan_raw.csv"), index=False, encoding="utf-8-sig")
    agg = df.groupby(["coef", "policy"]).agg(
        success=("success", "mean"), success_sd=("success", "std"),
        reward=("reward", "mean"), reward_sd=("reward", "std")).reset_index()
    agg.to_csv(os.path.join(OUT, "action_scan_summary.csv"), index=False, encoding="utf-8-sig")

    # Δ 与配对检验（SDDTR − 最强规则）
    out = []
    for coef in coefs:
        sub = df[df.coef == coef]
        piv_s = sub.pivot(index="seed", columns="policy", values="success")
        piv_r = sub.pivot(index="seed", columns="policy", values="reward")
        ds = piv_s["SDDTR"] - piv_s["rule"]
        dr = piv_r["SDDTR"] - piv_r["rule"]
        t_s, p_s = stats.ttest_rel(piv_s["SDDTR"], piv_s["rule"])
        t_r, p_r = stats.ttest_rel(piv_r["SDDTR"], piv_r["rule"])
        means = agg[agg.coef == coef].set_index("policy")
        out.append(dict(
            coef=coef,
            sddtr_success=float(means.loc["SDDTR", "success"]),
            sddtr_reward=float(means.loc["SDDTR", "reward"]),
            rule_success=float(means.loc["rule", "success"]),
            rule_reward=float(means.loc["rule", "reward"]),
            delta_success_pp=float(ds.mean() * 100),
            delta_reward=float(dr.mean()),
            p_success=float(p_s), p_reward=float(p_r),
            mlp_success=float(means.loc["MLP", "success"]),
            mlp_reward=float(means.loc["MLP", "reward"]),
            dvm_success=float(means.loc["DVM", "success"]),
            dvm_reward=float(means.loc["DVM", "reward"]),
            iql_success=float(means.loc["IQL", "success"]),
            iql_reward=float(means.loc["IQL", "reward"]),
            shuffled_success=float(means.loc["shuffled", "success"]),
            shuffled_reward=float(means.loc["shuffled", "reward"]),
        ))
    json.dump(out, open(os.path.join(OUT, "action_scan_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)


# ------------------------------------------------------------------
# mode=hetero
# ------------------------------------------------------------------
def run_hetero(n_seeds=SEEDS, n_eval=1000):
    variants = [("probit", dict(success_mode="probit")),
                ("multiplicative", dict(mastery_mode="multiplicative")),
                ("neg_binomial", dict(bt_mode="nb"))]
    rows = []
    for seed in range(n_seeds):
        tr = S.sample_training_states(seed=100 + seed, env=S.STD,
                                      conservative=True, strength="mild")
        tr_p = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=False)
        models = S.fit_models(tr, tr_p, seed=seed)
        pols = {
            "SDDTR": S.make_model_policy(models["full_tree"], FEATS),
            "rule": R8.pol_zpd_hysteresis,
            "fixed": S.pol_fixed,
            "heuristic": S.pol_heuristic,
            "MLP": S.make_model_policy(models["mlp_blackbox"], FEATS, models["_scaler"]),
            "DVM": S.make_oracle_policy(S.STD),
            "no_conservative": S.make_model_policy(models["no_conservative"], FEATS),
            "distilled": S.make_model_policy(models["distilled_dt5"], FEATS),
        }
        envs = [("standard", S.STD, dict())] + [(n, S.STD, kw) for n, kw in variants]
        for name, env, kw in envs:
            ep = evaluate_struct(seed, pols, env, 5, n_eval, **kw)
            g = ep.groupby("policy").agg(success=("episode_success", "mean"),
                                         reward=("total_reward", "mean")).reset_index()
            g["seed"] = seed
            g["env"] = name
            rows.append(g)
        print(f"[hetero seed {seed:02d}] done", flush=True)

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, "hetero_raw.csv"), index=False, encoding="utf-8-sig")
    agg = df.groupby(["env", "policy"]).agg(success=("success", "mean"),
                                            reward=("reward", "mean")).reset_index()
    agg.to_csv(os.path.join(OUT, "hetero_summary.csv"), index=False, encoding="utf-8-sig")

    std = df[df.env == "standard"].pivot(index="seed", columns="policy", values="reward")
    out = []
    for name, _ in variants:
        sub = df[df.env == name].pivot(index="seed", columns="policy", values="reward")
        rhos = [stats.spearmanr(std.loc[s], sub.loc[s]).statistic for s in std.index]
        d = sub["SDDTR"] - sub["rule"]
        t, p = stats.ttest_rel(sub["SDDTR"], sub["rule"])
        out.append(dict(env=name, spearman_rank_mean=float(np.mean(rhos)),
                        spearman_rank_min=float(np.min(rhos)),
                        sddtr_reward=float(sub["SDDTR"].mean()),
                        rule_reward=float(sub["rule"].mean()),
                        delta_reward=float(d.mean()), p_reward=float(p),
                        sddtr_success=float(df[(df.env == name) & (df.policy == "SDDTR")]
                                            .success.mean())))
    json.dump(out, open(os.path.join(OUT, "hetero_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pilot", "second", "scan", "hetero"])
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--n-eval", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "pilot":
        # 标定第二任务 episode 成功阈值：只跑 2 个种子、看整合模型成功率
        for thr in (0.55, 0.58, 0.60, 0.62, 0.65, 0.68):
            env = dict(ENV_SECOND); env["mastery_thresh"] = thr
            succ = []
            for seed in range(2):
                tr = sample_training_states_struct(100 + seed, 4000, env, 3, bt_mode="nb")
                ens = fit_ensemble(tr, seed)
                ep = evaluate_struct(seed, {"ensemble": S.make_model_policy(ens, FEATS)},
                                     env, 3, 500, "probit", "multiplicative", "nb")
                succ.append(float(ep.episode_success.mean()))
            print(f"thr={thr:.2f} ensemble_success={np.mean(succ):.3f} {succ}", flush=True)
    elif a.mode == "second":
        run_second(a.seeds, a.n_eval or N_EVAL)
    elif a.mode == "scan":
        run_scan(a.seeds, a.n_eval or 1000)
    elif a.mode == "hetero":
        run_hetero(a.seeds, a.n_eval or 1000)
    print(f"DONE {a.mode} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
