# -*- coding: utf-8 -*-
"""O5: 安全约束的剂量—反应。

A. 真实状态上 12 组（掌握度阈值 × 回退阈值）风险计数与 Clopper–Pearson 区间；
B. 仿真中护栏的收益代价与风险降低；
C. 标签噪声 0/5/10/20% 下的稳健性。
"""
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
from scipy.stats import beta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "figures")
REAL = os.path.join(BASE, "revision_v7", "real_sequence", "real_states_test.csv")
MTHR = [0.4, 0.5, 0.6]
BTHR = [0, 1, 2, 3]
FONT = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


def cp_ci(k, n, alpha=0.05):
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def train_sim_policy(conservative=True, seed=0, noise_rate=0.12, n=12000):
    rng = S.make_rng(100 + seed)
    rows = []
    for _ in range(n):
        ability = S.clip01(rng.beta(2.2, 2.0))
        prior = S.clip01(0.55 * ability + rng.normal(0, 0.18))
        interest = S.clip01(rng.beta(2.5, 2.2))
        difficulty = S.clip01(rng.choice([0.25, 0.45, 0.65, 0.85], p=[.20, .35, .30, .15]) +
                              rng.normal(0, 0.03))
        stage_id = int(rng.integers(0, S.STAGES))
        mastery = S.clip01(0.25 + 0.55 * prior + 0.20 * ability + rng.normal(0, 0.08))
        fatigue = S.clip01(0.18 + 0.25 * (1 - interest) + 0.15 * difficulty + rng.normal(0, 0.06))
        last_success = int(rng.random() < np.clip(0.45 + 0.25 * mastery - 0.10 * difficulty, 0.05, 0.95))
        backtracks = int(rng.poisson(max(0.05, 0.40 + 0.90 * difficulty - 0.50 * mastery)))
        state = dict(ability=ability, prior=prior, interest=interest, difficulty=difficulty,
                     stage_id=stage_id, mastery=mastery, fatigue=fatigue,
                     last_success=last_success, backtracks=backtracks)
        label = S.oracle_action(state, S.STD)
        if conservative:
            if label == 3 and backtracks > 1:
                label = 2
            elif label == 2 and backtracks > 2:
                label = 1
        if rng.random() < noise_rate:
            label = int(np.clip(label + rng.integers(-1, 2), 0, 3))
        state["label"] = label
        rows.append(state)
    tr = S.add_inter(pd.DataFrame(rows))
    m = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                           learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                           bagging_fraction=0.85, bagging_freq=5,
                           random_state=seed, verbosity=-1)
    return m.fit(tr[S.FULL_FEATURES], tr["label"])


def simulate_guard(student, policy_fn, base_seed, env, mthr, bthr, guard=True):
    rng = S.make_rng(base_seed)
    mastery = S.clip01(0.25 + 0.45 * student["prior"] + 0.25 * student["ability"] + rng.normal(0, 0.05))
    fatigue = S.clip01(0.18 + 0.30 * (1 - student["interest"]) + 0.08 * student["difficulty"] + rng.normal(0, 0.04))
    last_success, backtracks = 1, 0
    total_reward = success_count = 0
    risky_n = chal_raw = chal_guard = decisions = mods = 0
    for stage_id in range(S.STAGES):
        ed = S.eff_diff(student["difficulty"], stage_id, env)
        state = dict(ability=student["ability"], prior=student["prior"], interest=student["interest"],
                     difficulty=student["difficulty"], stage_id=stage_id, mastery=mastery,
                     fatigue=fatigue, last_success=last_success, backtracks=backtracks,
                     mastery_diff=mastery * student["difficulty"],
                     ability_fatigue=student["ability"] * fatigue,
                     prior_stage=student["prior"] * stage_id,
                     last_success_diff=last_success * student["difficulty"],
                     backtracks_mastery=backtracks * mastery,
                     interest_stage=student["interest"] * stage_id)
        a_raw = int(policy_fn(state, rng))
        risky = (mastery < mthr) and (backtracks >= bthr)
        decisions += 1
        if risky:
            risky_n += 1
            if a_raw == 3:
                chal_raw += 1
        a = a_raw
        if guard and risky:
            if a == 3:
                a = 2
            if a == 2 and backtracks >= bthr + 1:
                a = 1
        mods += int(a != a_raw)
        if risky and a == 3:
            chal_guard += 1
        desired = S.desired_action(state, env)
        match = 1.0 - abs(a - desired) / 3.0
        p = S.sigmoid(env["sp_match"] * match + env["sp_mastery"] * mastery +
                      env["sp_ability"] * student["ability"] + env["sp_interest"] * student["interest"] +
                      env["sp_effdiff"] * ed + env["sp_fatigue"] * fatigue + env["sp_stage"] * stage_id)
        success = int(rng.random() < p)
        gain = (env["sg_base"] + env["sg_match"] * match + env["sg_ability"] * student["ability"] +
                env["sg_interest"] * student["interest"] + env["sg_success"] * success +
                env["sg_effdiff"] * ed + env["sg_fatigue"] * fatigue)
        gain = float(np.clip(gain, env["sg_lo"], env["sg_hi"]))
        tc = max(0.8, env["st_base"] + env["st_matchbad"] * (1 - match) +
                 env["st_effdiff"] * ed + env["st_fatigue"] * fatigue +
                 env["st_action"] * a + rng.normal(0, 0.35))
        ebt = max(0.02, env["sb_base"] + env["sb_matchbad"] * (1 - match) +
                  env["sb_effdiff"] * ed + env["sb_mastery"] * mastery)
        bt = int(rng.poisson(ebt))
        total_reward += (100.0 * success + 120.0 * gain - 3.5 * tc - 10.0 * bt - 15.0 * (1 - success))
        success_count += success
        mastery = S.clip01(mastery + gain + 0.03 * success - 0.02 * bt - 0.02 * fatigue)
        fatigue = S.clip01(fatigue + 0.06 + 0.05 * (1 - match) + 0.03 * ed - 0.04 * student["interest"])
        last_success, backtracks = success, bt
    ep_success = int((success_count >= env["succ_count"]) and (mastery >= env["mastery_thresh"]))
    total_reward += 40.0 * ep_success
    return dict(episode_success=ep_success, total_reward=total_reward, risky_n=risky_n,
                chal_raw=chal_raw, chal_guard=chal_guard, decisions=decisions, mods=mods)


def sim_scan(n_seeds, n_eval):
    t0 = time.time()
    rows = []
    for seed in range(n_seeds):
        m_cons = train_sim_policy(True, seed)
        m_plain = train_sim_policy(False, seed)
        students = S.sample_eval_students(seed + 1000, n_eval)
        pol_cons = S.make_model_policy(m_cons, S.FULL_FEATURES)
        pol_plain = S.make_model_policy(m_plain, S.FULL_FEATURES)
        for mthr in MTHR:
            for bthr in BTHR:
                for pname, fn in (("SDDTR", pol_cons), ("no_conservative", pol_plain)):
                    for guard in (False, True):
                        acc = dict(succ=0.0, reward=0.0, risky=0, chal_raw=0, chal_guard=0, dec=0, mods=0)
                        for st in students.itertuples(index=False):
                            sd = dict(ability=float(st.ability), prior=float(st.prior),
                                      interest=float(st.interest), difficulty=float(st.difficulty))
                            r = simulate_guard(sd, fn, seed * 100000 + int(st.student_id) * 13,
                                               S.STD, mthr, bthr, guard)
                            acc["succ"] += r["episode_success"]
                            acc["reward"] += r["total_reward"]
                            acc["risky"] += r["risky_n"]
                            acc["chal_raw"] += r["chal_raw"]
                            acc["chal_guard"] += r["chal_guard"]
                            acc["dec"] += r["decisions"]
                            acc["mods"] += r["mods"]
                        rows.append(dict(seed=seed, policy=pname, mthr=mthr, bthr=bthr,
                                         guard=guard, n=n_eval,
                                         success=acc["succ"] / n_eval, reward=acc["reward"] / n_eval,
                                         risky_n=acc["risky"], chal_raw=acc["chal_raw"],
                                         chal_guard=acc["chal_guard"], decisions=acc["dec"],
                                         mods=acc["mods"]))
        print(f"[noise0 seed {seed:02d}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "guardrail_scan_sim.csv"), index=False, encoding="utf-8-sig")
    return df


def real_scan():
    from sklearn.linear_model import LogisticRegression  # noqa: F401
    import lightgbm as lgb2
    tr = S.sample_training_states(seed=100, env=S.STD, conservative=True, strength="mild")
    m_cons = lgb2.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                 learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                 bagging_fraction=0.85, bagging_freq=5,
                                 random_state=0, verbosity=-1).fit(tr[S.BASE_FEATURES], tr["label"])
    tr2 = S.sample_training_states(seed=100, env=S.STD, conservative=False)
    m_plain = lgb2.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                                  learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                  bagging_fraction=0.85, bagging_freq=5,
                                  random_state=0, verbosity=-1).fit(tr2[S.BASE_FEATURES], tr2["label"])
    d = pd.read_csv(REAL)
    d["bt_count"] = np.rint(d["backtracks"].values * 4).astype(int)
    rows = []
    for mname, m in (("SDDTR", m_cons), ("no_conservative", m_plain)):
        act = m.predict(d[S.BASE_FEATURES].values).astype(int)
        for mthr in MTHR:
            for bthr in BTHR:
                risky = (d.mastery.values < mthr) & (d.bt_count.values >= bthr)
                n = int(risky.sum())
                before = int(((act == 3) & risky).sum())
                a = act.copy()
                a[risky & (a == 3)] = 2
                a[risky & (a == 2) & (d.bt_count.values >= bthr + 1)] = 1
                after = int(((a == 3) & risky).sum())
                lo_b, hi_b = cp_ci(before, n)
                lo_a, hi_a = cp_ci(after, n)
                rows.append(dict(policy=mname, mthr=mthr, bthr=bthr, risky_n=n,
                                 chal_before=before, rate_before=before / n if n else 0.0,
                                 ba_lo=lo_b, ba_hi=hi_b,
                                 chal_after=after, rate_after=after / n if n else 0.0,
                                 aa_lo=lo_a, aa_hi=hi_a))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "guardrail_scan_real.csv"), index=False, encoding="utf-8-sig")
    return df


def noise_scan(n_seeds, n_eval, levels=(0.0, 0.05, 0.10, 0.20)):
    t0 = time.time()
    rows = []
    for level in levels:
        for seed in range(n_seeds):
            m = train_sim_policy(True, seed, noise_rate=level)
            students = S.sample_eval_students(seed + 1000, n_eval)
            pol = S.make_model_policy(m, S.FULL_FEATURES)
            for guard in (False, True):
                acc = dict(succ=0.0, reward=0.0, risky=0, chal_raw=0, chal_guard=0, dec=0, mods=0)
                for st in students.itertuples(index=False):
                    sd = dict(ability=float(st.ability), prior=float(st.prior),
                              interest=float(st.interest), difficulty=float(st.difficulty))
                    r = simulate_guard(sd, pol, seed * 100000 + int(st.student_id) * 13,
                                       S.STD, 0.5, 2, guard)
                    acc["succ"] += r["episode_success"]
                    acc["reward"] += r["total_reward"]
                    acc["risky"] += r["risky_n"]
                    acc["chal_raw"] += r["chal_raw"]
                    acc["chal_guard"] += r["chal_guard"]
                    acc["dec"] += r["decisions"]
                rows.append(dict(noise=level, seed=seed, guard=guard, n=n_eval,
                                 success=acc["succ"] / n_eval, reward=acc["reward"] / n_eval,
                                 risky_n=acc["risky"], chal_raw=acc["chal_raw"],
                                 chal_guard=acc["chal_guard"], decisions=acc["dec"],
                                 mods=acc["mods"]))
            print(f"[noise {level:.2f} seed {seed:02d}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "noise_scan_v9.csv"), index=False, encoding="utf-8-sig")
    return df


def summarize():
    out = {}
    rp = os.path.join(OUT, "guardrail_scan_real.csv")
    if os.path.exists(rp):
        d = pd.read_csv(rp)
        out["real"] = d.to_dict(orient="records")
    sp = os.path.join(OUT, "guardrail_scan_sim.csv")
    if os.path.exists(sp):
        d = pd.read_csv(sp)
        g = d[d.guard].copy()
        g["fire_rate"] = g["mods"] / g["decisions"]
        g["risk_rate"] = g["chal_guard"] / g["risky_n"].replace(0, np.nan)
        ng = d[~d.guard].copy()
        ng["risk_rate"] = ng["chal_raw"] / ng["risky_n"].replace(0, np.nan)
        key = ["policy", "mthr", "bthr"]
        m = g.groupby(key).agg(success_g=("success", "mean"), reward_g=("reward", "mean"),
                               fire_rate=("fire_rate", "mean"), risk_g=("risk_rate", "mean"),
                               risky_n=("risky_n", "mean")).reset_index()
        n = ng.groupby(key).agg(success_ng=("success", "mean"), reward_ng=("reward", "mean"),
                                risk_ng=("risk_rate", "mean")).reset_index()
        m = m.merge(n, on=key)
        m["d_success"] = m.success_g - m.success_ng
        m["d_reward"] = m.reward_g - m.reward_ng
        out["sim"] = m.to_dict(orient="records")
    npth = os.path.join(OUT, "noise_scan_v9.csv")
    if os.path.exists(npth):
        d = pd.read_csv(npth)
        rows = []
        for level, sub in d.groupby("noise"):
            ng = sub[~sub.guard]
            gd = sub[sub.guard]
            rows.append(dict(noise=float(level),
                             risky_n=float(ng.risky_n.mean()),
                             risk_before=float((ng.chal_raw / ng.risky_n).mean()),
                             risk_after=float((gd.chal_guard / gd.risky_n).mean()),
                             success_ng=float(ng.success.mean()), success_g=float(gd.success.mean()),
                             reward_ng=float(ng.reward.mean()), reward_g=float(gd.reward.mean())))
        out["noise"] = rows
    json.dump(out, open(os.path.join(OUT, "guardrail_summary_v9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return out


def make_figures():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=300)
    rp = os.path.join(OUT, "guardrail_scan_real.csv")
    if os.path.exists(rp):
        d = pd.read_csv(rp)
        d = d[d.policy == "SDDTR"]
        ax = axes[0]
        x = np.arange(len(d))
        w = 0.38
        ax.bar(x - w / 2, d.rate_before.values * 100, w, color="#c0504d", label="干预前")
        ax.bar(x + w / 2, d.rate_after.values * 100, w, color="#4f81bd", label="干预后")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.mthr:.1f}/{r.bthr}" for r in d.itertuples()], rotation=60,
                           ha="right", fontsize=7)
        ax.set_xlabel("掌握度阈值 / 回退阈值")
        ax.set_ylabel("风险状态下选择挑战动作的比例（%）")
        ax.set_title("(a) 真实状态上的护栏效果", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    sp = os.path.join(OUT, "guardrail_scan_sim.csv")
    if os.path.exists(sp):
        d = pd.read_csv(sp)
        g = d[d.guard].copy()
        ng = d[~d.guard].copy()
        key = ["seed", "policy", "mthr", "bthr"]
        m = g.groupby(key).agg(success=("success", "mean"), reward=("reward", "mean"),
                               fire=("mods", "sum"), dec=("decisions", "sum")).reset_index()
        n = ng.groupby(key).agg(success=("success", "mean"), reward=("reward", "mean")).reset_index()
        m = m.merge(n, on=key, suffixes=("_g", "_ng"))
        m["fire_rate"] = m.fire / m.dec
        m["d_reward"] = m.reward_g - m.reward_ng
        agg = m.groupby(["policy", "mthr", "bthr"]).agg(
            fire_rate=("fire_rate", "mean"), d_reward=("d_reward", "mean")).reset_index()
        ax = axes[1]
        style = {"SDDTR": ("o", "#4f81bd", "SDDTR"), "no_conservative": ("s", "#9bbb59", "无保守训练")}
        for pol, sub in agg.groupby("policy"):
            mk, cl, lb = style.get(pol, ("o", "gray", pol))
            ax.scatter(sub.fire_rate.values * 100, sub.d_reward.values, s=46, marker=mk,
                       color=cl, label=lb, alpha=0.85, edgecolor="k", linewidth=0.5)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel("护栏触发率（%）")
        ax.set_ylabel("每名学生平均奖励变化")
        ax.set_title("(b) 仿真中收益代价与触发率", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_risk.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(n_seeds, n_eval, mode):
    t0 = time.time()
    if mode in ("real", "all"):
        real_scan()
    if mode in ("sim", "all"):
        sim_scan(n_seeds, n_eval)
    if mode in ("noise", "all"):
        noise_scan(n_seeds, n_eval)
    summarize()
    make_figures()
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--mode", default="all", choices=["real", "sim", "noise", "all"])
    a = ap.parse_args()
    main(a.seeds, a.n_eval, a.mode)
