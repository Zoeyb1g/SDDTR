# -*- coding: utf-8 -*-
"""
uci_sensitivity.py
==================
UCI Student Performance 两队列上的映射敏感性、外部效度与策略行为一致性。

回答三个问题:
  1. 映射权重 (ability/interest/fatigue/difficulty) 在一个合理区间内扰动时,
     状态排序与策略动作是否稳定? (敏感性分析)
  2. 映射得到的状态与真实期末成绩 G3 的关系如何? (外部效度)
  3. 在葡萄牙语/数学两个独立队列上, 策略推荐强度与真实成绩是否同向?
"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "revision_v7", "uci")
os.makedirs(OUT, exist_ok=True)
FEATS = ["ability", "prior", "interest", "difficulty", "stage_id",
         "mastery", "fatigue", "last_success", "backtracks"]


def load(fn):
    d = pd.read_csv(os.path.join(BASE, "real_dataset", fn), sep=";", quotechar='"')
    for c in ["age", "Medu", "Fedu", "studytime", "failures", "Dalc", "Walc",
              "health", "absences", "G1", "G2", "G3"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["G1", "G2", "G3"]).reset_index(drop=True)
    return d


def map_states(d, w=None, noise_seed=42):
    """权重 w 为 dict; None 用基线。返回逐阶段状态表。"""
    w = w or {}
    age = (d.age - 15) / 7.0
    pedu = (d.Medu + d.Fedu) / 8.0
    ability = np.clip(w.get("a0", 0.3) + w.get("a1", 0.4) * age
                      + w.get("a2", 0.3) * pedu, .05, .95)
    interest = np.clip(w.get("i0", 0.3) + w.get("i1", 0.4) * (d.studytime - 1) / 3.0
                       + w.get("i2", 0.3) * (d.higher == "yes").astype(float), .1, .95)
    rng = np.random.default_rng(noise_seed)
    diff = np.clip(w.get("d0", 0.48) + w.get("d1", 0.1) * (1 - interest)
                   + w.get("d2", 0.05) * (1 - ability) + rng.normal(0, 0.03, len(d)), .1, .9)
    fat = np.clip(w.get("f1", 0.15) * np.clip(d.absences / 30, 0, 1)
                  + w.get("f2", 0.35) * (5 - d.health) / 4.0
                  + w.get("f3", 0.15) * (d.Dalc + d.Walc) / 10.0, 0, .8)
    prior = np.clip(d.G1 / 20.0, .05, .95)
    rows = []
    for i in range(len(d)):
        grades = [d.G1[i], d.G2[i], d.G3[i]]
        bt = int(np.clip(d.failures[i], 0, 4))
        for t, g in enumerate(grades):
            if t > 0 and g < grades[t - 1]:
                bt += 1
            ls = 1 if t == 0 else int(g >= grades[t - 1])
            rows.append(dict(student=i, stage=t, stage_id=t, ability=ability[i],
                             prior=prior[i], interest=interest[i], difficulty=diff[i],
                             mastery=np.clip(g / 20.0, 0, 1),
                             fatigue=float(np.clip(fat[i] + .03 * t + .05 * (1 - ls), 0, 1)),
                             last_success=ls, backtracks=bt))
    return pd.DataFrame(rows)


def fit_policy(seed=0):
    import sys
    sys.path.insert(0, BASE)
    import sddtr_revision_experiments as S
    tr = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=True)
    m = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                           learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                           bagging_fraction=0.85, bagging_freq=5,
                           random_state=seed, verbosity=-1)
    m.fit(tr[S.BASE_FEATURES], tr["label"])
    return m


def perturb_weights(rng):
    keys = ["a0", "a1", "a2", "i0", "i1", "i2", "d0", "d1", "d2", "f1", "f2", "f3"]
    base = {"a0": .3, "a1": .4, "a2": .3, "i0": .3, "i1": .4, "i2": .3,
            "d0": .48, "d1": .1, "d2": .05, "f1": .15, "f2": .35, "f3": .15}
    return {k: base[k] * rng.uniform(0.8, 1.2) for k in keys}


def main():
    por, mat = load("uci_por.csv"), load("uci_mat.csv")
    model = fit_policy(0)
    report = {}

    for name, d in [("POR", por), ("MAT", mat)]:
        base = map_states(d)
        base_act = model.predict(base[FEATS]).astype(int)
        base["action"] = base_act

        # ---------- 1. 敏感性 ----------
        rng = np.random.default_rng(2026)
        rows = []
        for rep in range(300):
            w = perturb_weights(rng)
            st = map_states(d, w=w)
            rec = {"rep": rep}
            for f in ["ability", "interest", "fatigue", "difficulty"]:
                rec[f"rho_{f}"] = spearmanr(st[f], base[f])[0]
            act = model.predict(st[FEATS]).astype(int)
            rec["action_agree"] = float(np.mean(act == base_act))
            rec["action_shift"] = float(np.mean(np.abs(act - base_act)))
            rows.append(rec)
        sens = pd.DataFrame(rows)
        sens.to_csv(os.path.join(OUT, f"sensitivity_{name}.csv"), index=False)
        report[f"{name}_sensitivity"] = {
            "n_students": int(len(d)), "n_states": int(len(base)),
            "rank_rho_mean": {f: float(sens[f"rho_{f}"].mean()) for f in
                              ["ability", "interest", "fatigue", "difficulty"]},
            "rank_rho_min": {f: float(sens[f"rho_{f}"].min()) for f in
                             ["ability", "interest", "fatigue", "difficulty"]},
            "action_agreement_mean": float(sens.action_agree.mean()),
            "action_agreement_min": float(sens.action_agree.min()),
            "action_agreement_p05": float(sens.action_agree.quantile(.05)),
            "mean_abs_action_shift": float(sens.action_shift.mean()),
        }

        # ---------- 2. 外部效度 ----------
        ext = {}
        for f in ["ability", "interest", "fatigue", "backtracks", "mastery"]:
            v = base.groupby("student")[f].mean() if f not in ("mastery",) else base.groupby("student").mastery.max()
            rho, p = spearmanr(v, d.G3)
            ext[f] = {"rho": float(rho), "p": float(p)}
        # 增量预测: G1 -> 是否及格 G3>=10; 加状态特征
        y = (d.G3 >= 10).astype(int)
        X0 = d.G1.values.reshape(-1, 1)
        s0 = base[base.stage == 0].reset_index(drop=True)
        X1 = np.column_stack([d.G1.values, s0.ability.values, s0.interest.values,
                              s0.fatigue.values, d.failures.values])
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        p0 = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                               X0, y, cv=cv, method="predict_proba")[:, 1]
        p1 = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                               X1, y, cv=cv, method="predict_proba")[:, 1]
        ext["auc_g1_only"] = float(roc_auc_score(y, p0))
        ext["auc_g1_states"] = float(roc_auc_score(y, p1))
        report[f"{name}_external"] = ext

        # ---------- 3. 策略行为 vs 真实成绩 ----------
        act_g3 = base[base.stage == 2].copy()
        rho, p = spearmanr(act_g3.action, act_g3.mastery)
        by_a = act_g3.groupby("action").agg(n=("student", "size"),
                                             grade_mean=("mastery", "mean")).reset_index()
        by_a["grade_mean"] = (by_a["grade_mean"] * 20).round(2)
        report[f"{name}_behavior"] = {
            "spearman_action_mastery": float(rho), "p": float(p),
            "action_dist": act_g3.action.value_counts(normalize=True).sort_index().round(4).to_dict(),
            "grade_by_action": by_a.to_dict("records"),
            "challenge_rate_low_mastery": float((act_g3[act_g3.mastery < .5].action == 3).mean()),
            "high_support_rate_high_mastery": float((act_g3[act_g3.mastery >= .7].action == 0).mean()),
        }

    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
