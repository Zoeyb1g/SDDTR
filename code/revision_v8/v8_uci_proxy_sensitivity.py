# -*- coding: utf-8 -*-
"""R4: construct-validity sensitivity for the UCI proxy mapping.

The reviewer asks whether age+parental education -> ability and
absences+alcohol -> fatigue are defensible proxies. This script (a) reports
proxy-outcome correlations and (b) recomputes the two cross-cohort conclusions
under alternative proxy definitions.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "revision_v7"))
import uci_sensitivity as U  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
FEATS = U.FEATS
VARIANTS = ["baseline", "fat_no_alc", "fat_abs_only", "abil_prior", "abil_pedu",
            "combined"]


def map_variant(d, variant, noise_seed=42):
    age = (d.age - 15) / 7.0
    pedu = (d.Medu + d.Fedu) / 8.0
    abst = np.clip(d.absences / 30, 0, 1)
    health_pen = (5 - d.health) / 4.0
    alc = (d.Dalc + d.Walc) / 10.0
    prior = np.clip(d.G1 / 20.0, .05, .95)

    if variant == "baseline":
        ability = np.clip(.3 + .4 * age + .3 * pedu, .05, .95)
        fat_raw = .15 * abst + .35 * health_pen + .15 * alc
    elif variant == "fat_no_alc":
        ability = np.clip(.3 + .4 * age + .3 * pedu, .05, .95)
        fat_raw = .15 * abst + .45 * health_pen
    elif variant == "fat_abs_only":
        ability = np.clip(.3 + .4 * age + .3 * pedu, .05, .95)
        fat_raw = .50 * abst
    elif variant == "abil_prior":
        ability = np.clip(.15 + .75 * prior, .05, .95)
        fat_raw = .15 * abst + .35 * health_pen + .15 * alc
    elif variant == "abil_pedu":
        ability = np.clip(.10 + .80 * pedu, .05, .95)
        fat_raw = .15 * abst + .35 * health_pen + .15 * alc
    elif variant == "combined":
        ability = np.clip(.15 + .75 * prior, .05, .95)
        fat_raw = .15 * abst + .45 * health_pen
    else:
        raise ValueError(variant)

    interest = np.clip(.3 + .4 * (d.studytime - 1) / 3.0
                       + .3 * (d.higher == "yes").astype(float), .1, .95)
    rng = np.random.default_rng(noise_seed)
    diff = np.clip(.48 + .1 * (1 - interest) + .05 * (1 - ability)
                   + rng.normal(0, .03, len(d)), .1, .9)
    fatigue = np.clip(fat_raw, 0, .8)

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
                             fatigue=float(np.clip(fatigue[i] + .03 * t
                                                   + .05 * (1 - ls), 0, 1)),
                             last_success=ls, backtracks=bt))
    return pd.DataFrame(rows)


def incremental_auc(d, st):
    y = (d.G3 >= 10).astype(int)
    s0 = st[st.stage == 0].reset_index(drop=True)
    X0 = d.G1.values.reshape(-1, 1)
    X1 = np.column_stack([d.G1.values, s0.ability.values, s0.interest.values,
                          s0.fatigue.values, d.failures.values])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    out = {}
    for key, X in (("g1", X0), ("states", X1)):
        pr = cross_val_predict(make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
                               X, y, cv=cv, method="predict_proba")[:, 1]
        out[key] = float(roc_auc_score(y, pr))
    out["delta"] = out["states"] - out["g1"]
    return out


def main():
    por, mat = U.load("uci_por.csv"), U.load("uci_mat.csv")
    model = U.fit_policy(0)
    report = {}

    for name, d in (("POR", por), ("MAT", mat)):
        rep = {}
        for v in VARIANTS:
            st = map_variant(d, v)
            act = model.predict(st[FEATS]).astype(int)
            st["action"] = act
            g3 = st[st.stage == 2]
            rho, p = spearmanr(g3.action, g3.mastery)
            inc = incremental_auc(d, st)
            proxy = {}
            for f in ("ability", "fatigue", "interest"):
                vals = st.groupby("student")[f].mean()
                prho, pp = spearmanr(vals, d.G3)
                proxy[f] = dict(rho=float(prho), p=float(pp))
            rep[v] = dict(action_mastery_rho=float(rho), p=float(p),
                          incremental=inc, proxy_outcome=proxy,
                          action_dist=pd.Series(act[(st.stage == 2).values])
                          .value_counts(normalize=True).sort_index()
                          .round(4).to_dict())
        report[name] = rep

    with open(os.path.join(OUT, "uci_proxy_sensitivity_v8.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
