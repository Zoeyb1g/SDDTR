# -*- coding: utf-8 -*-
"""BKT 知识追踪基线（逐技能 EM，贝叶斯知识追踪）。

与 real_sequence_validation.py 使用同一学生级 80/20 划分、同一测试行与指标。
输出：bkt_repeats.csv / bkt_results.csv
"""
import os
import sys
import json
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error, brier_score_loss

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "revision_v7"))
import real_sequence_validation as R  # noqa: E402

OUT = os.path.join(BASE, "revision_v8")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(BASE, "real_dataset", "assist", "assist09.parquet")
EPS = 1e-6


def skill_sequences(seqs, users):
    by_skill = {}
    for sq in seqs:
        if sq["user"] not in users:
            continue
        cur = {}
        for s, y in zip(sq["skill"], sq["correct"]):
            cur.setdefault(s, []).append(float(y))
        for s, ys in cur.items():
            by_skill.setdefault(s, []).append(np.asarray(ys, dtype=float))
    return by_skill


def em_fit(seq_list, n_iter=20):
    """单技能 EM。返回 (L0, T, G, S)。"""
    L0, T, G, S = 0.30, 0.20, 0.20, 0.10
    for _ in range(n_iter):
        n_l0 = d_l0 = n_t = d_t = n_g = d_g = n_s = d_s = 0.0
        for y in seq_list:
            n = len(y)
            if n == 0:
                continue
            e1 = np.where(y > 0.5, 1 - S, S)
            e0 = np.where(y > 0.5, G, 1 - G)
            # forward
            f1 = np.empty(n)
            f0 = np.empty(n)
            f1[0] = L0 * e1[0]
            f0[0] = (1 - L0) * e0[0]
            for t in range(1, n):
                f1[t] = (f1[t - 1] * (1 - T) + f0[t - 1] * T) * e1[t]
                f0[t] = (f1[t - 1] * T + f0[t - 1] * (1 - T)) * e0[t]
            # backward
            B1 = np.ones(n)
            B0 = np.ones(n)
            for t in range(n - 2, -1, -1):
                B1[t] = (1 - T) * e1[t + 1] * B1[t + 1] + T * e0[t + 1] * B0[t + 1]
                B0[t] = T * e1[t + 1] * B1[t + 1] + (1 - T) * e0[t + 1] * B0[t + 1]
            den = f1 * B1 + f0 * B0
            den = np.maximum(den, 1e-300)
            gamma = f1 * B1 / den
            n_l0 += gamma[0]
            d_l0 += 1
            # xi for transitions
            for t in range(n - 1):
                a11 = f1[t] * (1 - T) * e1[t + 1] * B1[t + 1]
                a10 = f1[t] * T * e0[t + 1] * B0[t + 1]
                a01 = f0[t] * T * e1[t + 1] * B1[t + 1]
                a00 = f0[t] * (1 - T) * e0[t + 1] * B0[t + 1]
                z = a11 + a10 + a01 + a00
                if z <= 0:
                    continue
                n_t += (a11 + a01) / z
                d_t += gamma[t]
            mask1 = y > 0.5
            mask0 = ~mask1
            n_g += float((1 - gamma[mask1]).sum())
            d_g += float((1 - gamma).sum())
            n_s += float(gamma[mask0].sum())
            d_s += float(gamma.sum())
        L0 = np.clip(n_l0 / max(d_l0, EPS), 0.01, 0.95)
        T = np.clip(n_t / max(d_t, EPS), 0.01, 0.50)
        G = np.clip(n_g / max(d_g, EPS), 0.01, 0.45)
        S = np.clip(n_s / max(d_s, EPS), 0.01, 0.45)
        if G + S > 0.95:
            scale = 0.95 / (G + S)
            G *= scale
            S *= scale
    return float(L0), float(T), float(G), float(S)


def fit_all(by_skill, min_seq=8):
    params = {}
    for s, sl in by_skill.items():
        if len(sl) >= min_seq:
            params[s] = em_fit(sl)
    if params:
        arr = np.array(list(params.values()))
        default = tuple(np.median(arr, axis=0))
    else:
        default = (0.30, 0.20, 0.20, 0.10)
    return params, default


def predict_sequence(skill, correct, params, default):
    """在线预测第 t 题正确率（仅用 t 之前信息）。"""
    L0, T, G, S = params.get(skill, default)
    pi = L0
    preds = np.empty(len(correct))
    for t, y in enumerate(correct):
        preds[t] = pi * (1 - S) + (1 - pi) * G
        obs = (1 - S) if y > 0.5 else S
        miss = G if y > 0.5 else (1 - G)
        den = pi * obs + (1 - pi) * miss
        post = pi * obs / den if den > 0 else pi
        pi = post + (1 - post) * T
    return preds


def eval_metrics(y, p):
    return dict(auc=roc_auc_score(y, p), acc=accuracy_score(y, (p >= 0.5).astype(int)),
                rmse=float(np.sqrt(mean_squared_error(y, p))), brier=brier_score_loss(y, p))


def main():
    t0 = time.time()
    seqs = R.load_sequences()
    users = np.array(sorted({s["user"] for s in seqs}))
    print(f"users={len(seqs)} interactions={sum(len(s['correct']) for s in seqs)}", flush=True)

    rows = []
    for rep in range(5):
        rng = np.random.default_rng(1000 + rep)
        rng.shuffle(users)
        n_tr = int(0.8 * len(users))
        tr_u, te_u = set(users[:n_tr]), set(users[n_tr:])
        print(f"[rep {rep}] fitting BKT ...", flush=True)
        by_skill = skill_sequences(seqs, tr_u)
        params, default = fit_all(by_skill)
        print(f"[rep {rep}] skills={len(params)} t={time.time()-t0:.0f}s", flush=True)

        test_rows = []
        for sq in seqs:
            if sq["user"] not in te_u:
                continue
            pred = predict_sequence  # placeholder
            # 逐题预测
            skill = sq["skill"]
            y = np.asarray(sq["correct"], dtype=float)
            p = np.empty(len(y))
            pi_state = {}
            for t in range(len(y)):
                s = skill[t]
                L0, T, G, S = params.get(s, default)
                pi = pi_state.get(s, L0)
                p[t] = pi * (1 - S) + (1 - pi) * G
                obs = (1 - S) if y[t] > 0.5 else S
                miss = G if y[t] > 0.5 else (1 - G)
                den = pi * obs + (1 - pi) * miss
                post = pi * obs / den if den > 0 else pi
                pi_state[s] = post + (1 - post) * T
            for t in range(5, len(y)):
                test_rows.append((y[t], p[t]))
        arr = np.asarray(test_rows)
        yte, pte = arr[:, 0], arr[:, 1]
        m = eval_metrics(yte, pte)
        m.update(model="bkt", rep=rep, n_test=len(yte))
        rows.append(m)
        print(f"[rep {rep}] AUC={m['auc']:.4f} n={m['n_test']} t={time.time()-t0:.0f}s", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "bkt_repeats.csv"), index=False, encoding="utf-8-sig")
    pivot = {"model": "bkt", "n_reps": len(r)}
    for metric in ["auc", "acc", "rmse", "brier", "n_test"]:
        pivot[f"{metric}_mean"] = float(r[metric].mean())
        pivot[f"{metric}_std"] = float(r[metric].std(ddof=1))
    pd.DataFrame([pivot]).to_csv(os.path.join(OUT, "bkt_results.csv"), index=False, encoding="utf-8-sig")
    print(pd.DataFrame([pivot]).T.to_string(), flush=True)
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
