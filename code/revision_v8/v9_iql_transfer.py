# -*- coding: utf-8 -*-
"""R3: 把在标准环境训练的 IQL 策略放到失配环境与校准环境中评测。

IQL 的训练数据（behavior rollout）来自标准环境；本脚本不做再训练，
只检验同一策略在环境变化下的表现，使表 10 与表 11 的策略集合与主表一致。
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import lightgbm as lgb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import sddtr_revision_experiments as S  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v9_iql as I  # noqa: E402
import v9_calibrated as C  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))


def train_policy(seed):
    tr = S.sample_training_states(seed=100 + seed, env=S.STD,
                                  conservative=True, strength="mild")
    ens = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=220,
                             learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                             bagging_fraction=0.85, bagging_freq=5,
                             random_state=seed, verbosity=-1).fit(tr[I.FEATS], tr["label"])
    Xo, Ao, Ro, X2o, Do = I.rollout(seed)
    models = I.train_iql(Xo, Ao, Ro, X2o, Do)
    return I.iql_policy(models)


def main(n_seeds):
    t0 = time.time()
    d = C.load_real()
    cal = C.fit_calibration(d)
    delta = C.compute_delta(d, cal)
    rows = []
    for seed in range(n_seeds):
        pol = train_policy(seed)
        ep, _ = S.evaluate_seed(seed, None, env=S.STD, n_eval=S.N_EVAL,
                                policies={"IQL": pol})
        g = ep.groupby("policy").agg(success=("episode_success", "mean"),
                                     reward=("total_reward", "mean"),
                                     backtracks=("total_backtracks", "mean"),
                                     time=("total_time", "mean")).reset_index()
        rows.append(dict(seed=seed, env="standard", n_eval=S.N_EVAL,
                         success=float(g.success.iloc[0]), reward=float(g.reward.iloc[0]),
                         backtracks=float(g.backtracks.iloc[0]), time=float(g.time.iloc[0])))
        for env_name in ["undersupport", "shifted_ideal", "harder"]:
            ep, _ = S.evaluate_seed(seed, None, env=S.ENVS[env_name], n_eval=1000,
                                    policies={"IQL": pol})
            g = ep.groupby("policy").agg(success=("episode_success", "mean"),
                                         reward=("total_reward", "mean"),
                                         backtracks=("total_backtracks", "mean"),
                                         time=("total_time", "mean")).reset_index()
            rows.append(dict(seed=seed, env=env_name, n_eval=1000,
                             success=float(g.success.iloc[0]), reward=float(g.reward.iloc[0]),
                             backtracks=float(g.backtracks.iloc[0]), time=float(g.time.iloc[0])))
        students = C.sample_real_states(d, seed + 2000, 1000)
        s_acc = r_acc = bt_acc = tm_acc = 0.0
        for j, st in enumerate(students.itertuples(index=False)):
            out = C.simulate_cal(st, pol, seed * 100000 + j * 13, cal, delta)
            s_acc += out["episode_success"]
            r_acc += out["total_reward"]
            bt_acc += out["total_backtracks"]
            tm_acc += out["total_time"]
        rows.append(dict(seed=seed, env="calibrated", n_eval=1000,
                         success=s_acc / 1000, reward=r_acc / 1000,
                         backtracks=bt_acc / 1000, time=tm_acc / 1000))
        print(f"[seed {seed:02d}] {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "iql_transfer_v9.csv"), index=False, encoding="utf-8-sig")
    agg = df.groupby("env").agg(success=("success", "mean"), reward=("reward", "mean"),
                                backtracks=("backtracks", "mean"),
                                time=("time", "mean")).reset_index()
    agg = agg.set_index("env").loc[["standard", "undersupport", "shifted_ideal",
                                    "harder", "calibrated"]].reset_index()
    std_iql = pd.read_csv(os.path.join(OUT, "iql_v9.csv"))
    std_iql = std_iql[std_iql.policy == "IQL"]
    sanity = dict(
        standard_reproduced=dict(
            success=float(agg.set_index("env").loc["standard", "success"]),
            reward=float(agg.set_index("env").loc["standard", "reward"]),
            success_ref=float(std_iql.success.mean()),
            reward_ref=float(std_iql.reward.mean())))
    agg.to_csv(os.path.join(OUT, "iql_transfer_summary_v9.csv"), index=False,
               encoding="utf-8-sig")
    json.dump(sanity, open(os.path.join(OUT, "iql_transfer_summary_v9.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print(agg.round(4).to_string(index=False), flush=True)
    print(sanity, flush=True)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    main(a.seeds)
