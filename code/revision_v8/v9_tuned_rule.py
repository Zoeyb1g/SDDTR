# -*- coding: utf-8 -*-
"""S2: tune ZPD thresholds in the calibrated simulation.

Thresholds are selected by mean episode reward on seeds 0--9, then evaluated
on held-out seeds 10--19. Baselines on the same held-out seeds are read from
calibrated_v9.csv so comparisons are paired by seed.
"""
import itertools
import json
import os
import time

import pandas as pd
from scipy import stats

import v9_calibrated as C

OUT = os.path.dirname(os.path.abspath(__file__))
N_EVAL = 1000
TUNE_SEEDS = list(range(10))
EVAL_SEEDS = list(range(10, 20))
GRID = list(itertools.product([0.35, 0.45, 0.55],
                              [0.45, 0.55, 0.65],
                              [0.55, 0.70, 0.85]))


def eval_policy(d, cal, delta, fn, seeds):
    per_seed = {}
    for seed in seeds:
        students = C.sample_real_states(d, seed + 2000, N_EVAL)
        rew = succ = 0.0
        for j, st in enumerate(students.itertuples(index=False)):
            out = C.simulate_cal(st, fn, seed * 100000 + j * 13, cal, delta)
            rew += out["total_reward"]
            succ += out["episode_success"]
        per_seed[seed] = (rew / N_EVAL, succ / N_EVAL)
    n = len(seeds)
    return (sum(v[0] for v in per_seed.values()) / n,
            sum(v[1] for v in per_seed.values()) / n,
            per_seed)


def main():
    t0 = time.time()
    d = C.load_real()
    cal = C.fit_calibration(d)
    delta = C.compute_delta(d, cal)
    print("delta", round(delta, 4), flush=True)

    results = []
    for t1, t2, t3 in GRID:
        if not (t1 < t2 < t3):
            continue
        fn = C.make_zpd_q(t1, t2, t3)
        r, s, _ = eval_policy(d, cal, delta, fn, TUNE_SEEDS)
        results.append(dict(t1=t1, t2=t2, t3=t3, tune_reward=r, tune_success=s))
        print("grid", t1, t2, t3, round(r, 2), round(s, 4),
              "%ds" % (time.time() - t0), flush=True)

    best = max(results, key=lambda x: x["tune_reward"])
    fn = C.make_zpd_q(best["t1"], best["t2"], best["t3"])
    er, es, per_seed = eval_policy(d, cal, delta, fn, EVAL_SEEDS)

    df = pd.read_csv(os.path.join(OUT, "calibrated_v9.csv"))
    ev = df[df.seed.isin(EVAL_SEEDS)]
    base = ev.groupby("policy").agg(success=("success", "mean"),
                                    reward=("reward", "mean"))
    sd = ev[ev.policy == "SDDTR"].set_index("seed").loc[EVAL_SEEDS]
    tuned_r = [per_seed[s][0] for s in EVAL_SEEDS]
    tuned_s = [per_seed[s][1] for s in EVAL_SEEDS]
    t_r, p_r = stats.ttest_rel(tuned_r, sd["reward"].values)
    t_s, p_s = stats.ttest_rel(tuned_s, sd["success"].values)

    out = dict(grid_n=len(results), tune=best,
               eval_reward=er, eval_success=es,
               per_seed={str(k): v for k, v in per_seed.items()},
               baselines={k: dict(success=float(v["success"]),
                                  reward=float(v["reward"]))
                          for k, v in base.iterrows()},
               paired_t_reward=float(t_r), paired_p_reward=float(p_r),
               paired_t_success=float(t_s), paired_p_success=float(p_s),
               runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(OUT, "tuned_rule_v9.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pd.DataFrame(results).to_csv(os.path.join(OUT, "tuned_grid_v9.csv"),
                                 index=False, encoding="utf-8-sig")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
