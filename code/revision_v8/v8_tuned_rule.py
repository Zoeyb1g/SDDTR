# -*- coding: utf-8 -*-
"""R1: tune ZPD thresholds in the standard environment (same 13-point grid).

Thresholds are selected by mean episode reward on seeds 0--9, then evaluated
on held-out seeds 10--19. Paired comparisons against SDDTR use the per-seed
values in seed_level_summary_v8.csv. Both the plain ZPD rule and the
ZPD+hysteresis rule are tuned; the latter is the strongest hand-set baseline.
"""
import itertools
import json
import os
import sys
import time

import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sddtr_revision_experiments as S  # noqa: E402
import run_v8 as R  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
N_EVAL = 2000
TUNE_SEEDS = list(range(10))
EVAL_SEEDS = list(range(10, 20))
GRID = [c for c in itertools.product([0.35, 0.45, 0.55],
                                     [0.45, 0.55, 0.65],
                                     [0.55, 0.70, 0.85]) if c[0] < c[1] < c[2]]


def make_zpd(t1, t2, t3, hysteresis):
    def _p(state, rng):
        m = state["mastery"]
        a = 0 if m < t1 else 1 if m < t2 else 2 if m < t3 else 3
        if hysteresis:
            bt, ls, st, f = (state["backtracks"], state["last_success"],
                             state["stage_id"], state["fatigue"])
            if bt >= 2:
                a = max(0, a - 1)
            if ls == 0 and st >= 1:
                a = max(0, a - 1)
            if m >= 0.85 and f < 0.5 and bt == 0:
                a = min(3, a + 1)
        return int(a)
    return _p


def eval_policy(fn, seeds):
    per = {}
    for seed in seeds:
        students = S.sample_eval_students(seed + 1000, N_EVAL)
        rew = succ = tt = bt = mg = 0.0
        for st in students.itertuples(index=False):
            sd = dict(student_id=int(st.student_id), ability=float(st.ability),
                      prior=float(st.prior), interest=float(st.interest),
                      difficulty=float(st.difficulty))
            summ, _ = S.simulate_episode(sd, fn, seed * 100000 + sd["student_id"] * 13,
                                         S.STD)
            rew += summ["total_reward"]
            succ += summ["episode_success"]
            tt += summ["total_time"]
            bt += summ["total_backtracks"]
            mg += summ["final_mastery"]
        per[seed] = (rew / N_EVAL, succ / N_EVAL, tt / N_EVAL,
                     bt / N_EVAL, mg / N_EVAL)
    n = len(seeds)
    mean = [sum(v[i] for v in per.values()) / n for i in range(5)]
    return mean, per


def paired(base, tuned_pairs, idx, col):
    a = [tuned_pairs[s][idx] for s in EVAL_SEEDS]
    b = [base.loc[s, col] for s in EVAL_SEEDS]
    t, p = stats.ttest_rel(a, b)
    diff = [x - y for x, y in zip(a, b)]
    dz = (sum(diff) / len(diff)) / (pd.Series(diff).std(ddof=1) + 1e-12)
    return dict(mean_diff=sum(diff) / len(diff), t=float(t), p=float(p), dz=float(dz))


def main():
    t0 = time.time()
    seed_sum = pd.read_csv(os.path.join(OUT, "seed_level_summary_v8.csv"),
                           encoding="utf-8-sig")
    sd = seed_sum[seed_sum.policy == "SDDTR"].set_index("seed")

    out = dict(grid_n=len(GRID), tune_seeds=TUNE_SEEDS, eval_seeds=EVAL_SEEDS,
               plain={}, hysteresis={})
    grid_rows = []
    for hyst, key in ((False, "plain"), (True, "hysteresis")):
        tune = []
        for t1, t2, t3 in GRID:
            mean, _ = eval_policy(make_zpd(t1, t2, t3, hyst), TUNE_SEEDS)
            r, s = mean[0], mean[1]
            tune.append(dict(t1=t1, t2=t2, t3=t3, tune_reward=r, tune_success=s))
            grid_rows.append(dict(rule="zpd_hyst" if hyst else "zpd",
                                  t1=t1, t2=t2, t3=t3,
                                  tune_reward=r, tune_success=s))
            print(key, t1, t2, t3, round(r, 2), round(s, 4),
                  "%ds" % (time.time() - t0), flush=True)
        best = max(tune, key=lambda x: x["tune_reward"])
        fn = make_zpd(best["t1"], best["t2"], best["t3"], hyst)
        mean, per = eval_policy(fn, EVAL_SEEDS)
        out[key] = dict(best=best, eval_reward=mean[0], eval_success=mean[1],
                        eval_time=mean[2], eval_backtracks=mean[3],
                        eval_mastery=mean[4],
                        per_seed={str(k): v for k, v in per.items()},
                        paired_success=paired(sd, per, 1, "success"),
                        paired_reward=paired(sd, per, 0, "reward"))

    # reward-difference BCa CI for the hysteresis variant (Table A5)
    per = {int(k): v for k, v in out["hysteresis"]["per_seed"].items()}
    lo, hi = R.bca_ci([per[s][0] - sd.loc[s, "reward"] for s in EVAL_SEEDS])
    out["hysteresis"]["paired_reward"]["ci_low"] = lo
    out["hysteresis"]["paired_reward"]["ci_high"] = hi
    lo, hi = R.bca_ci([per[s][1] - sd.loc[s, "success"] for s in EVAL_SEEDS])
    out["hysteresis"]["paired_success"]["ci_low"] = lo
    out["hysteresis"]["paired_success"]["ci_high"] = hi
    out["runtime_s"] = round(time.time() - t0, 1)

    with open(os.path.join(OUT, "tuned_rule_v8.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pd.DataFrame(grid_rows).to_csv(os.path.join(OUT, "tuned_grid_v8.csv"),
                                   index=False, encoding="utf-8-sig")
    print(json.dumps({k: out[k] for k in ("plain", "hysteresis", "runtime_s")},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
