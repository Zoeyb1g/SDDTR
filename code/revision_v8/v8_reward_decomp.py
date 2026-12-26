# -*- coding: utf-8 -*-
"""R3: reward-component contribution and leave-one-out objective sensitivity.

Zeroing one DVM reward weight does not change any training label (the five
components all act through match), so a naive weight ablation is vacuous. This
script therefore (a) verifies that null, (b) decomposes episode reward into
the five components plus the episode bonus, and (c) re-ranks policies with one
component removed from the evaluation objective.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sddtr_revision_experiments as S  # noqa: E402
import run_v8 as R  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
SEEDS = list(range(5))
N_EVAL = 2000
POLS = ["fixed", "zpd_hysteresis", "shallow_tree", "mlp_blackbox", "SDDTR", "oracle"]
COMPS = ["success", "gain", "time", "backtrack", "failure", "bonus"]


def simulate_components(student, policy_fn, base_seed, env=S.STD):
    rng = S.make_rng(base_seed)
    mastery = S.clip01(0.25 + 0.45 * student["prior"] + 0.25 * student["ability"]
                       + rng.normal(0, 0.05))
    fatigue = S.clip01(0.18 + 0.30 * (1 - student["interest"])
                       + 0.08 * student["difficulty"] + rng.normal(0, 0.04))
    last_success, backtracks = 1, 0
    sums = dict(success=0.0, gain=0.0, time=0.0, backtrack=0.0, failure=0.0)
    success_count = 0
    for stage_id in range(S.STAGES):
        ed = S.eff_diff(student["difficulty"], stage_id, env)
        state = dict(ability=student["ability"], prior=student["prior"],
                     interest=student["interest"], difficulty=student["difficulty"],
                     stage_id=stage_id, mastery=mastery, fatigue=fatigue,
                     last_success=last_success, backtracks=backtracks,
                     mastery_diff=mastery * student["difficulty"],
                     ability_fatigue=student["ability"] * fatigue,
                     prior_stage=student["prior"] * stage_id,
                     last_success_diff=last_success * student["difficulty"],
                     backtracks_mastery=backtracks * mastery,
                     interest_stage=student["interest"] * stage_id)
        action = int(policy_fn(state, rng))
        desired = S.desired_action(state, env)
        match = 1.0 - abs(action - desired) / 3.0

        p_success = S.sigmoid(env["sp_match"] * match + env["sp_mastery"] * mastery +
                              env["sp_ability"] * student["ability"] +
                              env["sp_interest"] * student["interest"] +
                              env["sp_effdiff"] * ed + env["sp_fatigue"] * fatigue +
                              env["sp_stage"] * stage_id)
        success = int(rng.random() < p_success)
        gain = (env["sg_base"] + env["sg_match"] * match +
                env["sg_ability"] * student["ability"] +
                env["sg_interest"] * student["interest"] +
                env["sg_success"] * success + env["sg_effdiff"] * ed +
                env["sg_fatigue"] * fatigue)
        gain = float(np.clip(gain, env["sg_lo"], env["sg_hi"]))
        time_cost = max(0.8, env["st_base"] + env["st_matchbad"] * (1 - match) +
                        env["st_effdiff"] * ed + env["st_fatigue"] * fatigue +
                        env["st_action"] * action + rng.normal(0, 0.35))
        exp_bt = max(0.02, env["sb_base"] + env["sb_matchbad"] * (1 - match) +
                     env["sb_effdiff"] * ed + env["sb_mastery"] * mastery)
        backtrack_num = int(rng.poisson(exp_bt))

        sums["success"] += 100.0 * success
        sums["gain"] += 120.0 * gain
        sums["time"] += -3.5 * time_cost
        sums["backtrack"] += -10.0 * backtrack_num
        sums["failure"] += -15.0 * (1 - success)
        success_count += success

        mastery = S.clip01(mastery + gain + 0.03 * success - 0.02 * backtrack_num
                           - 0.02 * fatigue)
        fatigue = S.clip01(fatigue + 0.06 + 0.05 * (1 - match) + 0.03 * ed
                           - 0.04 * student["interest"])
        last_success, backtracks = success, backtrack_num

    episode_success = int((success_count >= env["succ_count"]) and
                          (mastery >= env["mastery_thresh"]))
    sums["bonus"] = 40.0 * episode_success
    sums["total"] = sum(sums[c] for c in COMPS)
    sums["episode_success"] = episode_success
    sums["final_mastery"] = mastery
    return sums


def main():
    t0 = time.time()
    train_labels = {}
    rows = []
    for seed in SEEDS:
        tr = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=False)
        cols = ["ability", "prior", "interest", "difficulty", "stage_id",
                "mastery", "fatigue", "last_success", "backtracks"]
        states = []
        for r in tr.itertuples(index=False):
            d = {c: float(getattr(r, c)) for c in cols}
            d["stage_id"] = int(d["stage_id"])
            d["last_success"] = int(d["last_success"])
            d["backtracks"] = int(d["backtracks"])
            states.append(d)
        for drop in ["v_w_success", "v_w_gain", "v_w_time", "v_w_backtracks", "v_w_fail"]:
            env_v = dict(S.STD); env_v[drop] = 0.0
            base = tr["label"].values
            ab = np.array([S.oracle_action(s, env_v) for s in states])
            train_labels.setdefault(drop, 0)
            train_labels[drop] += int((ab != base).sum())

        tr_c = S.sample_training_states(seed=100 + seed, env=S.STD,
                                        conservative=True, strength="mild")
        tr_p = S.sample_training_states(seed=100 + seed, env=S.STD, conservative=False)
        models = S.fit_models(tr_c, tr_p, seed=seed)
        pols = S.build_policies(models, S.STD)
        pols["zpd_rule"] = R.pol_zpd
        pols["zpd_hysteresis"] = R.pol_zpd_hysteresis

        students = S.sample_eval_students(seed + 1000, N_EVAL)
        for st in students.itertuples(index=False):
            sd = dict(student_id=int(st.student_id), ability=float(st.ability),
                      prior=float(st.prior), interest=float(st.interest),
                      difficulty=float(st.difficulty))
            for name in POLS:
                s = simulate_components(sd, pols[name], seed * 100000 + sd["student_id"] * 13)
                rows.append(dict(seed=seed, policy=name, **s))
        print(f"[seed {seed:02d}] done {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "reward_decomp_v8.csv"), index=False,
              encoding="utf-8-sig")

    agg = df.groupby("policy")[COMPS + ["total"]].mean()
    out = {"n_seeds": len(SEEDS), "n_eval": N_EVAL,
           "label_flips_when_weight_zeroed": train_labels,
           "components": agg.round(3).to_dict(orient="index"),
           "leave_one_out_ranking": {}, "loo_sddtr_gap": {}}
    for drop in ["success", "gain", "time", "backtrack", "failure"]:
        total = df[[c for c in COMPS if c != drop]].sum(axis=1)
        d = df.assign(loo=total)
        means = d.groupby("policy").loo.mean().sort_values(ascending=False)
        out["leave_one_out_ranking"][drop] = means.round(2).to_dict()
        out["loo_sddtr_gap"][drop] = {
            p: float(means["SDDTR"] - means[p])
            for p in ["fixed", "zpd_hysteresis", "shallow_tree", "mlp_blackbox", "oracle"]}
    out["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "reward_decomp_v8.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("label_flips_when_weight_zeroed",
                                          "leave_one_out_ranking", "loo_sddtr_gap")},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
