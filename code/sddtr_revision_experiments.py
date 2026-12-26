# -*- coding: utf-8 -*-
"""
sddtr_revision_experiments.py
=============================
审稿意见返修支撑实验（v5）。目标：回应"验证自洽性/真实有效性/可解释性"三类质疑。

新增内容：
  (1) no_conservative 消融      —— 单独验证"保守化标签修正"机制（此前从未被单独检验）
  (2) 环境失配 / 跨环境迁移      —— 在标准环境训练，在参数被扰动过的环境评测，
                                    直接回应"只能拟合作者自造策略"
  (3) 黑箱 MLP 基线             —— 证明树模型精度与神经网络相当、但可解释
  (4) 深度5 蒸馏树 + 规则提取    —— 把 LightGBM 集成蒸馏为单棵可读树，给出教师可读规则

环境参数严格对齐 dynamic_decision_tree_v2.py，以保证与原有实验可比。
输出：revision_v5/
"""
import os, warnings, json, textwrap
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    USE_LGB = True
except Exception:
    lgb = None
    USE_LGB = False

# ------------------------------------------------------------------
# 0. 全局
# ------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "revision_v5")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

FONT = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
sns.set(style="whitegrid")

N_TRAIN = 12000
N_EVAL = 2000
N_SEEDS = 5
STAGES = 5

# ------------------------------------------------------------------
# 1. 环境参数（标准环境 = v2 的仿真器）
# ------------------------------------------------------------------
STD = dict(
    # 理想动作 (desired / oracle) 权重
    d_ability=1.55, d_prior=1.00, d_mastery=2.20, d_interest=0.65,
    d_effdiff=-1.60, d_fatigue=-1.00, d_stage=0.15, d_lastsuc=0.35,
    d_backtracks=-0.15, d_bias=-0.35,
    # 价值函数里的成功概率
    vp_match=2.7, vp_mastery=1.1, vp_ability=0.9, vp_interest=0.6,
    vp_effdiff=-1.5, vp_fatigue=-0.9, vp_stage=-0.15,
    # 价值函数里的增益 / 时间 / 回退
    vg_base=0.04, vg_match=0.10, vg_ability=0.05, vg_interest=0.03,
    vg_psuc=0.02, vg_effdiff=-0.04, vg_fatigue=-0.03,
    vt_base=6.0, vt_matchbad=2.0, vt_effdiff=1.3, vt_fatigue=1.0, vt_action=0.40,
    vb_base=0.20, vb_matchbad=1.80, vb_effdiff=0.80, vb_mastery=-0.50,
    v_future=30.0,
    v_w_success=100.0, v_w_gain=120.0, v_w_time=-3.5, v_w_bt=-10.0, v_w_fail=-15.0,
    # 仿真（学生实际经历）里的成功概率
    sp_match=2.6, sp_mastery=1.2, sp_ability=0.9, sp_interest=0.6,
    sp_effdiff=-1.6, sp_fatigue=-0.9, sp_stage=-0.12,
    # 仿真里的增益 / 时间 / 回退
    sg_base=0.04, sg_match=0.10, sg_ability=0.05, sg_interest=0.03,
    sg_success=0.03, sg_effdiff=-0.04, sg_fatigue=-0.03,
    sg_lo=-0.02, sg_hi=0.20,
    st_base=6.0, st_matchbad=2.2, st_effdiff=1.3, st_fatigue=1.0, st_action=0.35,
    sb_base=0.20, sb_matchbad=1.80, sb_effdiff=0.80, sb_mastery=-0.50,
    stage_offsets=(0.00, 0.08, 0.18, 0.12, -0.02),
    succ_count=4, mastery_thresh=0.68,
)


def env_shift(base, **over):
    e = dict(base)
    e.update(over)
    return e


# 三种"失配环境"：世界不再完全服从我们训练时的假设
ENV_UNDERSUPPORT = env_shift(STD, sp_match=1.6, sg_match=0.06, vt_action=0.55)
ENV_SHIFTED_IDEAL = env_shift(STD, d_mastery=1.70, d_effdiff=-2.10, d_fatigue=-1.35,
                              stage_offsets=(0.10, 0.18, 0.28, 0.22, 0.06))
ENV_HARDER = env_shift(STD, sp_effdiff=-2.1, sp_mastery=1.0, sb_effdiff=1.15,
                       sb_matchbad=2.20, stage_offsets=(0.05, 0.13, 0.23, 0.17, 0.03))
ENVS = {"standard": STD, "undersupport": ENV_UNDERSUPPORT,
        "shifted_ideal": ENV_SHIFTED_IDEAL, "harder": ENV_HARDER}
ENV_ZH = {"standard": "标准环境", "undersupport": "弱支架环境",
          "shifted_ideal": "理想动作漂移环境", "harder": "难度加剧环境"}


# ------------------------------------------------------------------
# 2. 基础函数
# ------------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def make_rng(seed):
    return np.random.default_rng(int(seed))


def eff_diff(base_diff, stage_id, env):
    return clip01(base_diff + env["stage_offsets"][int(stage_id)])


def desired_action(state, env, noisy=False, rng=None):
    raw = (env["d_ability"] * state["ability"] +
           env["d_prior"] * state["prior"] +
           env["d_mastery"] * state["mastery"] +
           env["d_interest"] * state["interest"] +
           env["d_effdiff"] * eff_diff(state["difficulty"], state["stage_id"], env) +
           env["d_fatigue"] * state["fatigue"] +
           env["d_stage"] * state["stage_id"] +
           env["d_lastsuc"] * state["last_success"] +
           env["d_backtracks"] * state["backtracks"] +
           env["d_bias"])
    if noisy and rng is not None:
        raw += rng.normal(0, 0.18)
    return int(np.clip(np.round(raw), 0, 3))


def expected_action_value(state, action, env):
    ed = eff_diff(state["difficulty"], state["stage_id"], env)
    desired = desired_action(state, env)
    match = 1.0 - abs(int(action) - desired) / 3.0
    p = sigmoid(env["vp_match"] * match + env["vp_mastery"] * state["mastery"] +
                env["vp_ability"] * state["ability"] + env["vp_interest"] * state["interest"] +
                env["vp_effdiff"] * ed + env["vp_fatigue"] * state["fatigue"] +
                env["vp_stage"] * state["stage_id"])
    g = (env["vg_base"] + env["vg_match"] * match + env["vg_ability"] * state["ability"] +
         env["vg_interest"] * state["interest"] + env["vg_psuc"] * p +
         env["vg_effdiff"] * ed + env["vg_fatigue"] * state["fatigue"])
    t = (env["vt_base"] + env["vt_matchbad"] * (1 - match) + env["vt_effdiff"] * ed +
         env["vt_fatigue"] * state["fatigue"] + env["vt_action"] * action)
    b = max(0.0, env["vb_base"] + env["vb_matchbad"] * (1 - match) +
            env["vb_effdiff"] * ed + env["vb_mastery"] * state["mastery"])
    fut = env["v_future"] * clip01(state["mastery"] + g)
    return (env["v_w_success"] * p + env["v_w_gain"] * g + env["v_w_time"] * t +
            env["v_w_bt"] * b + env["v_w_fail"] * (1 - p) + fut)


def oracle_action(state, env):
    return int(np.argmax([expected_action_value(state, a, env) for a in range(4)]))


# ------------------------------------------------------------------
# 3. 特征工程
# ------------------------------------------------------------------
def add_inter(df):
    df = df.copy()
    df["mastery_diff"] = df["mastery"] * df["difficulty"]
    df["ability_fatigue"] = df["ability"] * df["fatigue"]
    df["prior_stage"] = df["prior"] * df["stage_id"]
    df["last_success_diff"] = df["last_success"] * df["difficulty"]
    df["backtracks_mastery"] = df["backtracks"] * df["mastery"]
    df["interest_stage"] = df["interest"] * df["stage_id"]
    return df


BASE_FEATURES = ["ability", "prior", "interest", "difficulty", "stage_id",
                 "mastery", "fatigue", "last_success", "backtracks"]
FULL_FEATURES = BASE_FEATURES + ["mastery_diff", "ability_fatigue", "prior_stage",
                                 "last_success_diff", "backtracks_mastery", "interest_stage"]
NO_PROFILE_FEATURES = ["difficulty", "stage_id", "mastery", "fatigue", "last_success", "backtracks"]
NO_FEEDBACK_FEATURES = ["ability", "prior", "interest", "difficulty", "stage_id"]
SHALLOW_FEATURES = BASE_FEATURES[:]


# ------------------------------------------------------------------
# 4. 数据生成
# ------------------------------------------------------------------
def sample_training_states(seed=42, n=N_TRAIN, env=STD, conservative=True, strength="mild"):
    """strength: 'mild'(默认=v2原文) / 'strong'(更激进的保守化) / 仅在 conservative=True 时生效。"""
    rng = make_rng(seed)
    rows = []
    for _ in range(n):
        ability = clip01(rng.beta(2.2, 2.0))
        prior = clip01(0.55 * ability + rng.normal(0, 0.18))
        interest = clip01(rng.beta(2.5, 2.2))
        difficulty = clip01(rng.choice([0.25, 0.45, 0.65, 0.85], p=[.20, .35, .30, .15]) +
                            rng.normal(0, 0.03))
        stage_id = int(rng.integers(0, STAGES))          # noqa: F841
        mastery = clip01(0.25 + 0.55 * prior + 0.20 * ability + rng.normal(0, 0.08))
        fatigue = clip01(0.18 + 0.25 * (1 - interest) + 0.15 * difficulty + rng.normal(0, 0.06))
        last_success = int(rng.random() < np.clip(0.45 + 0.25 * mastery - 0.10 * difficulty, 0.05, 0.95))
        backtracks = int(rng.poisson(max(0.05, 0.40 + 0.90 * difficulty - 0.50 * mastery)))
        state = dict(ability=ability, prior=prior, interest=interest, difficulty=difficulty,
                     stage_id=stage_id, mastery=mastery, fatigue=fatigue,
                     last_success=last_success, backtracks=backtracks)
        base_label = oracle_action(state, env)
        label = base_label
        if conservative:
            if strength == "mild":           # 原文设定
                if base_label == 3 and backtracks > 1:
                    label = 2
                elif base_label == 2 and backtracks > 2:
                    label = 1
            elif strength == "strong":       # 更激进：收紧阈值 + 两级下调
                if base_label == 3 and backtracks > 2:
                    label = 1
                elif base_label == 3 and backtracks > 0:
                    label = 2
                elif base_label == 2 and backtracks > 1:
                    label = 1
        noisy = int(np.clip(label + rng.integers(-1, 2) if rng.random() < 0.12 else label, 0, 3))
        state["label"] = noisy
        rows.append(state)
    return add_inter(pd.DataFrame(rows))


def sample_eval_students(seed, n=N_EVAL):
    rng = make_rng(seed)
    rows = []
    for sid in range(n):
        ability = clip01(rng.beta(2.1, 2.1))
        prior = clip01(0.58 * ability + rng.normal(0, 0.17))
        interest = clip01(rng.beta(2.4, 2.1))
        difficulty = clip01(rng.choice([0.25, 0.45, 0.65, 0.85], p=[.20, .35, .30, .15]) +
                            rng.normal(0, 0.03))
        rows.append(dict(student_id=sid, ability=ability, prior=prior,
                         interest=interest, difficulty=difficulty))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 5. 策略
# ------------------------------------------------------------------
FIXED_SCHEDULE = [1, 1, 1, 2, 2]


def pol_random(state, rng):
    return int(rng.integers(0, 4))


def pol_fixed(state, rng):
    return int(FIXED_SCHEDULE[min(int(state["stage_id"]), 4)])


def pol_heuristic(state, rng):
    if state["last_success"] == 0 or state["mastery"] < 0.25:
        return 0
    if state["mastery"] < 0.45:
        return 1
    if state["mastery"] < 0.70:
        return 2
    return 3 if state["fatigue"] < 0.65 else 2


def make_model_policy(model, cols, scaler=None):
    def _p(state, rng):
        x = np.array([state[c] for c in cols], dtype=float).reshape(1, -1)
        if scaler is not None:
            x = scaler.transform(x)
        return int(model.predict(x)[0])
    return _p


def make_oracle_policy(env):
    def _p(state, rng):
        return oracle_action(state, env)
    return _p


# ------------------------------------------------------------------
# 6. 环境模拟
# ------------------------------------------------------------------
def simulate_episode(student, policy_fn, base_seed, env=STD):
    rng = make_rng(base_seed)
    mastery = clip01(0.25 + 0.45 * student["prior"] + 0.25 * student["ability"] + rng.normal(0, 0.05))
    fatigue = clip01(0.18 + 0.30 * (1 - student["interest"]) + 0.08 * student["difficulty"] + rng.normal(0, 0.04))
    last_success, backtracks = 1, 0
    total_reward = total_time = 0.0
    total_backtracks = success_count = 0
    curve = [mastery]

    for stage_id in range(STAGES):
        ed = eff_diff(student["difficulty"], stage_id, env)
        state = dict(ability=student["ability"], prior=student["prior"], interest=student["interest"],
                     difficulty=student["difficulty"], stage_id=stage_id, mastery=mastery,
                     fatigue=fatigue, last_success=last_success, backtracks=backtracks,
                     mastery_diff=mastery * student["difficulty"],
                     ability_fatigue=student["ability"] * fatigue,
                     prior_stage=student["prior"] * stage_id,
                     last_success_diff=last_success * student["difficulty"],
                     backtracks_mastery=backtracks * mastery,
                     interest_stage=student["interest"] * stage_id)
        action = int(policy_fn(state, rng))
        desired = desired_action(state, env)
        match = 1.0 - abs(action - desired) / 3.0

        p_success = sigmoid(env["sp_match"] * match + env["sp_mastery"] * mastery +
                            env["sp_ability"] * student["ability"] + env["sp_interest"] * student["interest"] +
                            env["sp_effdiff"] * ed + env["sp_fatigue"] * fatigue + env["sp_stage"] * stage_id)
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
        backtrack_num = int(rng.poisson(exp_bt))

        stage_reward = (100.0 * success + 120.0 * gain - 3.5 * time_cost -
                        10.0 * backtrack_num - 15.0 * (1 - success))
        total_reward += stage_reward
        total_time += time_cost
        total_backtracks += backtrack_num
        success_count += success

        mastery = clip01(mastery + gain + 0.03 * success - 0.02 * backtrack_num - 0.02 * fatigue)
        fatigue = clip01(fatigue + 0.06 + 0.05 * (1 - match) + 0.03 * ed - 0.04 * student["interest"])
        last_success, backtracks = success, backtrack_num
        curve.append(mastery)

    episode_success = int((success_count >= env["succ_count"]) and (mastery >= env["mastery_thresh"]))
    total_reward += 40.0 * episode_success
    return dict(success_count=success_count, episode_success=episode_success,
                total_reward=total_reward, total_time=total_time,
                total_backtracks=total_backtracks, initial_mastery=curve[0],
                final_mastery=mastery, mastery_gain=mastery - curve[0]), curve


# ------------------------------------------------------------------
# 7. 训练模型
# ------------------------------------------------------------------
def fit_models(train_cons, train_plain, seed=42, train_strong=None):
    y = train_cons["label"]
    m = {}

    def new_lgb(n):
        return lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=n,
                                  learning_rate=0.03, num_leaves=20, feature_fraction=0.85,
                                  bagging_fraction=0.85, bagging_freq=5,
                                  random_state=seed, verbosity=-1)

    m["full_tree"] = new_lgb(220).fit(train_cons[FULL_FEATURES], y)
    m["no_profile"] = new_lgb(180).fit(train_cons[NO_PROFILE_FEATURES], y)
    m["no_feedback"] = new_lgb(180).fit(train_cons[NO_FEEDBACK_FEATURES], y)
    m["shallow_tree"] = DecisionTreeClassifier(max_depth=3, class_weight="balanced",
                                               random_state=seed).fit(train_cons[SHALLOW_FEATURES], y)

    # (1) 去掉保守化修正的消融：同样特征，普通（未修正）标签
    m["no_conservative"] = new_lgb(220).fit(train_plain[FULL_FEATURES], train_plain["label"])
    if train_strong is not None:
        m["strong_conservative"] = new_lgb(220).fit(train_strong[FULL_FEATURES], train_strong["label"])

    # (3) 黑箱 MLP 基线
    scaler = StandardScaler().fit(train_cons[FULL_FEATURES])
    Xs = scaler.transform(train_cons[FULL_FEATURES])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=seed,
                        early_stopping=True, n_iter_no_change=20)
    m["mlp_blackbox"] = mlp.fit(Xs, y)

    # (4) 蒸馏：单棵 depth=5 决策树（用集成标签训练，保证保真）
    pseudo = m["full_tree"].predict(train_cons[FULL_FEATURES])
    m["distilled_dt5"] = DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=seed).fit(train_cons[FULL_FEATURES], pseudo)
    m["_scaler"] = scaler
    return m


def build_policies(models, env):
    return {
        "random": pol_random,
        "fixed": pol_fixed,
        "heuristic": pol_heuristic,
        "oracle": make_oracle_policy(env),
        "SDDTR": make_model_policy(models["full_tree"], FULL_FEATURES),
        "no_conservative": make_model_policy(models["no_conservative"], FULL_FEATURES),
        **({"strong_conservative": make_model_policy(models["strong_conservative"], FULL_FEATURES)}
           if "strong_conservative" in models else {}),
        "no_profile": make_model_policy(models["no_profile"], NO_PROFILE_FEATURES),
        "no_feedback": make_model_policy(models["no_feedback"], NO_FEEDBACK_FEATURES),
        "shallow_tree": make_model_policy(models["shallow_tree"], SHALLOW_FEATURES),
        "mlp_blackbox": make_model_policy(models["mlp_blackbox"], FULL_FEATURES, models["_scaler"]),
        "distilled_dt5": make_model_policy(models["distilled_dt5"], FULL_FEATURES),
    }


# ------------------------------------------------------------------
# 8. 主评测
# ------------------------------------------------------------------
def evaluate_seed(seed, models, env=STD, n_eval=N_EVAL, policies=None):
    students = sample_eval_students(seed + 1000, n_eval)
    pols = policies or build_policies(models, env)
    rows, curves = [], []
    for st in students.itertuples(index=False):
        sd = dict(student_id=int(st.student_id), ability=float(st.ability),
                  prior=float(st.prior), interest=float(st.interest), difficulty=float(st.difficulty))
        for name, fn in pols.items():
            summ, curve = simulate_episode(sd, fn, seed * 100000 + sd["student_id"] * 13, env)
            summ.update(seed=seed, student_id=sd["student_id"], policy=name)
            rows.append(summ)
            for k, v in enumerate(curve):
                curves.append(dict(seed=seed, policy=name, stage=k, mastery=v))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def summarize(ep_df):
    return ep_df.groupby(["policy", "seed"]).agg(
        success=("episode_success", "mean"), reward=("total_reward", "mean"),
        time=("total_time", "mean"), backtracks=("total_backtracks", "mean"),
        mastery=("final_mastery", "mean"), gain=("mastery_gain", "mean")).reset_index()


# ------------------------------------------------------------------
# 9. 画图
# ------------------------------------------------------------------
ORDER = ["random", "fixed", "heuristic", "shallow_tree", "no_profile", "no_feedback",
         "no_conservative", "strong_conservative", "mlp_blackbox", "distilled_dt5",
         "SDDTR", "oracle"]
LABEL = {"random": "Random", "fixed": "Fixed", "heuristic": "Heuristic",
         "shallow_tree": "Shallow Tree", "no_profile": "No-Profile", "no_feedback": "No-Feedback",
         "no_conservative": "No-Conservative", "strong_conservative": "Strong-Conservative",
         "mlp_blackbox": "MLP(Black-box)", "distilled_dt5": "Distilled DT-5",
         "SDDTR": "SDDTR", "oracle": "Oracle"}


def bar_metric(seed_sum, metric, fname, ylab, title):
    plt.figure(figsize=(12, 5.5))
    ax = sns.barplot(data=seed_sum, x="policy", y=metric, order=ORDER,
                     errorbar=("ci", 95), palette="viridis")
    ax.set_xticklabels([LABEL[p] for p in ORDER], rotation=30, ha="right", fontsize=10)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("策略", fontsize=12); ax.set_ylabel(ylab, fontsize=12)
    if metric in ("success", "mastery"):
        ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname), dpi=300, bbox_inches="tight")
    plt.close()


def plot_robustness(rob_df):
    """跨环境迁移：各策略在失配环境下的相对收益（以标准环境=1 归一）"""
    piv = rob_df.pivot_table(index="policy", columns="env", values="reward", aggfunc="mean")
    base = piv["standard"]
    rel = piv[["undersupport", "shifted_ideal", "harder"]].div(base, axis=0)
    rel = rel.reindex([p for p in ORDER if p in rel.index])
    plt.figure(figsize=(11, 5.5))
    rel.plot(kind="bar", ax=plt.gca(), width=0.78,
             color=["#E67E22", "#2980B9", "#27AE60"], edgecolor="white")
    plt.axhline(1.0, color="gray", ls="--", lw=1)
    plt.title("环境失配下的相对收益（以标准环境为基准=1.0）", fontsize=15, fontweight="bold")
    plt.xlabel("策略", fontsize=12); plt.ylabel("相对收益", fontsize=12)
    plt.xticks(rotation=30, ha="right", fontsize=10)
    plt.legend(title="失配环境", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "R2_robustness_relative.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_conservative_ablation(seed_sum):
    sub = seed_sum[seed_sum["policy"].isin(["no_conservative", "SDDTR"])]
    metrics = [("backtracks", "回退次数", "R1a_conservative_backtracks.png"),
               ("reward", "总收益", "R1b_conservative_reward.png"),
               ("success", "任务成功率", "R1c_conservative_success.png")]
    for metric, zh, fn in metrics:
        plt.figure(figsize=(7, 5.5))
        ax = sns.barplot(data=sub, x="policy", y=metric, order=["no_conservative", "SDDTR"],
                         errorbar=("ci", 95), palette=["#C0392B", "#27AE60"])
        ax.set_xticklabels(["SDDTR\n(去保守化修正)", "SDDTR\n(完整)"], fontsize=11)
        ax.set_title(f"保守化标签修正消融：{zh}", fontsize=15, fontweight="bold")
        ax.set_xlabel(""); ax.set_ylabel(zh, fontsize=12)
        if metric == "success":
            ax.set_ylim(0, 1)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, fn), dpi=300, bbox_inches="tight")
        plt.close()


# ------------------------------------------------------------------
# 10. 规则提取
# ------------------------------------------------------------------
def extract_rules(models, train_df, feature_names=FULL_FEATURES):
    dt = models["distilled_dt5"]
    txt = export_text(dt, feature_names=feature_names, decimals=2, max_depth=5)

    # 保真度：蒸馏树 vs 集成，在训练分布上的预测一致率
    X = train_df[feature_names]
    agree = float((dt.predict(X) == models["full_tree"].predict(X)).mean())

    # 覆盖率较高的前若干条规则路径
    tree = dt.tree_
    rules = []

    def rec(node, conds):
        if tree.children_left[node] == -1:
            cls = int(np.argmax(tree.value[node][0]))
            n = int(tree.n_node_samples[node])
            rules.append((n, cls, list(conds)))
            return
        f = feature_names[tree.feature[node]]
        thr = tree.threshold[node]
        rec(tree.children_left[node], conds + [f"{f} <= {thr:.2f}"])
        rec(tree.children_right[node], conds + [f"{f} > {thr:.2f}"])

    rec(0, [])
    rules.sort(key=lambda r: -r[0])
    return txt, agree, rules[:8], int(tree.n_node_samples[0])


ACTION_ZH = {0: "高支持", 1: "中支持", 2: "低支持", 3: "挑战/自主"}


# ------------------------------------------------------------------
# 11. 主流程
# ------------------------------------------------------------------
def main():
    print("=" * 70)
    print("SDDTR 返修支撑实验 v5")
    print("=" * 70)

    all_ep, all_cur, all_seed = [], [], []
    rob_rows, models0 = [], None

    for seed in range(N_SEEDS):
        print(f"\n[seed {seed}] 训练模型 ...")
        tr_cons = sample_training_states(seed=100 + seed, env=STD, conservative=True, strength="mild")
        tr_plain = sample_training_states(seed=100 + seed, env=STD, conservative=False)
        tr_strong = sample_training_states(seed=100 + seed, env=STD, conservative=True, strength="strong")
        if seed == 0:
            fm = float((tr_cons["label"] != tr_plain["label"]).mean())
            fs = float((tr_strong["label"] != tr_plain["label"]).mean())
            print(f"  [机制诊断] 保守化修正实际改动的标签比例: mild={fm:.3%}, strong={fs:.3%}")
        models = fit_models(tr_cons, tr_plain, seed=seed, train_strong=tr_strong)
        if seed == 0:
            models0 = (models, tr_cons)
            # 特征重要性
            imp = pd.DataFrame({"feature": FULL_FEATURES,
                                "importance": models["full_tree"].feature_importances_}
                               ).sort_values("importance", ascending=False)
            imp.to_csv(os.path.join(OUT, "feature_importance.csv"), index=False, encoding="utf-8-sig")

        print(f"[seed {seed}] 标准环境评测 ...")
        ep, cur = evaluate_seed(seed, models, env=STD)
        all_ep.append(ep); all_cur.append(cur); all_seed.append(summarize(ep))

        # 跨环境迁移（每个失配环境，评估学生固定）
        for env_name in ["undersupport", "shifted_ideal", "harder"]:
            env = ENVS[env_name]
            ep2, _ = evaluate_seed(seed, models, env=env, n_eval=1000,
                                   policies=build_policies(models, env))
            s = ep2.groupby("policy")["total_reward"].mean().reset_index()
            s = s.rename(columns={"total_reward": "reward"})
            s["env"] = env_name; s["seed"] = seed
            rob_rows.append(s)

    ep_all = pd.concat(all_ep, ignore_index=True)
    cur_all = pd.concat(all_cur, ignore_index=True)
    seed_sum = pd.concat(all_seed, ignore_index=True)
    ep_all.to_csv(os.path.join(OUT, "episode_results_all.csv"), index=False, encoding="utf-8-sig")
    seed_sum.to_csv(os.path.join(OUT, "seed_level_summary.csv"), index=False, encoding="utf-8-sig")
    cur_all.to_csv(os.path.join(OUT, "learning_curve_all.csv"), index=False, encoding="utf-8-sig")

    final = summarize(ep_all)  # across seeds
    agg = ep_all.groupby("policy").agg(
        success_mean=("episode_success", "mean"), reward_mean=("total_reward", "mean"),
        time_mean=("total_time", "mean"), backtracks_mean=("total_backtracks", "mean"),
        mastery_mean=("final_mastery", "mean"), gain_mean=("mastery_gain", "mean")).reset_index()
    agg.to_csv(os.path.join(OUT, "final_summary.csv"), index=False, encoding="utf-8-sig")
    print("\n[标准环境] 汇总：")
    print(agg.round(4).to_string(index=False))

    # ---- 显著性：SDDTR vs 关键对照（配对 t 检验 + Cohen's d）----
    test_rows = []
    for m in ["episode_success", "total_reward", "total_backtracks", "final_mastery"]:
        piv = ep_all.pivot_table(index=["seed", "student_id"], columns="policy", values=m)
        for b in ["no_conservative", "strong_conservative", "no_feedback", "no_profile",
                  "heuristic", "mlp_blackbox", "distilled_dt5", "oracle"]:
            a_, b_ = piv["SDDTR"].values, piv[b].values
            diff = a_ - b_
            t, p = stats.ttest_rel(a_, b_)
            test_rows.append(dict(metric=m, baseline=b, mean_SDDTR=a_.mean(), mean_base=b_.mean(),
                                  mean_diff=diff.mean(), t=t, p=p,
                                  cohens_d=diff.mean() / (diff.std(ddof=1) + 1e-12)))
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False, encoding="utf-8-sig")

    # ---- 保守化消融数字 ----
    cons_tab = agg[agg["policy"].isin(["no_conservative", "SDDTR"])].copy()
    cons_tab.to_csv(os.path.join(OUT, "ablation_conservative.csv"), index=False, encoding="utf-8-sig")

    # ---- 跨环境迁移 ----
    rob = pd.concat(rob_rows, ignore_index=True)
    rob_std = agg[["policy", "reward_mean"]].rename(columns={"reward_mean": "reward"})
    rob_std["env"] = "standard"; rob_std["seed"] = -1
    rob_all = pd.concat([rob, rob_std[["policy", "reward", "env", "seed"]]], ignore_index=True)
    rob_sum = rob_all.groupby(["policy", "env"])["reward"].mean().reset_index()
    rob_piv = rob_sum.pivot(index="policy", columns="env", values="reward")
    rob_piv.to_csv(os.path.join(OUT, "robustness_across_env.csv"), encoding="utf-8-sig")
    print("\n[跨环境迁移] 平均总收益：")
    print(rob_piv.round(2).to_string())

    # ---- 规则提取 ----
    models, tr_cons = models0
    rules_txt, fidelity, top_rules, n_root = extract_rules(models, tr_cons)
    with open(os.path.join(OUT, "distilled_tree_rules.txt"), "w", encoding="utf-8") as f:
        f.write(rules_txt)
        f.write("\n\n=== Top rules ===\n")
        for n, cls, conds in top_rules:
            f.write(f"[n={n}] IF " + " AND ".join(conds) + f" => {ACTION_ZH[cls]}({cls})\n")
    rule_report = dict(fidelity=fidelity, n_train=n_root,
                       top_rules=[[int(n), int(c), conds] for n, c, conds in top_rules])
    with open(os.path.join(OUT, "rule_report.json"), "w", encoding="utf-8") as f:
        json.dump(rule_report, f, ensure_ascii=False, indent=2)
    print(f"\n[可解释性] 蒸馏树与集成保真度 = {fidelity:.4f}；根节点样本 = {n_root}")
    print("前3条规则：")
    for n, cls, conds in top_rules[:3]:
        print(f"  n={n}: IF " + " AND ".join(conds) + f" => {ACTION_ZH[cls]}")

    # ---- 画图 ----
    print("\n生成图表 ...")
    bar_metric(seed_sum, "success", "M1_success.png", "任务成功率", "各策略任务成功率对比（seed均值 ± 95%CI）")
    bar_metric(seed_sum, "reward", "M2_reward.png", "总收益", "各策略总收益对比（seed均值 ± 95%CI）")
    bar_metric(seed_sum, "time", "M3_time.png", "总时间成本", "各策略总时间成本对比")
    bar_metric(seed_sum, "backtracks", "M4_backtracks.png", "回退次数", "各策略回退次数对比")
    bar_metric(seed_sum, "mastery", "M5_mastery.png", "最终掌握度", "各策略最终掌握度对比")
    plot_conservative_ablation(seed_sum)
    plot_robustness(rob_all)

    # 学习曲线
    agg_curve = cur_all[cur_all["policy"].isin(["random", "fixed", "heuristic", "no_conservative",
                                                "mlp_blackbox", "SDDTR", "oracle"])]
    agg_curve = agg_curve.groupby(["policy", "stage"])["mastery"].mean().reset_index()
    plt.figure(figsize=(11, 6))
    for p in ["random", "fixed", "heuristic", "no_conservative", "mlp_blackbox", "SDDTR", "oracle"]:
        s = agg_curve[agg_curve["policy"] == p]
        plt.plot(s["stage"], s["mastery"], marker="o", linewidth=2, label=LABEL[p])
    plt.title("不同策略下的学习曲线（阶段掌握度变化）", fontsize=15, fontweight="bold")
    plt.xlabel("阶段", fontsize=12); plt.ylabel("平均掌握度", fontsize=12)
    plt.xticks(range(STAGES + 1)); plt.legend(ncol=2, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "M6_learning_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 特征重要性
    imp = pd.read_csv(os.path.join(OUT, "feature_importance.csv"))
    plt.figure(figsize=(9, 6))
    sns.barplot(data=imp, x="importance", y="feature", palette="rocket")
    plt.title("SDDTR 特征重要性排序", fontsize=15, fontweight="bold")
    plt.xlabel("重要性", fontsize=12); plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "M7_feature_importance.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n完成。输出目录：{OUT}")
    print(f"图表目录：{FIG}")


if __name__ == "__main__":
    main()
