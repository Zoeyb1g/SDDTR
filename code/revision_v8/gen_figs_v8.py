# -*- coding: utf-8 -*-
"""生成论文图：真实序列 AUC、推理流程、策略对比、跨环境稳健性。"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager as fm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "revision_v8")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

FONT = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

NAVY = "#31506e"
TEAL = "#4f8f8b"
GREY = "#9aa5b1"
LIGHT = "#dfe7ef"


def fig_real():
    r = pd.read_csv(os.path.join(BASE, "revision_v7", "real_sequence",
                                 "representation_validity.csv"), encoding="utf-8-sig")
    b = pd.read_csv(os.path.join(OUT, "bkt_results.csv"), encoding="utf-8-sig").iloc[0]
    order = ["last_success_only", "mastery_only", "state9_lr", "state9_lgb", "state15_lgb"]
    zh = {"last_success_only": "仅最近成败", "mastery_only": "仅掌握度",
          "state9_lr": "九维＋逻辑回归", "state9_lgb": "九维＋LightGBM",
          "state15_lgb": "十五维＋LightGBM"}
    rows = []
    for m in order:
        s = r[r.model == m].iloc[0]
        rows.append((zh[m], float(s.auc_mean), float(s.auc_sd)))
    rows.insert(2, ("逐技能 BKT", float(b.auc_mean), float(b.auc_std)))
    d = pd.DataFrame(rows, columns=["name", "auc", "sd"])
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = np.arange(len(d))[::-1]
    colors = [GREY, GREY, TEAL, TEAL, NAVY, GREY]
    colors = [colors[i] if i != 3 else NAVY for i in range(len(d))]
    colors = []
    for name, *_ in rows:
        if name == "九维＋LightGBM":
            colors.append(NAVY)
        elif name == "九维＋逻辑回归" or name == "逐技能 BKT":
            colors.append(TEAL)
        else:
            colors.append(GREY)
    ax.barh(y, d.auc, xerr=d.sd, color=colors, height=0.62,
            error_kw=dict(ecolor="#4a4a4a", lw=0.9, capsize=2.5))
    ax.set_yticks(y)
    ax.set_yticklabels(d.name, fontsize=9)
    ax.set_xlim(0.58, 0.80)
    ax.set_xlabel("下一题正确率预测的 AUC", fontsize=10)
    ax.grid(axis="x", color="#e5e5e5", lw=0.7)
    ax.set_axisbelow(True)
    for yi, v, sd in zip(y, d.auc, d.sd):
        ax.text(v + sd + 0.006, yi, f"{v:.3f}", va="center", fontsize=8.5, color="#333333")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_real_auc.png"), dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, fs=9):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.0, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1f2d3d")


def arrow(ax, p1, p2, color=NAVY):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.1, color=color))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.010, 0.40, 0.135, 0.30, "学习日志\n（作答、耗时、\n回退）"),
        (0.170, 0.40, 0.125, 0.30, "九维状态\n能力·先验·掌握度\n疲劳·回退…"),
        (0.320, 0.40, 0.125, 0.30, "特征扩展\n九维＋六个\n交互项"),
        (0.470, 0.40, 0.145, 0.30, "LightGBM\n220 棵树\n集成决策"),
        (0.640, 0.40, 0.115, 0.30, "推理期\n护栏"),
        (0.780, 0.32, 0.205, 0.46, "教师端输出\n建议动作＋规则路径\n＋关键状态值"),
    ]
    for b in boxes:
        box(ax, *b)
    for x in [0.145, 0.295, 0.445, 0.615, 0.755]:
        arrow(ax, (x, 0.55), (x + 0.024, 0.55))
    # teacher veto loop
    ax.annotate("", xy=(0.0625, 0.40), xytext=(0.8625, 0.32),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1,
                                connectionstyle="arc3,rad=0.28", linestyle="--"))
    ax.text(0.47, 0.10, "教师否决/采纳记录 → 规则审核与阈值调整", ha="center",
            fontsize=8.5, color=TEAL)
    ax.text(0.47, 0.955, "离线训练：DVM 动作 → 保守修正 → 12% 标签噪声 → 集成学习 → 单树蒸馏",
            ha="center", fontsize=8.2, color="#5b6b7c")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_pipeline.png"), dpi=300)
    plt.close(fig)


def fig_policy():
    p = os.path.join(OUT, "final_summary_v8.csv")
    if not os.path.exists(p):
        return
    f = pd.read_csv(p, encoding="utf-8-sig")
    sel = ["random", "fixed", "heuristic", "zpd_rule", "zpd_hysteresis", "shallow_tree",
           "no_profile", "no_feedback", "no_conservative", "strong_conservative",
           "distilled_dt5", "mlp_blackbox", "IQL", "SDDTR", "oracle"]
    zh = {"random": "随机", "fixed": "固定日程", "heuristic": "五阈值启发式",
          "zpd_rule": "ZPD 规则", "zpd_hysteresis": "ZPD＋迟滞", "shallow_tree": "浅层单树",
          "no_profile": "无画像", "no_feedback": "无反馈特征", "no_conservative": "无保守修正",
          "strong_conservative": "强保守修正", "distilled_dt5": "蒸馏单树",
          "mlp_blackbox": "黑箱 MLP", "IQL": "离线 IQL", "SDDTR": "SDDTR",
          "oracle": "DVM 参照"}
    s = f[(f.metric == "success") & (f.policy.isin(sel))].copy()
    s["order"] = s.policy.map({k: i for i, k in enumerate(sel)})
    iql_p = os.path.join(OUT, "iql_v9.csv")
    if os.path.exists(iql_p):
        from scipy import stats
        iq = pd.read_csv(iql_p, encoding="utf-8-sig")
        v = iq[iq.policy == "IQL"].success.values.astype(float)
        r = stats.bootstrap((v,), np.mean, method="BCa", n_resamples=9999,
                            confidence_level=0.95, random_state=2026)
        s = pd.concat([s, pd.DataFrame([dict(
            policy="IQL", mean=float(v.mean()),
            ci_low=float(r.confidence_interval.low),
            ci_high=float(r.confidence_interval.high))])], ignore_index=True)
        s["order"] = s.policy.map({k: i for i, k in enumerate(sel)})
    s = s.sort_values("order")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    y = np.arange(len(s))[::-1]
    cols = []
    for pol in s.policy:
        if pol == "SDDTR":
            cols.append(NAVY)
        elif pol == "IQL":
            cols.append("#c9862f")
        elif pol in ("mlp_blackbox", "oracle"):
            cols.append(TEAL)
        elif pol in ("no_conservative", "strong_conservative", "distilled_dt5",
                     "no_profile", "no_feedback"):
            cols.append("#b9c6d4")
        else:
            cols.append(GREY)
    ax.barh(y, s["mean"], xerr=[s["mean"] - s["ci_low"], s["ci_high"] - s["mean"]],
            color=cols, height=0.66, error_kw=dict(ecolor="#4a4a4a", lw=0.8, capsize=2))
    ax.set_yticks(y)
    ax.set_yticklabels([zh[p] for p in s.policy], fontsize=8.8)
    ax.set_xlim(0.65, 1.0)
    ax.set_xlabel("回合成功率（20 个种子的均值与 BCa 95% CI）", fontsize=9.5)
    ax.grid(axis="x", color="#e7e7e7", lw=0.7)
    ax.set_axisbelow(True)
    for yi, v, hi in zip(y, s["mean"], s["ci_high"]):
        ax.text(hi + 0.004, yi, f"{v:.3f}", va="center", fontsize=8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_policy.png"), dpi=300)
    plt.close(fig)


def fig_robust():
    p = os.path.join(OUT, "robustness_v8.csv")
    if not os.path.exists(p):
        return
    r = pd.read_csv(p, encoding="utf-8-sig", index_col=0)
    iql_p = os.path.join(OUT, "iql_transfer_summary_v9.csv")
    if os.path.exists(iql_p):
        iq = pd.read_csv(iql_p, encoding="utf-8-sig").set_index("env")
        for e in iq.index:
            r.loc["IQL", e] = float(iq.loc[e, "reward"])
    sel = [x for x in ["fixed", "heuristic", "zpd_hysteresis", "no_conservative",
                       "mlp_blackbox", "IQL", "SDDTR", "oracle"] if x in r.index]
    zh = {"fixed": "固定日程", "heuristic": "五阈值", "zpd_hysteresis": "ZPD＋迟滞",
          "no_conservative": "无保守修正", "mlp_blackbox": "黑箱 MLP",
          "IQL": "离线 IQL", "SDDTR": "SDDTR", "oracle": "DVM"}
    envs = ["standard", "undersupport", "shifted_ideal", "harder"]
    ezh = ["标准", "弱支架", "理想漂移", "难度加剧"]
    x = np.arange(len(envs))
    w = 0.8 / len(sel)
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    palette = {"SDDTR": NAVY, "mlp_blackbox": TEAL, "oracle": "#2f6f6b",
               "IQL": "#c9862f", "fixed": GREY, "heuristic": "#b8c1ca",
               "zpd_hysteresis": "#7f8c99", "no_conservative": "#cfd8e3"}
    for i, pol in enumerate(sel):
        ax.bar(x + (i - (len(sel) - 1) / 2) * w, r.loc[pol, envs].values, w,
               label=zh[pol], color=palette.get(pol, GREY), edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(ezh, fontsize=9.5)
    ax.set_ylabel("回合总收益", fontsize=9.5)
    ax.legend(fontsize=7.2, ncol=len(sel), frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), columnspacing=0.9, handlelength=1.1)
    ax.set_ylim(0, r[envs].values.max() * 1.08)
    ax.grid(axis="y", color="#e7e7e7", lw=0.7)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_robust.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_real()
    fig_pipeline()
    fig_policy()
    fig_robust()
    print("figures written")
