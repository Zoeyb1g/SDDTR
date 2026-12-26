# -*- coding: utf-8 -*-
"""生成图 A6（双任务 保真度—成功率）与图 A7（动作效应扫描）。"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
FONT = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


def fig_both_depth():
    orig = pd.read_csv(os.path.join(OUT, "distill_depth_summary_v9.csv")).sort_values("depth")
    sec = pd.read_csv(os.path.join(OUT, "second_task_summary.csv")).sort_values("depth")
    om = json.load(open(os.path.join(OUT, "distill_depth_meta_v9.json"), encoding="utf-8"))
    sm = json.load(open(os.path.join(OUT, "second_task_meta.json"), encoding="utf-8"))
    ob, sb = float(om["base_success"]), float(sm["ensemble_success"])

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=300)
    ax = axes[0]
    ax.plot(orig.fidelity, orig.success, marker="o", color="#2c6e9b", lw=1.4, ms=5,
            label="五阶段科学探究（原任务）")
    ax.plot(sec.fidelity, sec.success, marker="s", color="#b5651d", lw=1.4, ms=5,
            label="三阶段数学建模（第二任务）")
    for _, r in orig.iterrows():
        ax.annotate("d%d" % int(r.depth), (r.fidelity, r.success),
                    textcoords="offset points", xytext=(-2, 7), fontsize=7, color="#2c6e9b")
    for _, r in sec.iterrows():
        ax.annotate("d%d" % int(r.depth), (r.fidelity, r.success),
                    textcoords="offset points", xytext=(-2, -13), fontsize=7, color="#b5651d")
    ax.axhline(ob, color="#2c6e9b", ls=":", lw=0.9, alpha=0.7)
    ax.axhline(sb, color="#b5651d", ls=":", lw=0.9, alpha=0.7)
    ax.set_xlabel("与集成模型一致率（保真度）", fontsize=8.5)
    ax.set_ylabel("回合成功率", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_title("(a) 保真度—成功率：两任务同形性", fontsize=9)
    ax.legend(fontsize=7, loc="lower right", frameon=False)

    ax = axes[1]
    oc = orig.leaves * orig.mean_rule_len
    sc = sec.leaves * sec.mean_rule_len
    ax.plot(oc, orig.succ_loss_pp, marker="o", color="#2c6e9b", lw=1.4, ms=5)
    ax.plot(sc, sec.succ_loss_pp, marker="s", color="#b5651d", lw=1.4, ms=5)
    for _, r in orig.iterrows():
        ax.annotate("d%d" % int(r.depth), (r.leaves * r.mean_rule_len, r.succ_loss_pp),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    for _, r in sec.iterrows():
        ax.annotate("d%d" % int(r.depth), (r.leaves * r.mean_rule_len, r.succ_loss_pp),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("审计成本 C=叶节点数×平均规则长度", fontsize=8.5)
    ax.set_ylabel("相对集成的成功率损失（pp）", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_title("(b) 审计成本—成功率损失", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_both_depth.png"), bbox_inches="tight")
    plt.close(fig)


def fig_scan():
    raw = pd.read_csv(os.path.join(OUT, "action_scan_raw.csv"))
    coefs = sorted(raw.coef.unique())
    order = ["SDDTR", "rule", "MLP", "DVM", "IQL", "shuffled"]
    zh = {"SDDTR": "SDDTR", "rule": "ZPD＋迟滞规则", "MLP": "黑箱 MLP",
          "DVM": "DVM 参照", "IQL": "离线 IQL", "shuffled": "标签打乱（负对照）"}
    colors = {"SDDTR": "#2c6e9b", "rule": "#b5651d", "MLP": "#6a8f3c",
              "DVM": "#8e5aa8", "IQL": "#c04b4b", "shuffled": "#888888"}

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), dpi=300)
    ax = axes[0]
    per = []
    for c in coefs:
        sub = raw[raw.coef == c]
        piv = sub.pivot(index="seed", columns="policy", values="success")
        d = (piv["SDDTR"] - piv["rule"]) * 100
        per.append((c, d.mean(), d.std(ddof=1) / np.sqrt(len(d))))
    ax.errorbar([p[0] for p in per], [p[1] for p in per], yerr=[p[2] for p in per],
                marker="o", color="#2c6e9b", lw=1.5, ms=5, capsize=3)
    ax.axhline(0, color="#888", ls="--", lw=1)
    ax.set_xlabel("动作匹配度系数", fontsize=8.5)
    ax.set_ylabel("Δ成功率 = SDDTR − 规则（pp）", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_title("(a) 相对最强规则的增量随动作效应变化", fontsize=9)
    ax.set_xticks(coefs)

    ax = axes[1]
    agg = raw.groupby(["coef", "policy"]).success.mean().unstack()
    for p in order:
        ax.plot(agg.index, agg[p], marker="o", ms=3.5, lw=1.3,
                color=colors[p], label=zh[p])
    ax.set_xlabel("动作匹配度系数", fontsize=8.5)
    ax.set_ylabel("回合成功率", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.set_title("(b) 各策略成功率的绝对水平", fontsize=9)
    ax.set_xticks(coefs)
    ax.legend(fontsize=6.2, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_scan.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_both_depth()
    print("saved fig_both_depth.png")
    if os.path.exists(os.path.join(OUT, "action_scan_raw.csv")):
        try:
            fig_scan()
            print("saved fig_scan.png")
        except Exception as e:  # noqa: BLE001
            print("fig_scan skipped:", e)
