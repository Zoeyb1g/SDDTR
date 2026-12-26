# -*- coding: utf-8 -*-
"""由 ms_01—ms_04.md 生成带原生 OMML 公式、编号参考文献与域交叉引用的新 docx。

- 公式：LaTeX → MathML → OMML（Word“插入-公式-LaTeX”同源）
- 参考文献：按正文首次出现编号；条目为 Word 自动编号项；
  正文引用为 REF 域（\\r），上标
- 表格：三线表；图表题中英双语
"""
import os
import re
import sys
import json

import pandas as pd
import latex2mathml.converter as lc
from lxml import etree
from scipy.stats import beta, ttest_rel
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OU = os.path.dirname(os.path.abspath(__file__))  # revision_v8
PAPER = os.path.join(OU, "paper")                # ms_*.md / refs.md
sys.path.insert(0, PAPER)
FIG = os.path.join(OU, "figures")
XSL = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"

BODY_FONT_CN = "宋体"
BODY_FONT_EN = "Times New Roman"

EN_TITLE = ("From State Representation to Auditable Decisions: A State-Driven "
            "Dynamic Decision Tree (SDDTR) for Adaptive Scaffolding in Scientific Inquiry")

CN_AUTHOR_ITEMS = [
    ("王峰", False), ("1", True), ("，", False),
    ("何庆敏", False), ("2", True), ("，", False),
    ("张昱皓", False), ("3", True), ("，", False),
    ("林培光", False), ("3", True),
]
CN_AFFIL = ("（1. 山东省教育科学研究院，济南 250014；2. 济南市市中区泉海小学，"
            "济南 250014；3. 山东财经大学计算机与人工智能学院，济南 250014）")
CLC_LINE = "中图分类号：G434　　文献标识码：A"

EN_AUTHOR_ITEMS = [
    ("Wang Feng", False), ("1", True), (", ", False),
    ("He Qingmin", False), ("2", True), (", ", False),
    ("Zhang Yuhao", False), ("3", True), (", ", False),
    ("Lin Peiguang", False), ("3", True),
]
EN_AFFIL = ("(1. Shandong Provincial Institute of Education Sciences, Jinan 250014, China; "
            "2. Quanhai Primary School, Shizhong District, Jinan 250014, China; "
            "3. School of Computer and Artificial Intelligence, Shandong University of "
            "Finance and Economics, Jinan 250014, China)")


# ------------------------------------------------------------------
# 0. 数学
# ------------------------------------------------------------------
_xslt = etree.parse(XSL)
_trans = etree.XSLT(_xslt)
_math_cache = {}


def latex_to_omml(latex):
    if latex in _math_cache:
        return _math_cache[latex]
    mml = lc.convert(latex)
    dom = etree.fromstring(mml.encode("utf-8"))
    omml = _trans(dom)
    el = omml.getroot()
    _math_cache[latex] = el
    return el


# ------------------------------------------------------------------
# 1. 数据与占位符
# ------------------------------------------------------------------
def read_csv(name):
    return pd.read_csv(os.path.join(OU, name), encoding="utf-8-sig")


def fmt(x, n=3):
    return f"{x:.{n}f}"


def pooled_risk(policy_name):
    """Merge high-risk stage decisions over 20 seeds; Clopper–Pearson 95% CI."""
    c = read_csv("calibrated_v9.csv")
    g = c[c.policy == policy_name]
    n = int(g.risky_n.sum())
    k = int(g.chal.sum())
    lo = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return n, k, k / n, lo, hi


def holm_adjust(pvals):
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = [float(x) for x in pvals]
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    out = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        prev = max(prev, val)
        out[i] = prev
    return out


def load_tokens():
    fs = read_csv("final_summary_v8.csv")
    pt = read_csv("paired_tests_v8.csv")

    def cell(policy, metric="success"):
        r = fs[(fs.policy == policy) & (fs.metric == metric)].iloc[0]
        return float(r["mean"])

    def policy(k):
        return dict(succ=cell(k), rew=cell(k, "reward"), time=cell(k, "time"),
                    bt=cell(k, "backtracks"), mast=cell(k, "mastery"))

    P = {k: policy(k) for k in ["SDDTR", "zpd_rule", "zpd_hysteresis", "fixed", "heuristic",
                                "mlp_blackbox", "oracle", "distilled_dt5", "no_profile",
                                "no_feedback", "no_conservative", "strong_conservative",
                                "shallow_tree", "random"]}

    def ptest(baseline, metric):
        r = pt[(pt.baseline == baseline) & (pt.metric == metric)]
        return r.iloc[0] if len(r) else None

    dz_row = ptest("zpd_hysteresis", "episode_success")
    rew_row = ptest("zpd_hysteresis", "total_reward")

    def ptext(p):
        return "p<0.001" if p < 0.001 else f"p={p:.3f}"

    real = read_csv(os.path.join("..", "revision_v7", "real_sequence",
                                 "representation_validity.csv"))
    bkt = read_csv("bkt_results.csv").iloc[0]
    uci = json.load(open(os.path.join(OU, "..", "revision_v7", "uci", "report.json"),
                         encoding="utf-8"))
    beh = json.load(open(os.path.join(OU, "..", "revision_v7", "real_sequence",
                                      "behavior.json"), encoding="utf-8"))

    def auc(m):
        s = real[real.model == m].iloc[0]
        return float(s.auc_mean)

    T = {}
    for k, v in P.items():
        T[f"v8.{k.lower()}_succ"] = fmt(v["succ"])
        T[f"v8.{k.lower()}_rew"] = f"{v['rew']:.1f}"
    aliases = {"dist": "distilled_dt5", "nocons": "no_conservative", "noprof": "no_profile",
               "nofb": "no_feedback", "strong": "strong_conservative", "heur": "heuristic",
               "zpd": "zpd_rule", "zpdh": "zpd_hysteresis", "dvm": "oracle"}
    for short, full in aliases.items():
        T[f"v8.{short}_succ"] = fmt(P[full]["succ"])
        T[f"v8.{short}_rew"] = f"{P[full]['rew']:.1f}"
    T["v8.mlp_succ"] = fmt(P["mlp_blackbox"]["succ"])
    T["v8.gap_mlp"] = f"{(P['mlp_blackbox']['succ'] - P['SDDTR']['succ']) * 100:.1f}"
    T["v8.gap_dvm"] = f"{(P['oracle']['succ'] - P['SDDTR']['succ']) * 100:.1f}"
    nc_s = ptest("no_conservative", "episode_success")
    nc_r = ptest("no_conservative", "total_reward")
    T["v8.p_nocons"] = ptext(float(nc_s.p_holm))
    T["v8.drew_nocons"] = f"{abs(float(nc_r.mean_diff)):.2f}"
    T["v8.dz_zpdh"] = f"{float(dz_row.cohens_dz):.2f}"
    T["v8.ci_zpdh_lo"] = f"{float(rew_row.ci_low):.1f}"
    T["v8.ci_zpdh_hi"] = f"{float(rew_row.ci_high):.1f}"
    T["v8.p_zpdh"] = ptext(float(rew_row.p_holm))
    T["SDDTR.success"] = fmt(P["SDDTR"]["succ"])
    T["SDDTR.reward"] = f"{P['SDDTR']['rew']:.1f}"
    T["gap_mlp"] = T["v8.gap_mlp"]
    T["gap_dvm"] = T["v8.gap_dvm"]
    T["auc_state"] = fmt(auc("state9_lgb"))
    T["auc_bkt"] = fmt(float(bkt.auc_mean))
    T["auc_mastery"] = fmt(auc("mastery_only"))
    T["por_rho"] = fmt(float(uci["POR_behavior"]["spearman_action_mastery"]))
    T["mat_rho"] = fmt(float(uci["MAT_behavior"]["spearman_action_mastery"]))
    rob = read_csv("robustness_v8.csv").set_index("policy")
    T["v8.shifted_nofb"] = f"{float(rob.loc['no_feedback', 'shifted_ideal']):.1f}"
    T["v8.shifted_sddtr"] = f"{float(rob.loc['SDDTR', 'shifted_ideal']):.1f}"
    T["risky_before"] = f"{beh['SDDTR_no_conservative']['challenge_rate_low_mastery_high_bt'] * 100:.3f}%"
    T["risky_after"] = f"{beh['SDDTR_conservative']['challenge_rate_low_mastery_high_bt'] * 100:.3f}%"

    # ---- O2: 离线 IQL 基线 ----
    iql = read_csv("iql_v9.csv")
    iql = iql[iql.policy == "IQL"]
    T["v8.iql_succ"] = fmt(float(iql.success.mean()))
    T["v8.iql_rew"] = f"{float(iql.reward.mean()):.1f}"
    T["v8.iql_mast"] = fmt(float(iql.mastery.mean()))
    T["v8.iql_time"] = f"{float(iql.time.mean()):.1f}"
    T["v8.iql_bt"] = f"{float(iql.backtracks.mean()):.2f}"
    ip = json.load(open(os.path.join(OU, "iql_paired_v9.json"), encoding="utf-8"))
    T["v8.gap_iql"] = f"{abs(float(ip['success_diff'])) * 100:.1f}"
    T["v8.dz_iql"] = f"{abs(float(ip['dz'])):.2f}"
    raw_ps = [float(pt[(pt.metric == "episode_success") & (pt.baseline == b)].iloc[0].p)
              for b in ["zpd_hysteresis", "zpd_rule", "fixed", "heuristic",
                        "no_profile", "no_conservative", "mlp_blackbox", "oracle"]]
    raw_ps.append(float(ip["p"]))
    p_iql_holm = holm_adjust(raw_ps)[-1]
    T["v8.p_iql"] = "p<0.001" if p_iql_holm < 0.001 else f"p={p_iql_holm:.3f}"

    # ---- O2b: 同数据行为克隆（BC） ----
    bcc = read_csv("bc_v9.csv")
    bcm = bcc[bcc.policy == "BC"]
    bcm_s = float(bcm.success.mean())
    T["v8.bc_succ"] = fmt(bcm_s)
    T["v8.bc_rew"] = f"{float(bcm.reward.mean()):.1f}"
    T["v8.bc_mast"] = fmt(float(bcm.mastery.mean()))
    T["v8.bc_time"] = f"{float(bcm.time.mean()):.1f}"
    T["v8.bc_bt"] = f"{float(bcm.backtracks.mean()):.2f}"
    bp = json.load(open(os.path.join(OU, "bc_paired_v9.json"), encoding="utf-8"))
    T["v8.bc_gap_iql"] = f"{(bcm_s - float(iql.success.mean())) * 100:.1f}"
    T["v8.bc_gap_dvm"] = f"{(P['oracle']['succ'] - bcm_s) * 100:.1f}"
    T["v8.bc_gap_sddtr"] = f"{(bcm_s - P['SDDTR']['succ']) * 100:.1f}"
    T["v8.bc_dz"] = f"{abs(float(bp['dz_success'])):.2f}"
    raw_ps_bc = raw_ps[:-1] + [float(bp["p_success"])] + [raw_ps[-1]]
    adj_bc = holm_adjust(raw_ps_bc)
    T["v8.p_bc"] = ptext(float(adj_bc[-2]))
    T["v8.p_iql"] = ptext(float(adj_bc[-1]))

    # ---- O1: 蒸馏深度曲线 ----
    dd = read_csv("distill_depth_summary_v9.csv").set_index("depth")
    d7 = dd.loc[7.0]
    T["depth7_fid"] = fmt(float(d7.fidelity))
    T["depth7_loss"] = f"{float(d7.succ_loss_pp):.1f}"
    dd4, dd5 = dd.loc[4.0], dd.loc[5.0]
    T["v9.d4_fid"] = fmt(float(dd4.fidelity))
    T["v9.d4_loss"] = f"{float(dd4.succ_loss_pp):.1f}"
    T["v9.d5_loss"] = f"{float(dd5.succ_loss_pp):.1f}"
    T["v9.orig_slope"] = f"{(float(d7.success - dd.loc[2.0].success) * 100 / (float(d7.fidelity) - float(dd.loc[2.0].fidelity)) * 0.1):.1f}"

    # ---- 第二任务：三阶段数学建模（跨结构复现） ----
    ss = read_csv("second_task_summary.csv").set_index("depth")
    sm = json.load(open(os.path.join(OU, "second_task_meta.json"), encoding="utf-8"))
    s2, s3, s4, s5, s7 = ss.loc[2], ss.loc[3], ss.loc[4], ss.loc[5], ss.loc[7]
    T["v9.sec_base"] = fmt(float(sm["ensemble_success"]))
    T["v9.sec_base_rew"] = f"{float(sm['ensemble_reward']):.1f}"
    T["v9.sec_d2_fid"] = fmt(float(s2.fidelity))
    T["v9.sec_d2_loss"] = f"{float(s2.succ_loss_pp):.1f}"
    T["v9.sec_d4_fid"] = fmt(float(s4.fidelity))
    T["v9.sec_d4_loss"] = f"{float(s4.succ_loss_pp):.1f}"
    T["v9.sec_d5_fid"] = fmt(float(s5.fidelity))
    T["v9.sec_d7_fid"] = fmt(float(s7.fidelity))
    T["v9.sec_d7_loss"] = f"{float(s7.succ_loss_pp):.1f}"
    T["v9.sec_d2_bt"] = f"{float(s2.backtracks):.2f}"
    T["v9.sec_d7_bt"] = f"{float(s7.backtracks):.2f}"
    T["v9.sec_slope"] = f"{(float(s7.success - s2.success) * 100 / (float(s7.fidelity) - float(s2.fidelity)) * 0.1):.1f}"
    T["v9.sec_early_slope"] = f"{(float(s3.success - s2.success) * 100 / (float(s3.fidelity) - float(s2.fidelity)) * 0.1):.1f}"
    d47 = ss.loc[[4, 5, 6, 7]]
    T["v9.sec_succ_d47"] = f"{float(d47.success.min()):.3f}—{float(d47.success.max()):.3f}"

    # ---- 动作效应扫描 ----
    am = json.load(open(os.path.join(OU, "action_scan_meta.json"), encoding="utf-8"))
    amap = {round(float(r["coef"]), 1): r for r in am}
    T["v9.scan_d0"] = f"{float(amap[0.0]['delta_success_pp']):.2f}"
    T["v9.scan_d05"] = f"{float(amap[0.5]['delta_success_pp']):.2f}"
    T["v9.scan_d10"] = f"{float(amap[1.0]['delta_success_pp']):.2f}"
    T["v9.scan_d26"] = f"{float(amap[2.6]['delta_success_pp']):.2f}"
    T["v9.scan_d40"] = f"{float(amap[4.0]['delta_success_pp']):.2f}"
    T["v9.scan_peak"] = f"{max(float(r['delta_success_pp']) for r in am):.2f}"
    T["v9.scan_shuf_min_gap"] = f"{min((float(amap[c]['rule_success']) - float(amap[c]['shuffled_success'])) for c in amap) * 100:.2f}"
    T["v9.scan_sddtr40"] = fmt(float(amap[4.0]["sddtr_success"]))
    T["v9.scan_rule40"] = fmt(float(amap[4.0]["rule_success"]))

    # ---- O4: 校准仿真 ----
    cm = json.load(open(os.path.join(OU, "calibrated_meta_v9.json"), encoding="utf-8"))
    cs = read_csv("calibrated_summary_v9.csv")
    T["calib_rho"] = fmt(float(cm["spearman_reward"]))
    T["v8.calib_rho_reward"] = fmt(float(cm["spearman_reward"]))
    T["v8.calib_rho_success"] = fmt(float(cm["spearman_success"]))
    T["v8.calib_p_reward"] = ("<0.001" if float(cm["p_reward"]) < 0.001
                              else f"{float(cm['p_reward']):.3f}")
    T["v8.calib_p_success"] = ("<0.001" if float(cm["p_success"]) < 0.001
                               else f"{float(cm['p_success']):.3f}")
    T["v8.calib_range"] = f"{float(cs.success.min()):.2f}—{float(cs.success.max()):.2f}"
    cr = cs[cs.policy == "SDDTR"].iloc[0]
    T["v8.calib_sddtr_succ"] = fmt(float(cr.success))
    T["v8.calib_sddtr_rew"] = f"{float(cr.reward):.1f}"
    czh = cs[cs.policy == "zpd_hysteresis"].iloc[0]
    T["v8.calib_zpdh_succ"] = fmt(float(czh.success))
    T["v8.calib_zpdh_rew"] = f"{float(czh.reward):.1f}"

    # R1: 校准环境中的保守修正对照
    cnc = cs[cs.policy == "no_conservative"].iloc[0]
    T["v8.calib_nc_succ"] = fmt(float(cnc.success))
    T["v8.calib_nc_rew"] = f"{float(cnc.reward):.1f}"
    T["v8.calib_nc_gap_succ"] = f"{(float(cnc.success) - float(cr.success)) * 100:.1f}"
    T["v8.calib_nc_gap_rew"] = f"{float(cnc.reward) - float(cr.reward):.1f}"
    n_nc, k_nc, r_nc, lo_nc, hi_nc = pooled_risk("no_conservative")
    n_sd, k_sd, r_sd, lo_sd, hi_sd = pooled_risk("SDDTR")
    T["v8.calib_nc_risk"] = f"{r_nc * 100:.2f}%"
    T["v8.calib_sddtr_risk"] = f"{r_sd * 100:.2f}%"
    T["v8.calib_nc_risk_cnt"] = f"{k_nc}/{n_nc:,}".replace(",", " ")
    T["v8.calib_sddtr_risk_cnt"] = f"{k_sd}/{n_sd:,}".replace(",", " ")
    T["v8.calib_nc_share3"] = f"{float(cnc.share3) * 100:.1f}%"
    T["v8.calib_sddtr_share3"] = f"{float(cr.share3) * 100:.1f}%"

    # R2: 按校准分布重设阈值的规则变体
    czq = cs[cs.policy == "zpd_q_rule"].iloc[0]
    czhq = cs[cs.policy == "zpd_q_hysteresis"].iloc[0]
    chq = cs[cs.policy == "heuristic_q"].iloc[0]
    czr = cs[cs.policy == "zpd_rule"].iloc[0]
    chr = cs[cs.policy == "heuristic"].iloc[0]
    T["v8.calib_zpdq_succ"] = fmt(float(czq.success))
    T["v8.calib_zpdq_rew"] = f"{float(czq.reward):.1f}"
    T["v8.calib_zpdhq_succ"] = fmt(float(czhq.success))
    T["v8.calib_zpdhq_rew"] = f"{float(czhq.reward):.1f}"
    T["v8.calib_heurq_succ"] = fmt(float(chq.success))
    T["v8.calib_heurq_rew"] = f"{float(chq.reward):.1f}"
    T["v8.calib_zpdr_succ"] = fmt(float(czr.success))
    T["v8.calib_zpdr_rew"] = f"{float(czr.reward):.1f}"
    T["v8.calib_heur_succ"] = fmt(float(chr.success))
    T["v8.calib_heur_rew"] = f"{float(chr.reward):.1f}"
    T["v8.calib_q25"] = f"{float(cm['m25']):.2f}"
    T["v8.calib_q50"] = f"{float(cm['m50']):.2f}"
    T["v8.calib_q75"] = f"{float(cm['m75']):.2f}"

    # R1: 标准环境中的对称阈值调优（ZPD＋迟滞）
    tv = json.load(open(os.path.join(OU, "tuned_rule_v8.json"), encoding="utf-8"))
    th = tv["hysteresis"]
    T["v8.stdtuned_t"] = (f"{th['best']['t1']:.2f}/{th['best']['t2']:.2f}/"
                          f"{th['best']['t3']:.2f}")
    T["v8.stdtuned_succ"] = fmt(float(th["eval_success"]))
    T["v8.stdtuned_rew"] = f"{float(th['eval_reward']):.1f}"
    T["v8.stdtuned_time"] = f"{float(th['eval_time']):.1f}"
    T["v8.stdtuned_bt"] = f"{float(th['eval_backtracks']):.2f}"
    T["v8.stdtuned_mast"] = f"{float(th['eval_mastery']):.3f}"
    ps, pr = th["paired_success"], th["paired_reward"]
    T["v8.stdtuned_gap_succ"] = f"{-float(ps['mean_diff']) * 100:.1f}"
    T["v8.stdtuned_gap_rew"] = f"{-float(pr['mean_diff']):.1f}"
    T["v8.stdtuned_dz"] = f"{-float(ps['dz']):.2f}"
    T["v8.stdtuned_ci_lo"] = f"{-float(pr['ci_high']):.1f}"
    T["v8.stdtuned_ci_hi"] = f"{-float(pr['ci_low']):.1f}"
    ss = read_csv("seed_level_summary_v8.csv")
    zh0 = ss[(ss.seed.isin(range(10, 20))) & (ss.policy == "zpd_hysteresis")]
    T["v8.stdtuned_base_succ"] = fmt(float(zh0.success.mean()))
    T["v8.stdtuned_base_rew"] = f"{float(zh0.reward.mean()):.1f}"
    T["v8.stdtuned_improve_succ"] = \
        f"{(float(th['eval_success']) - float(zh0.success.mean())) * 100:.1f}"
    T["v8.stdtuned_improve_rew"] = \
        f"{float(th['eval_reward']) - float(zh0.reward.mean()):.1f}"

    # R1b: 随机森林基线（同训练集、同标签、同种子）
    rf = json.load(open(os.path.join(OU, "rf_baseline_v8.json"), encoding="utf-8"))
    T["v8.rf_succ"] = fmt(float(rf["mean"]["success"]))
    T["v8.rf_rew"] = f"{float(rf['mean']['reward']):.1f}"
    T["v8.rf_gap_succ"] = f"{float(rf['success']['diff_sddtr_minus_rf']) * 100:.1f}"
    T["v8.rf_gap_rew"] = f"{float(rf['reward']['diff_sddtr_minus_rf']):.1f}"

    # R2b: 校准环境中的 ZPD 阈值调优
    tu = json.load(open(os.path.join(OU, "tuned_rule_v9.json"), encoding="utf-8"))
    tb = tu["baselines"]
    T["v8.tuned_t"] = (f"{tu['tune']['t1']:.2f}/{tu['tune']['t2']:.2f}/"
                       f"{tu['tune']['t3']:.2f}")
    T["v8.tuned_rew"] = f"{float(tu['eval_reward']):.1f}"
    T["v8.tuned_succ"] = fmt(float(tu["eval_success"]))
    T["v8.tuned_zpd_rew"] = f"{float(tb['zpd_rule']['reward']):.1f}"
    T["v8.tuned_zpd_succ"] = fmt(float(tb["zpd_rule"]["success"]))
    T["v8.tuned_sddtr_rew"] = f"{float(tb['SDDTR']['reward']):.1f}"
    T["v8.tuned_sddtr_succ"] = fmt(float(tb["SDDTR"]["success"]))
    T["v8.tuned_p_rew"] = f"{float(tu['paired_p_reward']):.2f}"
    T["v8.tuned_p_succ"] = f"{float(tu['paired_p_success']):.2f}"

    # R3: IQL 跨环境迁移
    it = read_csv("iql_transfer_summary_v9.csv").set_index("env")
    T["v8.iql_std_rew"] = f"{float(it.loc['standard', 'reward']):.1f}"
    T["v8.iql_under_rew"] = f"{float(it.loc['undersupport', 'reward']):.1f}"
    T["v8.iql_shift_rew"] = f"{float(it.loc['shifted_ideal', 'reward']):.1f}"
    T["v8.iql_hard_rew"] = f"{float(it.loc['harder', 'reward']):.1f}"
    iql_decay = (1 - float(it.loc["harder", "reward"]) /
                 float(it.loc["standard", "reward"])) * 100
    T["v8.iql_decay_hard"] = f"{iql_decay:.1f}%"
    T["v8.calib_iql_succ"] = fmt(float(it.loc["calibrated", "success"]))
    T["v8.calib_iql_rew"] = f"{float(it.loc['calibrated', 'reward']):.1f}"

    # R4: 过渡带定义的稳健性
    ra = json.load(open(os.path.join(OU, "rules_audit_v9.json"), encoding="utf-8"))
    br = ra["band_robustness"]
    T["v8.band_narrow_n"] = str(br["narrow"]["n"])
    T["v8.band_wide_n"] = str(br["wide"]["n"])
    T["v8.band_wide_in"] = f"{br['wide']['agree_in']:.3f}"
    T["v8.band_wide_out"] = f"{br['wide']['agree_out']:.3f}"
    T["v8.band_tercile_n"] = str(br["tercile"]["n"])
    T["v8.band_tercile_in"] = f"{br['tercile']['agree_in']:.3f}"
    T["v8.band_tercile_out"] = f"{br['tercile']['agree_out']:.3f}"

    # ---- O5: 护栏剂量—反应 ----
    gs = json.load(open(os.path.join(OU, "guardrail_summary_v9.json"), encoding="utf-8"))
    gr = [r for r in gs["real"] if r["policy"] == "SDDTR" and r["risky_n"] > 0]
    ns = [r["risky_n"] for r in gr]
    T["v8.guard_min_n"] = f"{min(ns):,}".replace(",", " ")
    T["v8.guard_max_n"] = f"{max(ns):,}".replace(",", " ")
    T["v8.guard_min_before"] = str(min(int(r["chal_before"]) for r in gr))
    T["v8.guard_max_before"] = f"{max(int(r['chal_before']) for r in gr):,}".replace(",", " ")
    T["v8.guard_min_rate"] = f"{min(float(r['rate_before']) for r in gr) * 100:.2f}%"
    T["v8.guard_max_rate"] = f"{max(float(r['rate_before']) for r in gr) * 100:.2f}%"
    T["v8.guard_after_hi"] = f"{max(float(r['aa_hi']) for r in gr) * 100:.3f}%"
    gdef = next(r for r in gr if abs(float(r["mthr"]) - 0.5) < 1e-9 and int(r["bthr"]) == 2)
    T["v8.guard_def_rate"] = f"{float(gdef['rate_before']) * 100:.3f}%"
    T["v8.guard_def_before"] = str(int(gdef["chal_before"]))
    gncd = next(r for r in gs["real"]
                if r["policy"] == "no_conservative"
                and abs(float(r["mthr"]) - 0.5) < 1e-9 and int(r["bthr"]) == 2)
    T["v8.guard_nc_def"] = str(int(gncd["chal_before"]))
    g61 = next(r for r in gr if abs(float(r["mthr"]) - 0.6) < 1e-9 and int(r["bthr"]) == 1)
    T["v8.guard_sddtr_61"] = f"{int(g61['chal_before']):,}".replace(",", " ")

    sim = [r for r in gs["sim"] if r["fire_rate"] is not None]
    T["v8.fire_min"] = f"{min(float(r['fire_rate']) for r in sim) * 100:.2f}%"
    T["v8.fire_max"] = f"{max(float(r['fire_rate']) for r in sim) * 100:.2f}%"
    T["v8.dreward_min"] = f"{min(float(r['d_reward']) for r in sim):+.2f}"
    T["v8.dreward_max"] = f"{max(float(r['d_reward']) for r in sim):+.2f}"
    rel = [-float(r["d_reward"]) / float(r["reward_ng"]) * 100
           for r in sim if float(r["reward_ng"]) > 0]
    T["v8.dreward_pct_max"] = f"{max(rel):.2f}%"
    tot_loss = sum(-float(r["d_reward"]) for r in sim)
    tot_avoid = sum(max(0.0, (float(r["risk_ng"]) - float(r["risk_g"])) * float(r["risky_n"]))
                    for r in sim)
    T["v8.marginal_cost"] = f"{tot_loss / tot_avoid:.2f}" if tot_avoid > 0 else "0.00"
    gstd = next(r for r in sim if r["policy"] == "SDDTR"
                and abs(float(r["mthr"]) - 0.5) < 1e-9 and int(r["bthr"]) == 2)
    T["v8.fire_std"] = f"{float(gstd['fire_rate']) * 100:.2f}%"
    nz = gs["noise"]
    T["v8.noise_before_max"] = f"{max(float(r['risk_before']) for r in nz) * 100:.2f}%"
    T["v8.noise_dsucc_max"] = f"{max(abs(float(r['success_g']) - float(r['success_ng'])) for r in nz) * 100:.2f} 个百分点"
    T["v8.noise_drew_max"] = f"{max(abs(float(r['reward_g']) - float(r['reward_ng'])) for r in nz):.2f}"

    return T, fs, pt


def fill(text, tokens):
    holds = []

    def keep(m):
        holds.append(m.group(0))
        return f"\x00{len(holds) - 1}\x00"

    t = re.sub(r"\{\{[^}]+\}\}|\$[^$]+\$", keep, text)

    def sub(m):
        k = m.group(1)
        if k not in tokens:
            raise KeyError(f"未定义占位符: {k}")
        return tokens[k]

    t = re.sub(r"\{([A-Za-z0-9_.]+)\}", sub, t)
    return re.sub(r"\x00(\d+)\x00", lambda m: holds[int(m.group(1))], t)


# ------------------------------------------------------------------
# 2. 参考文献与首次出现编号
# ------------------------------------------------------------------
def load_refs():
    refs = {}
    with open(os.path.join(PAPER, "refs.md"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, text = line.split("|", 1)
            refs[key.strip()] = text.strip()
    return refs


CITE_RE = re.compile(r"\{\{([^}]+)\}\}")


def scan_order(blocks):
    order = []
    seen = set()
    for kind, payload in blocks:
        if kind in ("p",):
            for m in CITE_RE.finditer(payload):
                for k in m.group(1).split(","):
                    k = k.strip()
                    if k and k not in seen:
                        seen.add(k)
                        order.append(k)
    return order


# ------------------------------------------------------------------
# 3. Markdown 解析
# ------------------------------------------------------------------
def parse_md(path):
    blocks = []
    text = open(path, encoding="utf-8").read()
    lines = text.split("\n")
    buf = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("$$") and ln.strip().endswith("$$") and len(ln.strip()) > 3:
            if buf:
                blocks.append(("p", "".join(buf).strip()))
                buf = []
            blocks.append(("eq", ln.strip()[2:-2].strip()))
        elif ln.startswith("@@"):
            if buf:
                blocks.append(("p", "".join(buf).strip()))
                buf = []
            m = re.match(r"@@(TABLE|FIG)\s+([A-Za-z0-9_]+)@@", ln.strip())
            blocks.append(("table" if m.group(1) == "TABLE" else "fig", m.group(2)))
        elif ln.startswith("#"):
            if buf:
                blocks.append(("p", "".join(buf).strip()))
                buf = []
            level = len(ln) - len(ln.lstrip("#"))
            blocks.append((f"h{level}", ln[level:].strip()))
        elif ln.strip() == "":
            if buf:
                blocks.append(("p", "".join(buf).strip()))
                buf = []
        else:
            buf.append(ln.strip())
        i += 1
    if buf:
        blocks.append(("p", "".join(buf).strip()))
    return blocks


# ------------------------------------------------------------------
# 4. Word 基础设置
# ------------------------------------------------------------------
def set_run_font(run, size=None, bold=None, italic=None, cn=BODY_FONT_CN, en=BODY_FONT_EN):
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    run.font.name = en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), cn)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)


def setup_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(3.0)
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT_EN
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)
    pf = st.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    return doc


def meta_para(doc, text, size, space_before=0, space_after=4, line=1.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    r = p.add_run(text)
    set_run_font(r, size)
    return p


def author_para(doc, items, size=10.5, space_before=4, space_after=2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.2
    for text, sup in items:
        r = p.add_run(text)
        set_run_font(r, size)
        if sup:
            r.font.superscript = True
    return p


def add_page_number(doc):
    footer = doc.sections[0].footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, 9)
    r = run._r
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " PAGE "
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "1"
    f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
    for el in (f1, it, f2, t, f3):
        r.append(el)


def body_para(doc, indent=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        pf.first_line_indent = Cm(0.74)
    return p


def heading(doc, text, level):
    p = doc.add_paragraph()
    if level >= 2:
        p.style = doc.styles["Heading %d" % min(level - 1, 3)]
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(10 if level <= 2 else 6)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    r = p.add_run(text)
    r.font.color.rgb = RGBColor(0, 0, 0)
    if level <= 1:
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(r, 16, bold=True, cn="黑体")
    elif level == 2:
        set_run_font(r, 12, bold=True, cn="黑体")
    elif level == 3:
        set_run_font(r, 11, bold=True, cn="黑体")
    else:
        set_run_font(r, 10.5, bold=True, cn="黑体")
    return p


# ------------------------------------------------------------------
# 5. 行内内容（粗体 / 行内公式 / 引用）
# ------------------------------------------------------------------
def add_ref_field(p, bm, num_text):
    r1 = p.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "begin"); r1._r.append(e)
    r2 = p.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve")
    # \# 0 去掉编号项 lvlText 的括号，只输出数字；括号由正文手动补
    it.text = f" REF {bm} \\r \\# 0 \\h "
    r2._r.append(it)
    r3 = p.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "separate"); r3._r.append(e)
    r4 = p.add_run(num_text)
    r5 = p.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r5._r.append(e)
    return [r1, r2, r3, r4, r5]


def compress(nums):
    out = []
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append((nums[i], nums[j]))
            i = j + 1
        else:
            out.append((nums[i],))
            i += 1
    return out


TOKEN_RE = re.compile(r"(\{\{[^}]+\}\}|\*\*[^*]+\*\*|\$[^$\n]+\$)")


def add_inline(p, text, tokens, refmap, size=10.5, bold=False):
    for part in TOKEN_RE.split(text):
        if not part:
            continue
        if part.startswith("{{") and part.endswith("}}"):
            keys = [k.strip() for k in part[2:-2].split(",") if k.strip()]
            nums = sorted(refmap[k] for k in keys)
            groups = compress(nums)
            r = p.add_run("["); set_run_font(r, size, bold=bold); r.font.superscript = True
            for gi, g in enumerate(groups):
                if gi:
                    rr = p.add_run(","); set_run_font(rr, size, bold=bold); rr.font.superscript = True
                if len(g) == 2:
                    for sub_i, n in enumerate(g):
                        fld = add_ref_field(p, f"ref_{n:03d}", str(n))
                        for fr in fld:
                            set_run_font(fr, size, bold=bold); fr.font.superscript = True
                        if sub_i == 0:
                            rr = p.add_run("-"); set_run_font(rr, size, bold=bold); rr.font.superscript = True
                else:
                    fld = add_ref_field(p, f"ref_{g[0]:03d}", str(g[0]))
                    for fr in fld:
                        set_run_font(fr, size, bold=bold); fr.font.superscript = True
            r = p.add_run("]"); set_run_font(r, size, bold=bold); r.font.superscript = True
        elif part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); set_run_font(r, size, bold=True)
        elif part.startswith("$") and part.endswith("$"):
            omml = latex_to_omml(part[1:-1])
            p._p.append(omml)
        else:
            r = p.add_run(part); set_run_font(r, size, bold=bold)


# ------------------------------------------------------------------
# 6. 表格
# ------------------------------------------------------------------
def cell_text(cell, text, bold=False, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(text)
    set_run_font(r, size, bold=bold)


def set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        if edge in kwargs:
            spec = kwargs[edge]
            el = borders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                borders.append(el)
            for k in ("sz", "val", "color", "space"):
                if k in spec:
                    el.set(qn(f"w:{k}"), str(spec[k]))


def three_line_table(doc, header, rows, widths=None, size=8.5):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblPr.append(layout)
    for j, h in enumerate(header):
        cell_text(t.rows[0].cells[j], h, bold=True, size=size)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            cell_text(t.rows[i].cells[j], str(v), size=size)
    nrows, ncols = len(rows) + 1, len(header)
    for i in range(nrows):
        for j in range(ncols):
            c = t.cell(i, j)
            set_cell_border(c, left={"val": "nil"}, right={"val": "nil"},
                            insideV={"val": "nil"}, insideH={"val": "nil"},
                            top={"val": "single", "sz": 12, "color": "000000"} if i == 0 else {"val": "nil"},
                            bottom={"val": "single", "sz": 6, "color": "000000"} if i == 0
                            else ({"val": "single", "sz": 12, "color": "000000"} if i == nrows - 1
                                  else {"val": "nil"}))
    if widths:
        for j, w in enumerate(widths):
            for i in range(nrows):
                t.cell(i, j).width = Cm(w)
    for row in t.rows:
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
    if nrows <= 10:
        for i in range(nrows - 1):
            for c in t.rows[i].cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    else:
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    return t


def caption(doc, cn, en):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    r = p.add_run(cn)
    set_run_font(r, 9, bold=True)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(3)
    p2.paragraph_format.line_spacing = 1.0
    r2 = p2.add_run(en)
    set_run_font(r2, 8.5, bold=False, italic=False)
    return p, p2


def note_para(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text)
    set_run_font(r, 8, bold=False)


# ------------------------------------------------------------------
# 7. 具体表格内容
# ------------------------------------------------------------------
def table_data(name, fs, pt):
    def m(policy, metric):
        return float(fs[(fs.policy == policy) & (fs.metric == metric)].iloc[0]["mean"])

    def sd(policy, metric):
        return float(fs[(fs.policy == policy) & (fs.metric == metric)].iloc[0]["sd"])

    if name == "t_related":
        header = ["代表工作", "数据类型", "状态维度", "动作空间", "可解释性", "验证层级"]
        rows = [
            ["知识追踪（BKT/DKT）", "真实作答序列", "以技能掌握度为主", "无（仅预测）", "中（参数可读或黑箱）", "预测层"],
            ["支架干预研究", "课堂互动与小规模干预", "质性编码为主", "教师支持行为", "高（质性编码）", "干预层"],
            ["可解释决策（TREPAN 等）", "表格数据", "任务特征", "分类标签", "高（单树）", "模型层"],
            ["离线策略学习（CQL/BCQ）", "离线日志", "高维状态", "连续或离散动作", "低（策略网络）", "策略层"],
            ["本文 SDDTR", "仿真＋真实序列＋跨队列", "九维过程状态", "四级支持动作", "中（集成＋蒸馏）", "预测/决策/行为三层"],
        ]
        return header, rows, [3.1, 2.6, 2.2, 1.9, 2.4, 2.6], 8.0

    if name == "t_state":
        header = ["构念", "符号", "理论依据", "操作化方式", "本文证据"]
        rows = [
            ["能力", "x1", "个体差异与先备能力", "Beta 分布采样；真实数据以历史正确率估计", "特征重要性最高"],
            ["先验知识", "x2", "先备知识与迁移", "0.55×能力＋噪声；真实数据取首次成绩", "稳健的正向作用"],
            ["掌握度", "x3", "知识追踪与掌握学习", "阶段增益累积，截断于 [0,1]", "主要预测信号"],
            ["兴趣", "x4", "内在动机与投入", "Beta 分布；UCI 以学习时间与升学意愿映射", "中等贡献"],
            ["阶段修正难度", "x5", "认知负荷与任务特征", "基础难度加阶段偏移后截断", "高贡献"],
            ["疲劳", "x6", "认知负荷累积", "随阶段推进与失配累积", "高贡献"],
            ["阶段编号", "x7", "探究阶段依赖", "五阶段，取值 0—4", "中等贡献"],
            ["最近成败", "x8", "反馈与自我效能", "上一阶段是否成功", "中等贡献"],
            ["回退次数", "x9", "产出性失败与无效试错", "泊松计数，逐阶段累积", "边际贡献，为保守约束对象"],
        ]
        return header, rows, [2.1, 1.2, 3.3, 5.3, 2.9], 8.0

    if name == "t_real":
        rv = read_csv(os.path.join("..", "revision_v7", "real_sequence", "representation_validity.csv"))
        bkt = read_csv("bkt_results.csv").iloc[0]
        base = float(rv[rv.model == "state9_lgb"].iloc[0].auc_mean)
        rows = []
        spec = [("last_success_only", "仅最近成败"), ("mastery_only", "仅掌握度"),
                (None, "逐技能 BKT"), ("state9_lr", "九维＋逻辑回归"),
                ("state9_lgb", "九维＋LightGBM"), ("state15_lgb", "十五维＋LightGBM")]
        for key, zh in spec:
            if key is None:
                a, s = float(bkt.auc_mean), float(bkt.auc_std)
                acc, br = float(bkt.acc_mean), float(bkt.brier_mean)
            else:
                row = rv[rv.model == key].iloc[0]
                a, s = float(row.auc_mean), float(row.auc_sd)
                acc, br = float(row.acc_mean), float(row.brier_mean)
            rows.append([zh, f"{a:.3f}±{s:.3f}", f"{a - base:+.3f}", f"{acc:.3f}", f"{br:.3f}"])
        header = ["状态表征", "AUC（均值±标准差）", "ΔAUC", "准确率", "Brier"]
        return header, rows, [4.2, 3.6, 2.2, 2.4, 2.2], 8.5

    if name == "t_main":
        order = [("random", "随机"), ("fixed", "固定日程"), ("heuristic", "五阈值启发式"),
                 ("zpd_rule", "ZPD 规则"), ("zpd_hysteresis", "ZPD＋迟滞"),
                 ("zpd_hysteresis_tuned", "ZPD＋迟滞（网格调优）"),
                 ("shallow_tree", "浅层单树"), ("random_forest", "随机森林"),
                 ("no_profile", "无画像特征"),
                 ("no_feedback", "无反馈特征"), ("no_conservative", "无保守修正"),
                 ("strong_conservative", "强保守修正"), ("distilled_dt5", "蒸馏单树"),
                 ("mlp_blackbox", "黑箱 MLP"), ("BC", "同数据行为克隆（BC）"),
                 ("IQL", "离线 IQL"), ("SDDTR", "SDDTR"), ("oracle", "DVM 参照")]
        iq = read_csv("iql_v9.csv")
        iq = iq[iq.policy == "IQL"]
        im = dict(success=float(iq.success.mean()), reward=float(iq.reward.mean()),
                  time=float(iq.time.mean()), backtracks=float(iq.backtracks.mean()),
                  mastery=float(iq.mastery.mean()))
        bcx = read_csv("bc_v9.csv")
        bcx = bcx[bcx.policy == "BC"]
        bm = dict(success=float(bcx.success.mean()), reward=float(bcx.reward.mean()),
                  time=float(bcx.time.mean()), backtracks=float(bcx.backtracks.mean()),
                  mastery=float(bcx.mastery.mean()))
        header = ["策略", "回合成功率", "总收益", "总耗时", "回退次数", "最终掌握度"]
        tv = json.load(open(os.path.join(OU, "tuned_rule_v8.json"), encoding="utf-8"))
        th = tv["hysteresis"]
        tuned = dict(success=float(th["eval_success"]), reward=float(th["eval_reward"]),
                     time=float(th["eval_time"]), backtracks=float(th["eval_backtracks"]),
                     mastery=float(th["eval_mastery"]))
        rfj = json.load(open(os.path.join(OU, "rf_baseline_v8.json"), encoding="utf-8"))
        rf = dict(success=float(rfj["mean"]["success"]), reward=float(rfj["mean"]["reward"]),
                  time=float(rfj["mean"]["time"]), backtracks=float(rfj["mean"]["backtracks"]),
                  mastery=float(rfj["mean"]["mastery"]))
        rows = []
        for p, zh in order:
            if p == "zpd_hysteresis_tuned":
                v = tuned
            elif p == "IQL":
                v = im
            elif p == "BC":
                v = bm
            elif p == "random_forest":
                v = rf
            else:
                v = dict(success=m(p, "success"), reward=m(p, "reward"),
                         time=m(p, "time"), backtracks=m(p, "backtracks"),
                         mastery=m(p, "mastery"))
            rows.append([zh, f"{v['success']:.3f}", f"{v['reward']:.1f}", f"{v['time']:.1f}",
                         f"{v['backtracks']:.2f}", f"{v['mastery']:.3f}"])
        return header, rows, [3.8, 2.3, 2.3, 1.9, 1.9, 2.4], 8.0

    if name == "t_effects":
        order = [("zpd_hysteresis_tuned", "ZPD＋迟滞（网格调优）"),
                 ("zpd_hysteresis", "ZPD＋迟滞"), ("zpd_rule", "ZPD 规则"),
                 ("fixed", "固定日程"), ("heuristic", "五阈值启发式"),
                 ("no_profile", "无画像特征"), ("no_conservative", "无保守修正"),
                 ("random_forest", "随机森林"),
                 ("mlp_blackbox", "黑箱 MLP"), ("oracle", "DVM 参照"),
                 ("BC", "同数据行为克隆（BC）"), ("IQL", "离线 IQL")]
        ip = json.load(open(os.path.join(OU, "iql_paired_v9.json"), encoding="utf-8"))
        bpj = json.load(open(os.path.join(OU, "bc_paired_v9.json"), encoding="utf-8"))
        tv = json.load(open(os.path.join(OU, "tuned_rule_v8.json"), encoding="utf-8"))
        rfj = json.load(open(os.path.join(OU, "rf_baseline_v8.json"), encoding="utf-8"))
        th = tv["hysteresis"]
        stats = []
        for p, zh in order:
            if p == "zpd_hysteresis_tuned":
                ps, prr = th["paired_success"], th["paired_reward"]
                stats.append(dict(zh=zh, ds=-float(ps["mean_diff"]),
                                  dz=-float(ps["dz"]), rl=-float(prr["mean_diff"]),
                                  lo=-float(prr["ci_high"]), hi=-float(prr["ci_low"]),
                                  ps=float(ps["p"]), pr=float(prr["p"])))
            elif p == "random_forest":
                rs, rr2 = rfj["success"], rfj["reward"]
                stats.append(dict(zh=zh, ds=float(rs["diff_sddtr_minus_rf"]),
                                  dz=abs(float(rs["dz"])),
                                  rl=float(rr2["diff_sddtr_minus_rf"]),
                                  lo=-float(rr2["ci_high"]), hi=-float(rr2["ci_low"]),
                                  ps=float(rs["p"]), pr=float(rr2["p"])))
            elif p == "BC":
                stats.append(dict(zh=zh, ds=-float(bpj["success_diff"]),
                                  dz=abs(float(bpj["dz_success"])),
                                  rl=-float(bpj["reward_diff"]), lo=-float(bpj["reward_ci"][1]),
                                  hi=-float(bpj["reward_ci"][0]), ps=float(bpj["p_success"]),
                                  pr=float(bpj["p_reward"])))
            elif p == "IQL":
                stats.append(dict(zh=zh, ds=-float(ip["success_diff"]), dz=abs(float(ip["dz"])),
                                  rl=-float(ip["reward_diff"]), lo=-float(ip["reward_ci"][1]),
                                  hi=-float(ip["reward_ci"][0]), ps=float(ip["p"]),
                                  pr=float(ip["p_reward"])))
            else:
                sr = pt[(pt.metric == "episode_success") & (pt.baseline == p)].iloc[0]
                rr = pt[(pt.metric == "total_reward") & (pt.baseline == p)].iloc[0]
                stats.append(dict(zh=zh, ds=float(sr.mean_diff), dz=float(sr.cohens_dz),
                                  rl=float(rr.mean_diff), lo=float(rr.ci_low),
                                  hi=float(rr.ci_high), ps=float(sr.p), pr=float(rr.p)))
        ph_s = holm_adjust([s["ps"] for s in stats])
        ph_r = holm_adjust([s["pr"] for s in stats])
        header = ["对照策略", "Δ成功率（百分点）", "Cohen's dz", "Δ收益 95% CI",
                  "p（成功率，Holm）", "p（收益，Holm）"]
        rows = []
        for s, hs, hr in zip(stats, ph_s, ph_r):
            ps = "p<0.001" if hs < 0.001 else f"{hs:.3f}"
            pr = "p<0.001" if hr < 0.001 else f"{hr:.3f}"
            rows.append([s["zh"], f"{s['ds'] * 100:+.2f}", f"{s['dz']:.2f}",
                         f"[{s['lo']:.1f}, {s['hi']:.1f}]", ps, pr])
        return header, rows, [4.2, 2.4, 1.8, 2.4, 2.1, 1.9], 8.0

    if name == "t_ablation":
        order = [("SDDTR", "完整模型"), ("no_profile", "去掉画像特征"),
                 ("no_feedback", "去掉反馈特征"), ("no_conservative", "去掉保守修正"),
                 ("strong_conservative", "强保守修正"), ("distilled_dt5", "蒸馏单树"),
                 ("shallow_tree", "浅层单树")]
        header = ["变体", "回合成功率", "总收益", "Δ成功率（vs 完整）"]
        b = m("SDDTR", "success")
        rows = [[zh, f"{m(p,'success'):.3f}", f"{m(p,'reward'):.1f}", f"{(m(p,'success')-b)*100:+.2f}"]
                for p, zh in order]
        return header, rows, [4.4, 3.2, 3.2, 3.6], 8.5

    if name == "t_rules":
        rr = read_csv("distilled_top_rules.csv").head(8)
        header = ["规则条件（叶节点路径）", "动作", "覆盖率", "叶内集成一致率"]
        rows = [[str(r.conditions).replace("<=", "≤").replace(">=", "≥"),
                 f"{int(r.action)} {r.action_zh}",
                 f"{float(r.coverage)*100:.1f}%", f"{float(r.ensemble_agreement):.2f}"]
                for r in rr.itertuples(index=False)]
        return header, rows, [8.9, 2.2, 1.5, 2.2], 7.6

    if name == "t_robust":
        rb = read_csv("robustness_v8.csv").set_index("policy")
        it = read_csv("iql_transfer_summary_v9.csv").set_index("env")
        order = [("fixed", "固定日程"), ("heuristic", "五阈值"), ("zpd_hysteresis", "ZPD＋迟滞"),
                 ("no_conservative", "无保守修正"), ("IQL", "离线 IQL"),
                 ("mlp_blackbox", "黑箱 MLP"),
                 ("distilled_dt5", "蒸馏单树"), ("SDDTR", "SDDTR"), ("oracle", "DVM")]
        header = ["策略", "标准", "弱支架", "理想漂移", "难度加剧", "难度加剧衰减"]
        rows = []
        for p, zh in order:
            if p == "IQL":
                std = float(it.loc["standard", "reward"])
                hard = float(it.loc["harder", "reward"])
                rows.append([zh, f"{std:.1f}", f"{float(it.loc['undersupport', 'reward']):.1f}",
                             f"{float(it.loc['shifted_ideal', 'reward']):.1f}",
                             f"{hard:.1f}", f"{(1 - hard / std) * 100:.1f}%"])
                continue
            if p not in rb.index:
                continue
            rows.append([zh, f"{rb.loc[p,'standard']:.1f}", f"{rb.loc[p,'undersupport']:.1f}",
                         f"{rb.loc[p,'shifted_ideal']:.1f}", f"{rb.loc[p,'harder']:.1f}",
                         f"{float(rb.loc[p,'decay_harder'])*100:.1f}%"])
        return header, rows, [3.2, 2.1, 2.1, 2.3, 2.3, 2.6], 8.2

    if name == "t_params":
        header = ["参数群", "取值", "说明"]
        rows = [
            ["理想动作权重", "能力 1.55，先验 1.00，掌握度 2.20，兴趣 0.65，难度 −1.60，疲劳 −1.00，阶段 0.15，最近成败 0.35，回退 −0.15，偏置 −0.35", "用于式（1）的动作标签"],
            ["信念成功系数", "匹配 2.7，掌握度 1.1，能力 0.9，兴趣 0.6，难度 −1.5，疲劳 −0.9，阶段 −0.15", "用于式（3）与 DVM"],
            ["仿真成功系数", "匹配 2.6，掌握度 1.2，能力 0.9，兴趣 0.6，难度 −1.6，疲劳 −0.9，阶段 −0.12", "与信念模型刻意不同"],
            ["增益系数", "基础 0.04，匹配 0.10，能力 0.05，兴趣 0.03，成功 0.03，难度 −0.04，疲劳 −0.03", "截断于 [−0.02, 0.20]"],
            ["时间系数", "基础 6.0，失配 2.2，难度 1.3，疲劳 1.0，动作 0.35", "单位：分钟"],
            ["回退系数", "基础 0.20，失配 1.80，难度 0.80，掌握度 −0.50", "泊松期望"],
            ["奖励权重", "成功 100，增益 120，时间 −3.5，回退 −10，失败 −15，回合奖励 40", "回合成功：成功≥4 且掌握度≥0.68"],
            ["阶段偏移", "0.00，0.08，0.18，0.12，−0.02", "作用于阶段修正难度"],
        ]
        return header, rows, [2.6, 8.6, 3.6], 8.0

    if name == "t_rules_all":
        rr = read_csv("distilled_top_rules.csv")
        ra = read_csv("rules_audit_v9.csv").set_index("node")
        header = ["节点", "规则条件（叶节点路径）", "动作", "覆盖率", "一致率", "过渡带"]
        rows = [[str(int(r.rule_id)),
                 str(r.conditions).replace("<=", "≤").replace(">=", "≥"),
                 f"{int(r.action)} {r.action_zh}",
                 f"{float(r.coverage)*100:.1f}%", f"{float(r.ensemble_agreement):.2f}",
                 "是" if bool(ra.loc[int(r.rule_id), "in_transition_band"]) else "—"]
                for r in rr.itertuples(index=False)]
        return header, rows, [1.0, 8.6, 1.7, 1.3, 1.3, 1.4], 7.2

    if name == "t_guard":
        g = read_csv("guardrail_scan_real.csv")
        g = g[g.policy == "SDDTR"]
        header = ["掌握度阈值", "回退阈值", "高风险状态数", "干预前放手数（%）",
                  "95% CI（%）", "干预后放手数（%）", "95% CI（%）"]
        rows = []
        for r in g.itertuples(index=False):
            rows.append([f"{float(r.mthr):.1f}", str(int(r.bthr)),
                         f"{int(r.risky_n):,}".replace(",", " "),
                         f"{int(r.chal_before)}（{float(r.rate_before) * 100:.3f}）",
                         f"[{float(r.ba_lo) * 100:.3f}, {float(r.ba_hi) * 100:.3f}]",
                         f"{int(r.chal_after)}（{float(r.rate_after) * 100:.3f}）",
                         f"[{float(r.aa_lo) * 100:.3f}, {float(r.aa_hi) * 100:.3f}]"])
        return header, rows, [1.6, 1.4, 2.2, 2.4, 2.4, 2.4, 2.4], 7.4

    if name == "t_depth":
        d = read_csv("distill_depth_summary_v9.csv").sort_values("depth")
        header = ["深度", "叶节点数", "平均规则长度", "保真度", "成功率", "总收益",
                  "成功率损失（pp）", "收益损失（%）"]
        rows = [[str(int(float(r.depth))), f"{float(r.leaves):.1f}", f"{float(r.mean_rule_len):.1f}",
                 f"{float(r.fidelity):.3f}", f"{float(r.success):.3f}", f"{float(r.reward):.1f}",
                 f"{float(r.succ_loss_pp):.1f}", f"{float(r.reward_loss_pct):.1f}"]
                for r in d.itertuples(index=False)]
        return header, rows, [1.1, 1.6, 2.2, 1.6, 1.7, 1.8, 2.3, 2.2], 7.8

    if name == "t_second":
        d = read_csv("second_task_summary.csv").sort_values("depth")
        sm = json.load(open(os.path.join(OU, "second_task_meta.json"), encoding="utf-8"))
        header = ["深度", "叶节点数", "平均规则长度", "保真度", "成功率", "总收益",
                  "成功率损失（pp）", "收益损失（%）"]
        rows = [["整合（参照）", "—", "—", "1.000", fmt(float(sm["ensemble_success"])),
                 f"{float(sm['ensemble_reward']):.1f}", "0.0", "0.0"]]
        rows += [[str(int(float(r.depth))), f"{float(r.leaves):.1f}", f"{float(r.mean_rule_len):.1f}",
                  f"{float(r.fidelity):.3f}", f"{float(r.success):.3f}", f"{float(r.reward):.1f}",
                  f"{float(r.succ_loss_pp):.1f}", f"{float(r.reward_loss_pct):.1f}"]
                 for r in d.itertuples(index=False)]
        return header, rows, [1.6, 1.6, 2.2, 1.6, 1.7, 1.8, 2.3, 2.2], 7.8

    if name == "t_scan":
        meta = json.load(open(os.path.join(OU, "action_scan_meta.json"), encoding="utf-8"))
        header = ["匹配度系数", "SDDTR 成功率", "ZPD＋迟滞成功率", "Δ成功率（pp）",
                  "MLP 成功率", "DVM 成功率", "标签打乱成功率"]
        rows = [[f"{float(r['coef']):.1f}", fmt(float(r["sddtr_success"])),
                 fmt(float(r["rule_success"])), f"{float(r['delta_success_pp']):+.2f}",
                 fmt(float(r["mlp_success"])), fmt(float(r["dvm_success"])),
                 fmt(float(r["shuffled_success"]))] for r in meta]
        return header, rows, [2.0, 2.3, 2.5, 2.2, 2.0, 2.0, 2.4], 7.8

    if name == "t_hetero":
        meta = json.load(open(os.path.join(OU, "hetero_meta.json"), encoding="utf-8"))
        raw = read_csv("hetero_raw.csv")
        std = raw[raw.env == "standard"].groupby("policy")[["success", "reward"]].mean()
        zh = {"probit": "成功函数改为 probit",
              "multiplicative": "掌握度改为乘性更新", "neg_binomial": "回退改为负二项"}
        header = ["环境", "收益排序 Spearman", "SDDTR 收益", "ZPD＋迟滞收益",
                  "Δ收益（SDDTR−规则）", "配对 p"]
        rows = [["标准环境（参照）", "1.000",
                 f"{float(std.loc['SDDTR', 'reward']):.1f}",
                 f"{float(std.loc['rule', 'reward']):.1f}",
                 f"{float(std.loc['SDDTR', 'reward'] - std.loc['rule', 'reward']):+.1f}",
                 "—"]]
        for r in meta:
            rows.append([zh.get(r["env"], r["env"]), f"{float(r['spearman_rank_mean']):.3f}",
                         f"{float(r['sddtr_reward']):.1f}", f"{float(r['rule_reward']):.1f}",
                         f"{float(r['delta_reward']):+.1f}",
                         "<0.001" if float(r["p_reward"]) < 0.001 else f"{float(r['p_reward']):.3f}"])
        return header, rows, [4.6, 2.6, 2.1, 2.4, 2.8, 1.6], 7.6

    if name == "t_calibrated":
        c = read_csv("calibrated_summary_v9.csv").copy()
        it = read_csv("iql_transfer_summary_v9.csv").set_index("env")
        c = pd.concat([c, pd.DataFrame([dict(
            policy="IQL", success=float(it.loc["calibrated", "success"]),
            reward=float(it.loc["calibrated", "reward"]),
            time=float(it.loc["calibrated", "time"]),
            backtracks=float(it.loc["calibrated", "backtracks"]))])], ignore_index=True)
        c = c.sort_values("reward", ascending=False)
        zhmap = {"random": "随机", "fixed": "固定日程", "heuristic": "五阈值启发式",
                 "zpd_rule": "ZPD 规则", "zpd_hysteresis": "ZPD＋迟滞",
                 "heuristic_q": "五阈值（分位阈值）", "zpd_q_rule": "ZPD 规则（分位阈值）",
                 "zpd_q_hysteresis": "ZPD＋迟滞（分位阈值）",
                 "shallow_tree": "浅层单树", "no_profile": "无画像特征",
                 "no_feedback": "无反馈特征", "no_conservative": "无保守修正",
                 "strong_conservative": "强保守修正", "distilled_dt5": "蒸馏单树",
                 "mlp_blackbox": "黑箱 MLP", "IQL": "离线 IQL",
                 "SDDTR": "SDDTR", "oracle": "DVM 参照"}
        header = ["策略", "回合成功率", "总收益", "总耗时", "回退次数"]
        rows = [[zhmap.get(r.policy, r.policy), f"{float(r.success):.3f}",
                 f"{float(r.reward):.1f}", f"{float(r.time):.1f}", f"{float(r.backtracks):.2f}"]
                for r in c.itertuples(index=False)]
        return header, rows, [4.0, 3.0, 3.0, 2.5, 2.5], 8.0

    if name == "t_rule_actions":
        c = read_csv("calibrated_summary_v9.csv").set_index("policy")
        order = [("zpd_rule", "ZPD 规则（原阈值 0.35/0.55/0.75）"),
                 ("zpd_q_rule", "ZPD 规则（分位阈值）"),
                 ("zpd_hysteresis", "ZPD＋迟滞（原阈值）"),
                 ("zpd_q_hysteresis", "ZPD＋迟滞（分位阈值）"),
                 ("heuristic", "五阈值（原阈值 0.25/0.45/0.70）"),
                 ("heuristic_q", "五阈值（分位阈值）")]
        header = ["规则策略", "动作 0", "动作 1", "动作 2", "动作 3", "回合成功率"]
        rows = [[zh,
                 f"{float(c.loc[p, 'share0']) * 100:.1f}%",
                 f"{float(c.loc[p, 'share1']) * 100:.1f}%",
                 f"{float(c.loc[p, 'share2']) * 100:.1f}%",
                 f"{float(c.loc[p, 'share3']) * 100:.1f}%",
                 f"{float(c.loc[p, 'success']):.3f}"]
                for p, zh in order if p in c.index]
        return header, rows, [5.6, 1.8, 1.8, 1.8, 1.8, 2.2], 8.4

    if name == "t_calib_risk":
        cs = read_csv("calibrated_summary_v9.csv").set_index("policy")
        header = ["策略", "回合成功率", "总收益", "高风险决策数", "放手数",
                  "放手率（%）", "Clopper–Pearson 95% CI（%）"]
        rows = []
        for pol, zh in (("SDDTR", "SDDTR（保守修正）"), ("no_conservative", "无保守修正")):
            n, k, r, lo, hi = pooled_risk(pol)
            rows.append([zh, f"{float(cs.loc[pol, 'success']):.3f}",
                         f"{float(cs.loc[pol, 'reward']):.1f}",
                         f"{n:,}".replace(",", " "), str(k),
                         f"{r * 100:.3f}",
                         f"[{lo * 100:.3f}, {hi * 100:.3f}]"])
        return header, rows, [3.3, 1.9, 1.7, 2.0, 1.4, 1.8, 2.7], 7.6

    if name == "t_tuned":
        cv = read_csv("calibrated_v9.csv")
        ev = cv[cv.seed.isin(range(10, 20))]
        sd = ev[ev.policy == "SDDTR"].set_index("seed").sort_index()
        tu = json.load(open(os.path.join(OU, "tuned_rule_v9.json"), encoding="utf-8"))

        def pcell(pol):
            g = ev[ev.policy == pol].set_index("seed").sort_index()
            out = []
            for x, y in ((g.reward, sd.reward), (g.success, sd.success)):
                p = float(ttest_rel(x, y).pvalue)
                out.append("<0.001" if p < 0.001 else f"{p:.3f}")
            return out

        base = ev.groupby("policy").agg(success=("success", "mean"),
                                        reward=("reward", "mean"))
        pr_z, ps_z = pcell("zpd_rule")
        pr_q, ps_q = pcell("zpd_q_rule")
        header = ["策略", "掌握度阈值（t1/t2/t3）", "回合成功率", "总收益",
                  "p（收益）", "p（成功率）"]
        rows = [
            ["SDDTR", "—", f"{float(base.loc['SDDTR', 'success']):.3f}",
             f"{float(base.loc['SDDTR', 'reward']):.1f}", "—", "—"],
            ["ZPD 规则（原阈值）", "0.35/0.55/0.75",
             f"{float(base.loc['zpd_rule', 'success']):.3f}",
             f"{float(base.loc['zpd_rule', 'reward']):.1f}", pr_z, ps_z],
            ["ZPD 规则（分位阈值）", "0.46/0.59/0.76",
             f"{float(base.loc['zpd_q_rule', 'success']):.3f}",
             f"{float(base.loc['zpd_q_rule', 'reward']):.1f}", pr_q, ps_q],
            ["ZPD 规则（网格调优）",
             f"{tu['tune']['t1']:.2f}/{tu['tune']['t2']:.2f}/{tu['tune']['t3']:.2f}",
             f"{float(tu['eval_success']):.3f}", f"{float(tu['eval_reward']):.1f}",
             f"{float(tu['paired_p_reward']):.3f}",
             f"{float(tu['paired_p_success']):.3f}"],
        ]
        return header, rows, [4.0, 3.0, 2.0, 1.9, 1.8, 2.0], 7.8

    if name == "t_reward":
        rd = json.load(open(os.path.join(OU, "reward_decomp_v8.json"), encoding="utf-8"))
        comp = rd["components"]
        comps = ["success", "gain", "time", "backtrack", "failure", "bonus"]
        order = [("fixed", "固定日程"), ("zpd_hysteresis", "ZPD＋迟滞"),
                 ("shallow_tree", "浅层单树"), ("mlp_blackbox", "黑箱 MLP"),
                 ("SDDTR", "SDDTR"), ("oracle", "DVM 参照")]
        header = ["策略", "成功", "增益", "时间", "回退", "失败", "回合奖励", "合计"]
        rows = [[zh] + [f"{float(comp[p][c]):.1f}" for c in comps]
                + [f"{float(comp[p]['total']):.1f}"] for p, zh in order]
        return header, rows, [3.0, 1.9, 1.9, 1.9, 1.7, 1.7, 2.0, 1.9], 7.6

    if name == "t_proxy":
        pu = json.load(open(os.path.join(OU, "uci_proxy_sensitivity_v8.json"),
                            encoding="utf-8"))
        order = [("baseline", "当前映射"), ("fat_no_alc", "疲劳去饮酒项"),
                 ("fat_abs_only", "疲劳仅用缺勤"), ("abil_prior", "能力改用首次成绩"),
                 ("abil_pedu", "能力仅用父母教育"),
                 ("combined", "首考能力＋去饮酒疲劳")]
        header = ["映射变体", "动作—掌握度 ρ（葡 / 数）", "增量 ΔAUC（葡 / 数）",
                  "能力—G3 ρ（葡 / 数）", "疲劳—G3 ρ（葡 / 数）"]
        rows = []
        for p, zh in order:
            a, b = pu["POR"][p], pu["MAT"][p]
            rows.append([zh,
                         f"{a['action_mastery_rho']:.3f} / {b['action_mastery_rho']:.3f}",
                         f"{a['incremental']['delta']:+.3f} / {b['incremental']['delta']:+.3f}",
                         f"{a['proxy_outcome']['ability']['rho']:+.2f} / "
                         f"{b['proxy_outcome']['ability']['rho']:+.2f}",
                         f"{a['proxy_outcome']['fatigue']['rho']:+.2f} / "
                         f"{b['proxy_outcome']['fatigue']['rho']:+.2f}"])
        return header, rows, [4.1, 2.7, 2.6, 2.8, 2.8], 7.6

    if name == "t_props":
        a = json.load(open(os.path.join(OU, "rules_audit_v9.json"), encoding="utf-8"))
        dd = read_csv("distill_depth_summary_v9.csv").set_index("depth")
        base_s = m("SDDTR", "success")
        d5_loss = (m("distilled_dt5", "success") - base_s) * 100
        d7 = dd.loc[7.0]
        d7_loss = -float(d7.succ_loss_pp)
        g = read_csv("guardrail_scan_real.csv")
        g = g[g.policy == "SDDTR"]
        gdef = g[(g.mthr == 0.5) & (g.bthr == 2)].iloc[0]
        gmax = g[g.bthr == 0].sort_values("mthr").iloc[-1]
        ccal = read_csv("calibrated_summary_v9.csv").set_index("policy")
        nc_gap = (float(ccal.loc["no_conservative", "success"]) -
                  float(ccal.loc["SDDTR", "success"])) * 100
        _, _, r_nc, _, _ = pooled_risk("no_conservative")
        _, _, r_sd, _, _ = pooled_risk("SDDTR")
        header = ["命题", "检验方式", "关键结果", "判定与边界"]
        rows = [
            ["P1 多维状态优于单维与经典 KT", "真实序列 AUC（5 次重复配对）",
             "0.750 对 0.688（仅掌握度）与 0.679（逐技能 BKT）",
             "支持（仅预测效度，非教学效果）"],
            ["P2 保守约束压缩尾部风险且不损平均收益", "消融、护栏、12 组阈值扫描与校准仿真",
             f"默认阈值 0.5/2 下放手数 {int(gdef.chal_before)}→0；12 组干预后均为 0；"
             f"校准环境中无修正成功率反高 {nc_gap:.1f} pp，但放手率 "
             f"{r_nc * 100:.2f}% 对 {r_sd * 100:.2f}%（表 A12）",
             "支持；校准环境中表现为平均收益换尾部安全（护栏独立成立）"],
            ["P3 蒸馏树在可读深度内保持部分保真", "一致率、深度扫描与第二任务复现",
             f"深度 5：一致率 {float(a['exact_fidelity']):.3f}，成功率 {d5_loss:+.2f} pp；"
             f"深度 7：{float(d7.fidelity):.3f}，{d7_loss:+.1f} pp；"
             f"三阶段任务深度 4 损失 {float(read_csv('second_task_summary.csv').query('depth==4').iloc[0].succ_loss_pp):.1f} pp",
             "部分支持（跨任务方向复现，幅度与折点未复现）"],
            ["P4 可审计性随状态区域变化", "逐叶一致率与过渡带审计",
             f"过渡带 {float(a['agree_in_band']):.3f} 对 {float(a['agree_out_band']):.3f}；"
             f"低于 0.60 的叶节点 {float(a['frac_below_060_in_band']) * 100:.1f}% 对 "
             f"{float(a['frac_below_060_out_band']) * 100:.1f}%",
             "部分支持（差异温和，逐叶审计不可替代）"],
        ]
        return header, rows, [3.2, 2.8, 5.6, 3.2], 7.2

    if name == "t_uci_map":
        header = ["状态变量", "原始字段与映射", "说明"]
        rows = [
            ["能力 x1", "0.3＋0.4·(年龄−15)/7＋0.3·(父母教育年限/8)", "截断至 [0.05, 0.95]"],
            ["先验 x2", "G1/20", "截断至 [0.05, 0.95]"],
            ["掌握度 x3", "阶段成绩/20（G1、G2、G3 对应三阶段）", "即 m_t"],
            ["兴趣 x4", "0.3＋0.4·(学习时间−1)/3＋0.3·1[期望升学]", "截断至 [0.1, 0.95]"],
            ["难度 x5", "0.48＋0.1·(1−兴趣)＋0.05·(1−能力)＋N(0, 0.03)", "截断至 [0.1, 0.9]"],
            ["疲劳 x6", "0.15·缺勤/30＋0.35·(5−健康)/4＋0.15·(工作日饮酒＋周末饮酒)/10＋0.03t＋0.05·(1−上次成功)", "截断至 [0, 1]"],
            ["阶段编号 x7", "0、1、2 分别对应 G1、G2、G3", "三次成绩为三阶段"],
            ["最近成败 x8", "1[当前成绩≥上一阶段成绩]", "第一阶段取 1"],
            ["回退 x9", "失败科目数（截断至 4）＋成绩下降次数", "逐阶段累积"],
        ]
        return header, rows, [2.6, 7.6, 4.4], 8.0

    raise KeyError(name)


# ------------------------------------------------------------------
# 8. 图
# ------------------------------------------------------------------
FIG_SPEC = {
    "fig_pipeline": ("fig_pipeline.png", "图 1　SDDTR 的推理流程",
                     "Figure 1　Inference pipeline of SDDTR", 15.2),
    "fig_real": ("fig_real_auc.png", "图 A4　真实序列上不同状态表征的预测效度",
                 "Figure A4　Predictive validity of state representations on real sequences", 14.6),
    "fig_policy": ("fig_policy.png", "图 2　标准环境下各策略的回合成功率（20 个种子）",
                   "Figure 2　Episode success rate of policies in the standard environment (20 seeds)", 12.5),
    "fig_risk": ("fig_risk.png", "图 A1　护栏的阈值敏感性与收益代价",
                 "Figure A1　Threshold sensitivity and reward cost of the guardrail", 14.6),
    "fig_tree": ("distilled_tree.png", "图 A2　蒸馏树前两层结构概览（全部 32 条叶规则见表 A10）",
                 "Figure A2　Top-two-level overview of the distilled tree (all 32 leaf rules in Table A10)", 15.4),
    "fig_depth": ("fig_depth.png", "图 A3　蒸馏深度、保真度与性能的权衡",
                  "Figure A3　Trade-off among distillation depth, fidelity, and performance", 14.0),
    "fig_robust": ("fig_robust.png", "图 A5　四种环境下各策略的总收益",
                   "Figure A5　Total reward of policies across four environments", 14.8),
    "fig_both": ("fig_both_depth.png", "图 A6　两个任务的保真度—成功率曲线与审计成本",
                 "Figure A6　Fidelity–success curves of the two tasks and audit cost", 15.2),
    "fig_scan": ("fig_scan.png", "图 A7　动作效应扫描：增量与绝对水平随匹配度系数的变化",
                 "Figure A7　Action-effect scan: increments and absolute levels "
                 "versus the match coefficient", 15.4),
}


def add_figure(doc, key):
    fn, cn, en, width = FIG_SPEC[key]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG, fn), width=Cm(width))
    caption(doc, cn, en)


TABLE_CAPTION = {
    "t_real": ("表 A19　真实序列上的下一题预测效度", "Table A19　Next-item predictive validity on real sequences"),
    "t_main": ("表 1　标准环境下的策略比较（20 个种子均值）",
               "Table 1　Policy comparison in the standard environment (mean of 20 seeds)"),
    "t_ablation": ("表 A20　消融结果（20 个种子均值）", "Table A20　Ablation results (mean of 20 seeds)"),
    "t_props": ("表 A21　命题—证据对照", "Table A21　Proposition–evidence mapping"),
    "t_state": ("表 A1　九维状态的理论映射", "Table A1　Theoretical mapping of the nine state variables"),
    "t_params": ("表 A2　仿真环境主要参数", "Table A2　Main parameters of the simulation environment"),
    "t_uci_map": ("表 A3　UCI 两队列的状态映射规则",
                  "Table A3　State mapping rules for the two UCI cohorts"),
    "t_related": ("表 A4　与代表工作的对比", "Table A4　Comparison with representative work"),
    "t_effects": ("表 A5　关键对照的效应量与 Holm 校正显著性",
                  "Table A5　Effect sizes and Holm-adjusted significance for key comparisons"),
    "t_guard": ("表 A6　真实状态上的阈值剂量—反应（12 组配置）",
                "Table A6　Threshold dose–response on real states (12 configurations)"),
    "t_depth": ("表 A7　蒸馏深度、保真度与性能的权衡（20 个种子均值）",
                "Table A7　Distillation depth–fidelity–performance trade-off (mean of 20 seeds)"),
    "t_robust": ("表 A8　跨环境稳健性（20 个种子均值）",
                 "Table A8　Robustness across environments (mean of 20 seeds)"),
    "t_calibrated": ("表 A9　ASSISTments 校准仿真中的策略比较（18 种策略，20 个种子均值）",
                     "Table A9　Policy comparison in the ASSISTments-calibrated simulation "
                     "(18 policies, mean of 20 seeds)"),
    "t_rules": ("表 8　蒸馏树的高覆盖规则", "Table 8　High-coverage rules of the distilled tree"),
    "t_rules_all": ("表 A10　蒸馏树全部 32 条叶规则",
                    "Table A10　All 32 leaf rules of the distilled tree"),
    "t_rule_actions": ("表 A11　校准仿真中规则策略的动作分布",
                       "Table A11　Action distributions of rule policies in the calibrated simulation"),
    "t_calib_risk": ("表 A12　校准仿真中保守修正前后的高风险放手（20 个种子合并）",
                     "Table A12　High-risk hands-off before and after conservative correction "
                     "in the calibrated simulation (20 seeds pooled)"),
    "t_tuned": ("表 A13　校准环境中 ZPD 规则的阈值调优（留出种子 10—19）",
                "Table A13　Threshold tuning of the ZPD rule in the calibrated environment "
                "(held-out seeds 10–19)"),
    "t_reward": ("表 A14　奖励分量分解（标准环境，5 个种子均值）",
                 "Table A14　Reward component decomposition in the standard environment "
                 "(mean of 5 seeds)"),
    "t_proxy": ("表 A15　UCI 代理映射的构念效度敏感性",
                "Table A15　Construct-validity sensitivity of the UCI proxy mapping"),
    "t_second": ("表 A16　第二任务（三阶段数学建模）的蒸馏深度扫描（20 个种子均值）",
                 "Table A16　Distillation-depth scan on the second task "
                 "(three-stage mathematical modeling, mean of 20 seeds)"),
    "t_scan": ("表 A17　动作效应扫描与零效应负对照（20 个种子均值）",
               "Table A17　Action-effect scan and zero-effect negative control "
               "(mean of 20 seeds)"),
    "t_hetero": ("表 A18　异结构环境下的策略排序与关键差异（20 个种子均值）",
                 "Table A18　Policy ranking and key differences under hetero-structured "
                 "environments (mean of 20 seeds)"),
}


# ------------------------------------------------------------------
# 9. 参考文献
# ------------------------------------------------------------------
def add_numbering(doc):
    numbering = doc.part.numbering_part.element
    abs_el = OxmlElement("w:abstractNum")
    abs_el.set(qn("w:abstractNumId"), "90")
    for tag, val in [("w:multiLevelType", "hybridMultilevel")]:
        el = OxmlElement(tag); el.set(qn("w:val"), val); abs_el.append(el)
    lvl = OxmlElement("w:lvl"); lvl.set(qn("w:ilvl"), "0")
    for tag, val in [("w:start", "1"), ("w:numFmt", "decimal"), ("w:lvlText", "[%1]")]:
        el = OxmlElement(tag); el.set(qn("w:val"), val); lvl.append(el)
    jc = OxmlElement("w:lvlJc"); jc.set(qn("w:val"), "left"); lvl.append(jc)
    ppr = OxmlElement("w:pPr")
    ind = OxmlElement("w:ind"); ind.set(qn("w:left"), "480"); ind.set(qn("w:hanging"), "480")
    ppr.append(ind); lvl.append(ppr)
    abs_el.append(lvl)
    # OOXML 要求所有 abstractNum 位于 w:num 之前
    first_num = numbering.find(qn("w:num"))
    if first_num is not None:
        first_num.addprevious(abs_el)
    else:
        numbering.append(abs_el)
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), "90")
    ai = OxmlElement("w:abstractNumId"); ai.set(qn("w:val"), "90")
    num.append(ai)
    numbering.append(num)


def add_reference(doc, num, text, bm_id):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.15
    pf.space_before = Pt(0)
    pf.space_after = Pt(1)
    ppr = p._p.get_or_add_pPr()
    numpr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), "0")
    nid = OxmlElement("w:numId"); nid.set(qn("w:val"), "90")
    numpr.append(ilvl); numpr.append(nid); ppr.append(numpr)
    bs = OxmlElement("w:bookmarkStart"); bs.set(qn("w:id"), str(bm_id)); bs.set(qn("w:name"), f"ref_{num:03d}")
    p._p.append(bs)
    r = p.add_run(text)
    set_run_font(r, 9)
    be = OxmlElement("w:bookmarkEnd"); be.set(qn("w:id"), str(bm_id))
    p._p.append(be)


# ------------------------------------------------------------------
# 10. 主流程
# ------------------------------------------------------------------
MAIN_DOCX = os.path.join(PAPER, "SDDTR_B类修订稿_v1.docx")
PLAIN_DOCX = os.path.join(PAPER, "面向科学探究的自适应支架决策_普通Word版.docx")

# 普通版略去的投稿要素（纯论文正文）
PLAIN_TRIM = ("**作者贡献", "**基金项目", "**收稿日期")

_math_cache.clear()


def build(plain, blocks, tokens, refs, order, refmap, fs, pt):
    _math_cache.clear()
    doc = setup_doc()
    add_numbering(doc)
    add_page_number(doc)

    eq_no = 0
    table_marker_order = []

    for kind, payload in blocks:
        if kind == "h1":
            heading(doc, fill(payload, tokens), 1)
            author_para(doc, CN_AUTHOR_ITEMS, 10.5, 6, 2)
            meta_para(doc, CN_AFFIL, 9, 0, 10)
        elif kind == "h2":
            heading(doc, fill(payload, tokens), 2)
        elif kind == "h3":
            heading(doc, fill(payload, tokens), 3)
        elif kind == "h4":
            heading(doc, fill(payload, tokens), 4)
        elif kind == "eq":
            eq_no += 1
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(3); pf.space_after = Pt(3)
            pf.line_spacing = 1.0
            pf.tab_stops.add_tab_stop(Cm(7.3), WD_TAB_ALIGNMENT.CENTER)
            pf.tab_stops.add_tab_stop(Cm(14.6), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run().add_tab()
            p._p.append(latex_to_omml(payload))
            p.add_run().add_tab()
            r = p.add_run(f"（{eq_no}）")
            set_run_font(r, 10.5)
        elif kind == "p":
            txt = fill(payload, tokens)
            if txt.startswith(PLAIN_TRIM):
                if plain:
                    continue
                p = doc.add_paragraph()
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_before = Pt(2)
                add_inline(p, txt, tokens, refmap, size=10.5)
                continue
            if txt.startswith("**利益冲突") or txt.startswith("**数据可用性"):
                p = doc.add_paragraph()
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_before = Pt(2)
                add_inline(p, txt, tokens, refmap, size=10.5)
                continue
            if txt.startswith("**Abstract"):
                p_en = doc.add_paragraph()
                p_en.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_en.paragraph_format.space_before = Pt(12)
                p_en.paragraph_format.space_after = Pt(4)
                p_en.paragraph_format.line_spacing = 1.2
                r_en = p_en.add_run(EN_TITLE)
                set_run_font(r_en, 12, bold=True)
                author_para(doc, EN_AUTHOR_ITEMS, 10.5, 2, 2)
                meta_para(doc, EN_AFFIL, 8.5, 0, 6)
            p = body_para(doc)
            add_inline(p, txt, tokens, refmap, size=10.5)
            if txt.startswith("**关键词") and not plain:
                p_clc = doc.add_paragraph()
                pf = p_clc.paragraph_format
                pf.space_before = Pt(4)
                pf.space_after = Pt(10)
                pf.line_spacing = 1.2
                r_clc = p_clc.add_run(CLC_LINE)
                set_run_font(r_clc, 9)
        elif kind == "table":
            name = payload
            table_marker_order.append(name)
            cn, en = TABLE_CAPTION[name]
            pcap, pcap2 = caption(doc, cn, en)
            pcap.paragraph_format.keep_with_next = True
            pcap2.paragraph_format.keep_with_next = True
            header, rows, widths, size = table_data(name, fs, pt)
            three_line_table(doc, header, rows, widths, size)
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            if name == "t_main":
                _tv = json.load(open(os.path.join(OU, "tuned_rule_v8.json"),
                                     encoding="utf-8"))
                _b = _tv["hysteresis"]["best"]
                note_para(doc, "注：ZPD＋迟滞（网格调优）的阈值（%.2f/%.2f/%.2f）在 0—9 号种子按"
                               "平均回合收益选出，行内数值为 10—19 号留出种子的均值，与 SDDTR 的"
                               "配对检验亦在该区间完成（表 A5）；其余策略为 20 个种子均值。"
                               "同数据行为克隆（BC）与离线 IQL 使用同一批 DVM ε-贪心轨迹，"
                               "BC 只用动作标签。" % (_b["t1"], _b["t2"], _b["t3"]))
            elif name == "t_ablation":
                note_para(doc, "注：无交互项变体为 5 个种子的补充消融（成功率 0.9266），未纳入本表。"
                               "置信区间为均值差的 BCa 95% CI。")
            elif name == "t_effects":
                note_para(doc, "注：Δ成功率与 Δ收益均为 SDDTR 减对照策略的均值差；收益差的正值表示 "
                               "SDDTR 更高。p 值为配对 t 检验经 Holm 校正后的结果；"
                               "ZPD＋迟滞（网格调优）的统计量基于 10—19 号留出种子。")
            elif name == "t_real":
                note_para(doc, "注：ΔAUC 为相对九维＋LightGBM 的差值；BKT 为逐技能贝叶斯知识追踪。")
            elif name == "t_guard":
                note_para(doc, "注：表中为部署模型 SDDTR 的输出；CI 为 Clopper–Pearson 95% 精确区间。"
                               "未启用保守训练时，0.5/2 与 0.6/0 的干预前放手数分别为 27 与 2 046。")
            elif name == "t_robust":
                note_para(doc, "注：离线 IQL 仅在标准环境训练后原样迁移至各环境，未重新训练。")
            elif name == "t_depth":
                note_para(doc, "注：成功率与收益损失均相对完整集成模型（0.924、420.3）；"
                               "叶节点数与平均规则长度为对应深度的 CART 单树。")
            elif name == "t_calibrated":
                note_para(doc, "注：成功概率与掌握度更新系数由 ASSISTments 拟合，动作效应与奖励结构"
                               "沿用标准环境；绝对水平不可与表 1 直接比较。离线 IQL 的策略在标准环境"
                               "训练，本表只在同一策略上更换环境，不重新训练。")
            elif name == "t_rule_actions":
                note_para(doc, "注：分位阈值按校准样本掌握度的 25/50/75 分位（0.455/0.586/0.761）"
                               "重设；动作 0—3 依次表示支持强度由弱到强。")
            elif name == "t_rules_all":
                note_para(doc, "注：“过渡带”按叶节点样本的平均掌握度是否落在 [0.52, 0.68] 标记，"
                               "该区间由蒸馏树的一级分裂阈值确定。")
            elif name == "t_calib_risk":
                note_para(doc, "注：高风险状态指掌握度低于 0.5 且回退不少于 2 次的阶段决策；"
                               "分母为 20 个种子合并的高风险决策数，与表 A6 的每种子均值口径不同；"
                               "CI 为 Clopper–Pearson 95% 精确区间。")
            elif name == "t_tuned":
                note_para(doc, "注：阈值在 0—9 号种子按平均回合收益从 13 组网格中选出，"
                               "在 10—19 号种子评测；p 值为与 SDDTR 的同种子配对 t 检验，"
                               "未作多重校正；调优使用了仿真环境的回报反馈，不是零信息基线。")
            elif name == "t_reward":
                note_para(doc, "注：分量为权重×回合累计量（成功 100、增益 120、时间 −3.5、"
                               "回退 −10、失败 −15），回合奖励为回合成败时另加的 40，合计为六项之和。"
                               "5 个种子、每种子 2 000 名学生；把任一分量权重置零重建标签时，"
                               "60 000 个训练状态的标签翻转数为 0。")
            elif name == "t_proxy":
                note_para(doc, "注：括号内“葡 / 数”分别指葡萄牙与数学队列；动作—掌握度 ρ 为第三阶段"
                               "推荐动作与该阶段掌握度的 Spearman 相关；增量 ΔAUC 为在 G1 基础上"
                               "加入状态特征的 5 折交叉验证 AUC 差；能力—G3 与疲劳—G3 为代理变量"
                               "与期末成绩的 Spearman 相关。")
            elif name == "t_second":
                note_para(doc, "注：三阶段数学建模任务，成功函数为 probit、掌握度乘性更新、回退服从"
                               "负二项分布，阶段偏移 0.00/0.10/0.04；回合成功要求三阶段至少两次成功"
                               "且最终掌握度不低于 0.60。损失均相对整合模型。")
            elif name == "t_scan":
                note_para(doc, "注：匹配度系数只作用于仿真端成功、增益、耗时与回退中的动作匹配项；"
                               "系数 0 时这些直接效应关闭，仅疲劳累积通道仍响应动作。Δ成功率为"
                               " SDDTR 减 ZPD＋迟滞的配对均值差（20 个种子）。“标签打乱”为将训练"
                               "标签随机打乱后重训的 LightGBM，用于检验评测是否自带优势。")
            elif name == "t_hetero":
                note_para(doc, "注：三种异结构环境各只改变一个函数形式，其余参数与标准环境相同；"
                               "Spearman 为同一环境内 8 种策略收益排序相对标准环境排序的相关"
                               "（逐种子计算后取均值）；Δ收益与 p 值基于 20 个种子的配对检验。")
        elif kind == "fig":
            add_figure(doc, payload)

    # 参考文献
    heading(doc, "参考文献", 2)
    for i, key in enumerate(order, start=1):
        add_reference(doc, i, refs[key], i)

    out = PLAIN_DOCX if plain else MAIN_DOCX
    doc.save(out)
    return out, eq_no, table_marker_order


def _paragraph_texts(path):
    d = Document(path)
    return [p.text for p in d.paragraphs]


def main():
    tokens, fs, pt = load_tokens()
    refs = load_refs()

    files = ["ms_01.md", "ms_02.md", "ms_03.md", "ms_04.md"]
    blocks = []
    for fn in files:
        blocks.extend(parse_md(os.path.join(PAPER, fn)))

    order = scan_order(blocks)
    missing = [k for k in order if k not in refs]
    if missing:
        raise KeyError(f"参考文献缺条目: {missing}")
    unused = [k for k in refs if k not in order]
    if unused:
        print("WARN 未被引用的条目:", unused)
    refmap = {k: i + 1 for i, k in enumerate(order)}

    out, eq_no, tables = build(False, blocks, tokens, refs, order, refmap, fs, pt)
    pout, peq, ptables = build(True, blocks, tokens, refs, order, refmap, fs, pt)

    # 两版正文除允许删除项外必须逐字一致
    main_txt = _paragraph_texts(out)
    plain_txt = _paragraph_texts(pout)
    trimmed = {"中图分类号", "作者贡献", "基金项目", "收稿日期"}
    plain_kept = [t for t in plain_txt if t.strip()]
    main_kept = [t for t in main_txt if t.strip()
                 and not t.startswith("中图分类号")
                 and not any(t.startswith(k) for k in ("作者贡献", "基金项目", "收稿日期"))]
    assert main_kept == plain_kept, "两版正文不一致"
    assert eq_no == peq == 14 and tables == ptables

    meta = dict(out=out, plain=pout, n_refs=len(order), n_equations=eq_no,
                ref_order=order, tables=tables)
    with open(os.path.join(PAPER, "build_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("saved", out, "refs", len(order), "eqs", eq_no)
    print("saved", pout)
    print("unused refs:", unused)


if __name__ == "__main__":
    main()
