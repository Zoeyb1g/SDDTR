SDDTR 论文补充材料
=================

目录结构
- sddtr_revision_experiments.py：仿真环境、状态转移与奖励函数（v8/v9 脚本共同依赖）
- revision_v8/：全部实验脚本、结果文件与论文构建脚本
- revision_v7/：UCI 两队列分析脚本与结果
- revision_v8/refs.md：50 条参考文献（与正文编号一致）

实验脚本
- revision_v8/run_v8.py：主实验（20 个随机种子的仿真、消融与稳健性）
- revision_v8/bkt_baseline.py：ASSISTments 2009 上的逐技能 BKT 基线
- revision_v8/tree_export.py：蒸馏树导出、规则表与图 5
- revision_v8/gen_figs_v8.py：图 1、2、3、7
- revision_v8/v9_curve.py：O1 蒸馏深度—保真度—性能曲线（深度 2–7，图 6）
- revision_v8/v9_iql.py：O2 离线 IQL 基线（奖励驱动，不使用专家动作标签）
- revision_v8/v9_bc.py：同数据行为克隆基线（与 IQL 相同的 DVM ε-贪心轨迹，只用动作标签）
- revision_v8/v9_iql_transfer.py：IQL 在标准环境训练后跨环境迁移评估（表 10 的 IQL 行）
- revision_v8/v9_calibrated.py：O4 按 ASSISTments 拟合值校准的仿真（含按分位阈值重设的规则基线）
- revision_v8/v9_guardrail.py：O5 护栏阈值扫描与标签噪声剂量扫描（图 4）
- revision_v8/v9_rules_audit.py：O6 逐叶规则审计（命题 P4，含过渡带稳健性）
- revision_v8/v9_tuned_rule.py：ZPD 阈值网格调优（0—9 号种子调优、10—19 号种子留出评测，表 A13）
- revision_v8/v8_tuned_rule.py：标准环境 ZPD＋迟滞阈值网格调优（同一 13 组网格，表 2 与表 A5）
- revision_v8/v8_rf_baseline.py：同训练集、同标签、同种子的随机森林基线（表 2 与表 A5）
- revision_v8/v8_reward_decomp.py：奖励分量分解与逐一去掉分量后的策略排序（表 A14）
- revision_v8/v8_uci_proxy_sensitivity.py：UCI 代理映射的构念效度敏感性（表 A15）
- revision_v8/v9_newsource.py：第二任务（三阶段数学建模）、动作效应扫描与零效应负对照、异结构环境（表 A16—A18、图 A6—A7）
- revision_v8/v9_figs.py：生成图 A6 与图 A7
- revision_v7/uci_sensitivity.py：UCI 两队列状态映射、外部效度与行为一致性
- revision_v8/build_new_paper.py：由论文 Markdown 生成 docx（公式为 OMML，文献为 REF 域）

主要结果文件
- final_summary_v8.csv、paired_tests_v8.csv、robustness_v8.csv、seed_level_summary_v8.csv：表 4、5、6、8、10 与摘要数值
- bkt_results.csv、bkt_repeats.csv：表 3 的 BKT 结果
- distilled_top_rules.csv、tree_report.json：6.4 节的规则、覆盖率与一致率
- distill_depth_v9.csv、distill_depth_summary_v9.csv：表 9 的深度扫描
- iql_v9.csv、iql_paired_v9.json：IQL 逐种子结果与配对检验
- bc_v9.csv、bc_paired_v9.json：同数据行为克隆的逐种子结果与配对检验（表 1、表 A5）
- iql_transfer_v9.csv、iql_transfer_summary_v9.csv/json：表 10 的 IQL 跨环境迁移结果
- calibrated_v9.csv、calibrated_summary_v9.csv、calibration_v9.json、calibrated_meta_v9.json：表 11（18 种策略）、表 A4 与校准参数
- guardrail_scan_real.csv、guardrail_scan_sim.csv、noise_scan_v9.csv、guardrail_summary_v9.json：表 7 与 6.3 节护栏扫描
- rules_audit_v9.csv、rules_audit_v9.json：6.8 节逐叶一致率、过渡带判定与替代划分稳健性
- tuned_rule_v9.json、tuned_grid_v9.csv：表 A13 的阈值网格调优、留出评测与配对检验
- tuned_rule_v8.json、tuned_grid_v8.csv：表 2 与表 A5 的标准环境阈值网格调优、留出评测与配对检验
- rf_seed_v8.csv、rf_baseline_v8.json：表 2 与表 A5 的随机森林逐种子结果与配对检验
- reward_decomp_v8.csv、reward_decomp_v8.json：表 A14 的分量分解、标签翻转检查与逐一去掉分量的排序
- uci_proxy_sensitivity_v8.json：表 A15 的六种代理映射与增量 AUC
- second_task_raw.csv、second_task_ensemble.csv、second_task_summary.csv、second_task_meta.json：第二任务深度扫描（表 A16、图 A6）
- action_scan_raw.csv、action_scan_summary.csv、action_scan_meta.json：动作效应扫描与零效应负对照（表 A17、图 A7）
- hetero_raw.csv、hetero_summary.csv、hetero_meta.json：异结构环境稳健性（表 A18）
- guardrail_real.json、guardrail_sim.json、uci_incremental.json：早期单次结果，供对照
- revision_v7/uci/report.json：6.6 节 UCI 分析与敏感性结果

复现顺序（在压缩包解压后的根目录运行；脚本按 __file__ 解析相对路径）
1. python revision_v8/run_v8.py
2. python revision_v8/bkt_baseline.py
3. python revision_v8/tree_export.py
4. python revision_v8/gen_figs_v8.py
5. python revision_v7/uci_sensitivity.py
6. python revision_v8/v9_curve.py --seeds 20
7. python revision_v8/v9_iql.py --seeds 20
8. python revision_v8/v9_iql_transfer.py --seeds 20
9. python revision_v8/v9_calibrated.py --seeds 20 --n-eval 1000
10. python revision_v8/v9_guardrail.py --seeds 20 --n-eval 250 --mode all
11. python revision_v8/v9_rules_audit.py
12. python revision_v8/v9_tuned_rule.py
13. python revision_v8/v8_tuned_rule.py
14. python revision_v8/v8_rf_baseline.py
15. python revision_v8/v8_reward_decomp.py
16. python revision_v8/v8_uci_proxy_sensitivity.py
17. python revision_v8/v9_newsource.py --mode second
18. python revision_v8/v9_newsource.py --mode scan
19. python revision_v8/v9_newsource.py --mode hetero
20. python revision_v8/v9_figs.py
21. python revision_v8/v9_bc.py --seeds 20
22. python revision_v8/build_new_paper.py

说明
- ASSISTments 2009 与 UCI Student Performance 为公开数据集，需按原许可获取后放入 real_dataset/；真实测试状态序列置于 revision_v7/real_sequence/real_states_test.csv。
- 所有随机种子、数据划分与统计口径均在脚本中固定。
- 运行环境：Python 3、LightGBM、scikit-learn、pandas、numpy、scipy、python-docx。
