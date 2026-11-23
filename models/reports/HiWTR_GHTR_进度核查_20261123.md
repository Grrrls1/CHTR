# HiWTR消融与G-HTR进度核查

核查时间：2026-11-23T14:14:58.256549+08:00（Asia/Shanghai）。

## HiWTR E1/E2消融

- E2阶段交叉、E1基础条件：推理、验收与基础汇总完成。
- E1 val扰动：18,000条全部通过；12/12分区，54条件/198执行单元的完整val汇总通过。
- E1 test扰动：写入79600/86,940条（91.56%）；10/12分区验收通过。
- 当前3807_10运行，3807_6等待数组并发限制；3808最终汇总正常等待整个数组成功。
- 第11分区曾记录CUDA unspecified launch failure，但目前已重新完成并验收；当前分区也有Slurm重排记录，采用已有缓存续跑。没有DependencyNeverSatisfied阻塞。
- 依当前剩余量、约1.09条/秒的最近写入速度，预留最后分区初始化及CPU验收汇总，预计还需3–5小时，顺利时11月23日17–19点左右完成。该估计不包括新的排队、重排或失败重试。
- 完整最终报告尚未生成；val阶段报告已存在 `HiWTR_mask_start_stage_run_20261120_v1_val_noise.txt`。

## G-HTR

训练3838已经完成：epoch=20、step=23600、cursor=0，累计字符曝光1,132,440；reason=max_epochs。best_score/best_step均为null，last_evaluated_step=0，符合关闭验证与选优、只使用末轮权重的要求。

末轮测试3839已完成并验收：BOOK483字、CASIA500字，共983份逐字预测；复用此前每域5份100字清单，输出均值/样本标准差。

| 域 | ImageCharIoU ↑ | OrdIoU ↑ | AIoU ↑ | LDTW px ↓ |
|---|---|---|---|---|
| BOOK | 0.229666 ± 0.004186 | 0.058512 ± 0.003912 | 0.355164 ± 0.006670 | 30.573547 ± 0.742483 |
| CASIA | 0.150992 ± 0.004060 | 0.025251 ± 0.002180 | 0.211938 ± 0.003905 | 29.919501 ± 0.663407 |

当前队列已无G-HTR训练或测试任务。结果是本项目独立复现的epoch20末轮成绩，不是原论文公开成绩，也没有用test选权重。

结果来源：G-HTR/reports/epoch20_no_val_20261121/sampled_test/REPORT.md、mean_std.csv、per_repeat.csv、acceptance.json。
