# BOOK 64 维 · 无训练轨迹精修复现

[结果报告](../HiWTR_BOOK_图像引导轨迹精修结果_20261214.md) · [实验规则与进度](../HiWTR_BOOK_图像引导轨迹精修进度_20261214.md) · [统计图 PDF](overview.pdf) · [参考诊断](reference_cases.png) · [测试 ImageCharIoU 案例](image_cases.png) · [测试 AIoU 案例](aiou_cases.png)

## 输入与运行

从 CHTR 根目录运行。基线提交 d623abd，主实验代码 187a525，冻结记录 01e7c01。需要原 run_20261120_v1、LMDB、原权重及第三方虚拟环境。数据、权重和逐字轨迹不随附件发布。原 Experiment 校验环境、缓存身份、哈希与清单。汇总还需上一轮几何校正附件、历史 CalliRewrite 附件及 pandas，绘图用 Matplotlib。无 GPU 需求。

实际命令如下。复现请换用新的 out 与 dest，Slurm 集群用户名按实际环境填写。首次执行必须等日志结束且退出码为零，再运行汇总和绘图。

```bash
py=third_party/StrokeExtraction/.venv/bin/python
out=models/runs/book_refine/20261214_2015
dest=models/reports/HiWTR_BOOK_图像引导轨迹精修_20261214_附件
mkdir -p "$out" "$dest"
"$py" -m unittest models.tests.test_book_refine
sbatch --comment=user_name=lkh --output="$out/%j.log" models/scripts/book_refine.slurm "$out"
# 任务 4804 成功后
"$py" models/scripts/book_refine_report.py "$out" "$dest"
MPLCONFIGDIR="$out/mpl" "$py" models/scripts/book_refine_figures.py "$out" "$dest"
```

Slurm 10 核 CPU、40 GB 内存申请。逐字原子保存，异常重试一次，持续失败则退出。修复外部故障后原目录重提会跳过相同协议的完整记录。更改脚本或配置需换目录。首批验证 10 字通过后才计算剩余 90 字。验证文件写入、冻结后才进入 test。代码不读取模型参数做梯度更新。

## 数据文件

- protocol.json 保存哈希、环境、主指标、门槛和迭代设置。frozen_config.json 为 val100 各组均值、等权相对增益、合格排名、四指标非支配集及最终选择。上一轮 C 对应本轮 C2。
- reference.csv 是独立 G 组自校正结果，参考自身作为比较基准。accepted、mid_gap 和 width_gap 为原始参考截面通过数及通过点的平均绝对居中距离和直径差，outside 仅计内部点在区间检查中判为掩码外的数量。reference_regions.csv 按参考笔画及区域记录总点数、取整后落在本笔 Mask 外的数量、2 px 限幅后的累计位移及有效直径绝对差总和。首尾各三点与多 Mask 重合区域可重叠，不能合计。参考重绘质量分层 Q1–Q4 见 strata.csv。
- per_image.csv 仅含预测，含验证 13 组和测试 A、C2、R2。summary.csv 的 test 为 483 个唯一字，five_means 为清单均值及清单间样本标准差。repeats.csv 是逐清单均值。CR 指历史 CalliRewrite p2s-30000 粗序列。
- paired.csv 按唯一 ID 配对，以 group 减 base，给出差值、相对百分比、95% 区间及正负零计数。基准为零时百分比留空。strata.csv 为笔画数、墨迹像素中位数及参考重绘质量分层。各分层只作事后描述。
- length 为单字各笔 XY 折线长度之和，turn_rad 为剔除近零步后相邻步夹角的字内平均值（弧度），reversals 为大于 120° 的转折数，crossings 为同笔非相邻线段严格相交对数，不计端点接触和共线。这些是采样层面的运动诊断，不等同于机器人实写效果。
