# BOOK 几何校正复现说明

[完整结果](../HiWTR_BOOK_几何校正实验结果_20261214.md) · [矢量统计图](paired.pdf) · [图像增益](best.png) · [AIoU 下降](fail.png)

从 CHTR 根目录运行。依据 d8cb21c，计分代码 6ae5d7c，冻结 fd58646。需服务器历史 run_20261120_v1、原 LMDB、split、冻结权重及原环境。附件不包含这些输入。Experiment 初始化会验证历史源码、运行库、权重和清单，机器迁移时需恢复历史路径。Python 环境见 protocol.json，汇总另需 pandas，绘图需 Pillow、Matplotlib 和 DejaVu Sans。

以下为本次命令。首次复现请将 out 改为新的时间戳，dest 改为新目录。每个阶段等前一作业正常完成，检查日志。用户名按所在集群填写。测试脚本会检查协议身份与选优结果。汇总与绘图针对本次冻结的 C。

```bash
out=models/runs/book_geometry/20261214_191816
dest=models/reports/HiWTR_BOOK_几何校正实验_20261214_附件
py=third_party/StrokeExtraction/.venv/bin/python
mkdir -p "$out" "$dest"
"$py" -m unittest models.tests.test_book_geometry
sbatch --comment=user_name=lkh --output="$out/%j.log" models/scripts/book_geometry.slurm "$out" val
# 4771 完成后核对 selected=C
cp "$out"/{protocol,frozen_config}.json "$dest/"
sbatch --comment=user_name=lkh --output="$out/%j.log" models/scripts/book_geometry.slurm "$out" test
# 复现时将 4774 换成上一条返回的任务 ID
sbatch --dependency=afterany:4774 --comment=user_name=lkh --output="$out/%j.log" models/scripts/book_geometry.slurm "$out" sensitivity
# 等待主任务与补充任务均成功
"$py" models/scripts/summarize_book_geometry.py "$out" "$dest"
MPLCONFIGDIR="$out/mpl" "$py" models/scripts/plot_book_geometry.py "$dest"
```

作业使用同一目录锁，逐字原子写入。瞬时异常自动再试一次，持续失败会退出并记录 ID，排查后同目录重提相同阶段可复用完整记录。协议变更应另开目录。运行日志保存在服务器的 out 下。作业号 4769（初始化失败）、4771、4774、4776。原始测试清单种子为 20261120 至 20261124。

- protocol.json 记录软件版本、权重和清单哈希、参数与门槛。groups 数组依次为位移上限和宽度融合系数。frozen_config.json 保存四组验证均值及决策。
- per_image.csv 含主实验 400 + 966 行。C 与 A 共用数据准备，prep_s 不可逐组累加。changed 为实际变化点数，accepted 为截面通过数。所有时间受缓存和调度影响。
- summary.csv 的 unique 表示去重图像均值，five_means 为五清单平均和样本标准差，sensitivity 为额外验证。CR 取自同级 CalliRewrite_预训练粗序列_双域抽样评估_20261123_附件 内的 characters.csv 并对照 comparison_in_domain.csv。
- repeats.csv 给出每份清单，paired.csv 的差值为前者减后者，positive/negative 为数值正负，误差指标下降才是改善。strata.csv 为描述性分层。sensitivity.csv 为独立验证逐字数据，W125/W500 表示 12.5%/50% 融合。
- paired.pdf 与 paired.png 为同图。best、median、least 按 ImageCharIoU 增益排序，fail 按 AIoU 降幅，order 按 C 的 OrdIoU 最低值。示例为带标注的对照拼图。
