# 运行命令 · 2026-12-14

从 CHTR 根目录运行。原始数据、权重、缓存、完整离线图册和盲标包保留在服务器。工具基于 main 5da8c2d，版本和归档哈希见 environment.json。原有未提交改动均未纳入。新运行请换用新目录并 export PAPER_RUN、PAPER_ART，保持老实验可追溯。

```bash
py=third_party/StrokeExtraction/.venv/bin/python
p=models/scripts/paper64
base=models/runs/paper_r4/20261214_2144
pub=models/reports/HiWTR_R4_论文补实验_20261214
j=models/reports/HiWTR_R4_论文补实验与图册交接_20261214
mkdir -p "$base"/{V0,P1,P2,P3,P4,P5,P6} "$pub"/{V0,P1,P2,P3,P4,P5,P6}
"$py" "$j/candidates.py" "$base/book483.csv"
diff --strip-trailing-cr "$j/book483.csv" "$base/book483.csv"
"$py" -m unittest discover -s models/tests -p test_book_refine.py
cpu=(sbatch --comment=user_name=lkh --cpus-per-task=8 --mem=36G --time=03:00:00 --output="$base/%j.log")
gpu=(sbatch --comment=user_name=lkh --gres=gpu:1 --cpus-per-task=4 --mem=40G --time=06:00:00 --output="$base/%j.log")
"${cpu[@]}" "$p/cpu.sh" gallery.py gallery
# 各下游步骤仅在所需上游输出完成后启动
"${cpu[@]}" "$p/cpu.sh" gallery.py paper
(cd "$base/V0" && zip -q -1 -r BOOK483.zip gallery && zip -q -1 -r paper_candidates.zip paper)
"${cpu[@]}" "$p/cpu.sh" prepare.py
"${cpu[@]}" "$p/cpu.sh" audit.py
"${cpu[@]}" "$p/cpu.sh" ablations.py P2
"${cpu[@]}" "$p/cpu.sh" ablations.py P3
"$py" "$p/stats.py" P2
"$py" "$p/stats.py" P3
"${gpu[@]}" "$p/cpu.sh" train.py pilot
# 核对短跑并复用本轮冻结的 P4/protocol.json 后执行
"${gpu[@]}" --array=0-2%2 "$p/matrix.sh"
"${cpu[@]}" "$p/cpu.sh" blind.py
"$py" "$p/audit_report.py"
"${gpu[@]}" "$p/time.sh" "$base" "$pub"
"${cpu[@]}" "$p/cpu.sh" timing_report.py
```

P5 两份人工标注与仲裁完成后运行 blind.py A.json B.json adjudicated.json。不可将空表当作已完成。P1 获得合格新来源后，用 independent.py freeze 新目录 incoming.csv 冻结，Slurm GPU 中用 independent.py infer 新目录。另由 CalliRewrite 目录提交 scripts/infer_sampled.slurm 绝对新目录 test 1，再用 independent.py score 新目录。新来源代码目前未经过真实独立数据验收。

P2/P3 报告、对照表和论文图均基于旧子集，同一图重复入选五清单只在 repeats.csv 与 five_mean_sd.csv 体现。原双域历史表对齐误差按笔数加权，本轮不采用该权重；对齐含起点，不从轨迹中截掉首点。T/A 的首点来自预测，P3 两个固定宽度基线仅保留首点 XY。
完整或阶段性训练汇总：在根目录用 StrokeExtraction 解释器执行 models/scripts/paper64/train_report.py。脚本只读取已完成的验证 CSV；未运行的模型留空。
