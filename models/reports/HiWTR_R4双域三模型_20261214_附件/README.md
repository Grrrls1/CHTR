# 双域三模型 R4 复现与数据字典

[双域报告](../HiWTR_R4双域三模型_20261214.md) · [R4 方法与公式](../HiWTR_BOOK_R4追加测试_20261214.md) · [原始六组合协议](../HiWTR_双域完整两阶段重复抽样评估汇总_20261120.md)

以 bdc2df9 为起点，计算与方法代码 35e5ac3。从 CHTR 根目录执行。需服务器原始数据、run_20261120_n100、run_20261120_v1、原冻结权重和 StrokeExtraction 环境。原始输入、权重、预测缓存不随报告分发。运行前把 o 和 a 换成新的独立目录，并按集群配置设置用户名。原目录可复用身份相同且完整落盘的中间结果。

```bash
py=third_party/StrokeExtraction/.venv/bin/python
o=models/runs/book_refine/20261214_2042_dual
a=models/reports/HiWTR_R4双域三模型_20261214_附件
f=models/scripts/dual_r4.py
mkdir -p "$o" "$a"
sbatch --comment=user_name=lkh --job-name=r4-masks --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=01:00:00 --output="$o/%j.log" --wrap="export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1; flock -s data/.chtr_mmah_lmdb.lock $py -u models/scripts/dual_r4_masks.py $o"
mode=existing
sbatch --comment=user_name=lkh --job-name=r4-$mode --cpus-per-task=16 --mem=48G --time=02:00:00 --output="$o/%j.log" --wrap="export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; flock -n $o/$mode.lock flock -s data/.chtr_mmah_lmdb.lock $py -u $f $o $mode"
# 将 4814 换成本次恢复 Mask 的作业号
mode=recovered
sbatch --dependency=afterok:4814 --comment=user_name=lkh --job-name=r4-$mode --cpus-per-task=16 --mem=48G --time=02:00:00 --output="$o/%j.log" --wrap="export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; flock -n $o/$mode.lock flock -s data/.chtr_mmah_lmdb.lock $py -u $f $o $mode"
# 上述任务均完成后
"$py" models/scripts/dual_r4_summary.py "$o" "$a"
MPLCONFIGDIR="$o/mpl" "$py" models/scripts/dual_r4_figures.py "$o" "$a"
MPLCONFIGDIR="$o/mpl_audit" "$py" models/scripts/dual_r4_audit.py "$o" "$a"
```

- protocol.json 含六份权重、十份清单及计算源码哈希。恢复仅使用原 M_CASIA 第一阶段，FP32、TF32 关闭，单字批次，阈值 0.5，原始笔数上限。运行目录保存逐字结果及 Mask 哈希。CPU 作业遇异常自动重试一次，持续失败则退出。原预测源码逐项检查，允许后来新增文件。
- per_image.csv 共 5,898 条评分记录。repeats.csv 共 60 行，summary.csv 共 12 行。A 和 R4 均按原协议重算。XY/W MAE、宽度偏差及终点误差先在各清单内按同序配对笔画数加权，其余指标逐字平均。五清单间样本标准差采用分母 4。
- changes.csv 的 change 为 R4 减 A 的五次均值差，relative_pct 为相对百分比，positive_lists 仅计数值上升。paired.csv 在唯一图像上逐字等权，包含 A 与历史 CalliRewrite 对照，均为 R4 减对照。差值绝对值 ≤1e−9 记平。length 为各笔折线总长，turn_rad 为相邻非零步平均转角，reversals 计大于 120° 的折返，crossings 计同笔非相邻线段严格相交对数。
- strata.csv 按参考笔画数及预测笔数是否正确分层。timing.csv 为并行环境下逐字 R4 求解时间，含软渲染初始化，不含原模型前向和评分。casia_audit.csv 记录硬笔同域按原始 ImageCharIoU 的四分位、字内平均笔宽、漏墨和多画像素，属于事后诊断。
- dual_image_iou.pdf 与 matched_examples.pdf 可用于汇报。后者对每域选三模型平均提升最接近该域中位数的同一个字。casia_audit.png 展示硬笔同域收益最大、居中及最差样本。
