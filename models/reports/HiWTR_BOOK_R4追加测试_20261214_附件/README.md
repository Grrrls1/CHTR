# BOOK R4 追加测试复现

[报告](../HiWTR_BOOK_R4追加测试_20261214.md) · [上一轮验证和模型选择](../HiWTR_BOOK_图像引导轨迹精修结果_20261214.md)

起点 333c25b。原始提交的 book_refine.py 与 evaluate_book_geometry.py 按 SHA-256 校验。依赖上轮附件、历史 E2 预测缓存、固定清单、权重、LMDB 及原服务器环境。运行时生成的轨迹 JSON 留在独立目录。示例为实际目录和命令，复现请换新时间戳和附件输出目录。保持原目录可在协议不变时断点续算。

```bash
py=third_party/StrokeExtraction/.venv/bin/python
o=models/runs/book_refine/20261214_2027_r4
a=models/reports/HiWTR_BOOK_R4追加测试_20261214_附件
f=models/scripts/book_r4_test.py
mkdir -p "$o" "$a"
sbatch --comment=user_name=lkh --job-name=book-r4 --cpus-per-task=10 --mem=40G --time=01:00:00 --output="$o/%j.log" --wrap="export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; flock -n $o/.lock flock -s data/.chtr_mmah_lmdb.lock $py -u $f $o"
# 作业成功后
MPLCONFIGDIR="$o/mpl" "$py" models/scripts/book_r4_summary.py "$o" "$a"
```

protocol.json 记录追加测试的单一主指标以及原实现和清单哈希。per_image.csv 为 483 个唯一测试字的 R4 记录。A、C2、R2 取自上轮附件，CR 取自 CalliRewrite p2s-30000 粗序列历史附件。repeats.csv 为逐清单均值，summary.csv 中 five_means 为五个均值及样本标准差，unique 为去重图像均值。paired.csv 以 R4 减对应基线，采用逐字配对 bootstrap（种子 20261214，2,000 次），给出均值差、相对变化、95% 百分位区间和差值符号计数。差值绝对值不超过 1e−9 计为相等。图中 CR 为 CalliRewrite，横轴后四位对应 20261120 至 20261124。

原 R2 的测试前选优规则与报告均未修改。本轮追加复核按 val100 的平均 ImageCharIoU 单项最大确定 R4。无测试集调参、无逐字选择、无重新训练。冻结实现仍含预测 Mask、平滑和锚定损失。

width_audit.csv 比较原始 A 与 R4，逐字记录所有点（含锁定端点）的增宽、变窄、不变、触及宽度限幅的数量及平均变化。最后一列另列 R4 相对 R2 的整字重绘增益。
