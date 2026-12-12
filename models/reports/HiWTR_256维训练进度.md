# HiWTR 256维训练进度

更新时间：2026-12-12 14:00:01 CST（北京时间）。

每两小时自动记录一次作业状态、训练进度、验证指标和异常信息，并上传到 GitHub。

## 当前作业

| 作业 | 内容 | 状态 | 运行时间 | 节点或等待原因 |
| --- | --- | --- | --- | --- |
| 4560 | 原始64维迁移权重 val1000 补评 | COMPLETED | — | 本地完成记录确认 |
| 4608 | 256维GPU容量检查 | COMPLETED | — | 本地完成记录确认 |
| 4609 | 256维完整迁移与空间桥梁主训练 | 无调度记录 | — | — |

原始权重补评：1000/1000，评估完成。

主流程状态：training_failed；当前阶段：casia_stroke。

最近运行进度：训练 epoch 0，step 4629，loss 9.395359992980957。

## 五阶段训练

| 阶段 | 状态 | epoch / 上限 | optimizer step | 最近训练loss | 已记录最佳验证分数 |
| --- | --- | --- | ---: | ---: | ---: |
| CASIA 点层 | 完成 | 20 / 20 | 350080 | — | 0.885888 |
| CASIA 笔画层 | 运行中 | 0 / 20 | 4629 | 9.395360 | — |
| 书法点层迁移 | 尚未开始 | — / 20 | — | — | — |
| 书法笔画层迁移 | 尚未开始 | — / 20 | — | — | — |
| 空间桥梁 | 尚未开始 | — / 20 | — | — | — |

S、P与桥梁均为256维，空间条件共17个token。CASIA预训练后依次做书法迁移和空间桥梁训练。

各阶段验证分数口径不同：CASIA与书法迁移阶段采用各自配置的AIoU；最终桥梁阶段采用完整两阶段ImageCharIoU。

## 当前批次配置

| 阶段 | 有效batch | 单次处理microbatch | 验证batch | 数据加载进程 |
| --- | --- | --- | --- | ---: |
| CASIA 点层 | 256笔 | 64笔 | 128 | 3 |
| CASIA 笔画层 | 32字 | 4字 | 4 | 0 |
| 书法点层迁移 | 256笔 | 64笔 | 128 | 3 |
| 书法笔画层迁移 | 32字 | 4字 | 4 | 0 |
| 空间桥梁 | 32字 | 2字 / 点层64笔 | 128 | 0 |

GPU检查：通过；设备：NVIDIA GeForce RTX 5090。

- point256_microbatch4_points400：峰值显存 1.03 GiB，2步耗时 3.3 秒。
- stroke256_microbatch1_strokes64：峰值显存 3.52 GiB，2步耗时 0.9 秒。
- bridge256_microbatch4_points400：峰值显存 1.33 GiB，2步耗时 0.1 秒。

## 同一val1000的已有结果

| 模型 | ImageCharIoU ↑ | OrdIoU ↑ | LDTW px ↓ | 终点误差 px ↓ | 截断笔画数 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始64维迁移 | 0.823136 | 0.666311 | 5.781363 | 23.347952 | 62 |
| 64维无桥梁补训 | 0.826108 | 0.665872 | 5.528196 | 23.024921 | 30 |
| 64维token | 0.826185 | 0.665277 | 5.533282 | 23.102525 | 35 |
| 64维token_spatial | 0.826049 | 0.665768 | 5.423272 | 22.851043 | 23 |
| 256维迁移 | — | — | — | — | — |
| 256维空间桥梁 | — | — | — | — | — |

所有上表结果均为同一val1000上的纯图像串联评价；“—”表示尚无结果。64维与256维的训练历史和选优范围不同，维度与桥梁的独立收益留待匹配预算的消融确认。

## 异常与检查

- 4609: Traceback (most recent call last):
- 4609: torch.AcceleratorError: CUDA error: unspecified launch failure
- 4609: Traceback (most recent call last):
- 4609: subprocess.CalledProcessError: Command '['/home/lkh/workspace/CHTR/third_party/StrokeExtraction/.venv/bin/python', '-u', '/home/lkh/workspace/CHTR/models/scripts/train_transfer256_stroke.py', '--config', '/home/lkh/workspace/CHTR/models/runs/transfer256/run_20261204_main_v1/configs/casia_stroke.json', '--device', 'cuda:0', '--resume', '/home/lkh/wo
- 4609: srun: error: server1: task 0: Exited with exit code 1

最近修复：2026-12-06已从step17500保留模型与Adam状态续训；点层microbatch64、验证128，3个加载进程，五阶段总上限20轮；已重跑最后4次更新并保存epoch1检查点，验证初段约100笔/秒。


流程错误：Command '['/home/lkh/workspace/CHTR/third_party/StrokeExtraction/.venv/bin/python', '-u', '/home/lkh/workspace/CHTR/models/scripts/train_transfer256_stroke.py', '--config', '/home/lkh/workspace/CHTR/models/runs/transfer256/run_20261204_main_v1/configs/casia_stroke.json', '--device', 'cuda:0', '--resume', '/home/lkh/workspace/CHTR/models/runs/transfer256/run_20261204_main_v1/casia_stroke/last.pt']' returned non-zero exit status 1.。


Slurm未启用历史记账；离开队列的已完成作业以本地完成记录确认。

最近checkpoint：CASIA 点层 last.pt 12-10 08:58:01；CASIA 点层 best.pt 12-08 09:34:50；CASIA 笔画层 last.pt 12-10 14:47:15。

## 更新历史

| 北京时间 | 补评进度 | 主流程 | 当前训练阶段与步数 | 异常条数 |
| --- | --- | --- | --- | ---: |
| 2026-12-12 14:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 12:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 10:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 08:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 06:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 04:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 02:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-12 00:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 22:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 20:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 18:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 16:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 14:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 12:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 10:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 08:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 06:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 04:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 02:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-11 00:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-10 22:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-10 20:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-10 18:00:01 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-10 16:00:02 CST | 1000/1000，评估完成 | training_failed | CASIA 笔画层 step 4629 | 5 |
| 2026-12-10 14:00:01 CST | 1000/1000，评估完成 | running | CASIA 笔画层 step 3782 | 0 |
| 2026-12-10 12:00:01 CST | 1000/1000，评估完成 | running | CASIA 笔画层 step 2296 | 0 |
| 2026-12-10 10:00:01 CST | 1000/1000，评估完成 | running | CASIA 笔画层 step 784 | 0 |
| 2026-12-10 08:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 350080 | 0 |
| 2026-12-10 06:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 340835 | 0 |
| 2026-12-10 04:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 332576 | 0 |
| 2026-12-10 02:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 326564 | 0 |
| 2026-12-10 00:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 316670 | 0 |
| 2026-12-09 22:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 312383 | 0 |
| 2026-12-09 20:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 302557 | 0 |
| 2026-12-09 18:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 297568 | 0 |
| 2026-12-09 16:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 288515 | 0 |
| 2026-12-09 14:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 280064 | 0 |
| 2026-12-09 12:00:02 CST | 1000/1000，评估完成 | running | CASIA 点层 step 274639 | 0 |
| 2026-12-09 10:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 264830 | 0 |
| 2026-12-09 08:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 260868 | 0 |
| 2026-12-09 06:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 251029 | 0 |
| 2026-12-09 04:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 245056 | 0 |
| 2026-12-09 02:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 237559 | 0 |
| 2026-12-09 00:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 227715 | 0 |
| 2026-12-08 22:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 223803 | 0 |
| 2026-12-08 20:00:02 CST | 1000/1000，评估完成 | running | CASIA 点层 step 214001 | 0 |
| 2026-12-08 18:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 210048 | 0 |
| 2026-12-08 16:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 200535 | 0 |
| 2026-12-08 14:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 192544 | 0 |
| 2026-12-08 12:00:02 CST | 1000/1000，评估完成 | running | CASIA 点层 step 187065 | 0 |
| 2026-12-08 10:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 177125 | 0 |
| 2026-12-08 08:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 174180 | 0 |
| 2026-12-08 06:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 164403 | 0 |
| 2026-12-08 04:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 157536 | 0 |
| 2026-12-08 02:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 151876 | 0 |
| 2026-12-08 00:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 142111 | 0 |
| 2026-12-07 22:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 139725 | 0 |
| 2026-12-07 20:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 130043 | 0 |
| 2026-12-07 18:00:02 CST | 1000/1000，评估完成 | running | CASIA 点层 step 122528 | 0 |
| 2026-12-07 16:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 116620 | 0 |
| 2026-12-07 14:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 106820 | 0 |
| 2026-12-07 12:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 103905 | 0 |
| 2026-12-07 10:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 94331 | 0 |
| 2026-12-07 08:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 87520 | 0 |
| 2026-12-07 06:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 81698 | 0 |
| 2026-12-07 04:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 72010 | 0 |
| 2026-12-07 02:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 68979 | 0 |
| 2026-12-07 00:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 59356 | 0 |
| 2026-12-06 22:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 52512 | 0 |
| 2026-12-06 20:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 47955 | 0 |
| 2026-12-06 18:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 39598 | 0 |
| 2026-12-06 16:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 35008 | 0 |
| 2026-12-06 14:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 26763 | 0 |
| 2026-12-06 12:00:02 CST | 1000/1000，评估完成 | running | CASIA 点层 step 17504 | 0 |
| 2026-12-06 10:48:52 CST | 1000/1000，评估完成 | running | CASIA 点层 step 17504 | 0 |
| 2026-12-06 08:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 15584 | 0 |
| 2026-12-06 06:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 13972 | 0 |
| 2026-12-06 04:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 12358 | 0 |
| 2026-12-06 02:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 10707 | 0 |
| 2026-12-06 00:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 9161 | 0 |
| 2026-12-05 22:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 7633 | 0 |
| 2026-12-05 20:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 6028 | 0 |
| 2026-12-05 18:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 4395 | 0 |
| 2026-12-05 16:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 2746 | 0 |
| 2026-12-05 14:00:01 CST | 1000/1000，评估完成 | running | CASIA 点层 step 1069 | 0 |
| 2026-12-05 12:09:36 CST | 1000/1000，评估完成 | ready_for_audit_retry | — | 0 |
| 2026-12-05 10:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-05 08:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-05 06:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-05 04:00:02 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-05 02:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-05 00:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-04 22:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-04 20:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-04 18:00:02 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-04 16:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-04 14:00:01 CST | 1000/1000，评估完成 | prepared | — | 3 |
| 2026-12-04 13:19:31 CST | 530/1000；推理已用 1298.1 秒 | prepared | — | 0 |
