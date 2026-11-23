# G-HTR KV cache实现与GPU验收

更新时间：2026-11-23T15:25:05.912866+08:00。原20轮权重与正式983字结果均未改写；只增加推理实现。

## 实现与使用

新增完整历史self-attention K/V及三个尺度图memory K/V缓存；每步只计算当前query、FFN及任务头。GPU缓冲保存生成点，结束时一次复制到CPU。训练forward、loss、参数结构和原始参考路径保持不变；参数量仍60,965,766。

```python
result = model.generate(images, graphs, max_steps=1536, use_kv_cache=True)
```

无需新的训练超参数。新增开关use_kv_cache；max_steps沿用1536且自动分配容量，batch先保持1，dtype沿用FP32；没有窗口、压缩率、cache学习率、额外头数或独立cache精度。旧API默认False以保留历史调用行为，新独立evaluate_kv_cache入口默认开启。

## 验收范围

34项CPU检查通过，覆盖FP32/FP64逐位置对比、图padding、不同EOS/长度的batch、缓存生命周期、容量和权重/state_dict不变。最终GPU作业4100：RTX5090，FP32、TF32关闭，8个早已固定的BOOK val smoke字，每字每路径3次；另有1536位置同前缀、batch2和强制1536步压力测试。

## 实测性能

| 范围 | 原路径 | 缓存路径 | 加速 |
|---|---:|---:|---:|
| 编码＋完整生成，秒/字 | 2.5741 | 0.9831 | 2.62× |
| 复用编码特征后的解码，合计加速 | — | — | 2.89× |
| 实际样本峰值allocated MiB | 342.73 | 314.12 | — |
| 实际样本峰值reserved MiB | 384.00 | 380.00 | — |

计时包含GPU编码、完整自回归及输出CPU传输，排除权重加载、CPU构图和指标计算。复用编码特征的附表单独排除编码成本。当前数据量小且运行环境会波动，不把该加速直接外推为整个test的保证。缓存只优化推理，不修复已发现的宽度或轨迹质量问题。

## 数值与真实rollout

相同固定历史的逐位置输出检查通过。8个自由生成字的点数、完整笔状态序列和停止/截断标志全部一致。FP32整段矩阵运算与增量运算存在舍入差异，长序列可放大；以下差异保留，不称逐点完全一致。

8字中最大X/Y/W差值分别约1.304016/0.378174/6.575592px。严格全部XYW差值≤0.01px的检查为False。

| 指标（固定8字的等字平均） | 原路径 | 缓存路径 | 差值 |
|---|---:|---:|---:|
| image_char_iou | 0.243861 | 0.243915 | +0.000053 |
| ordered_trajectory_iou | 0.072745 | 0.072745 | +0.000000 |
| aiou | 0.392830 | 0.392797 | -0.000033 |
| ldtw_px | 29.790468 | 29.790275 | -0.000193 |
| aligned_width_mae_px | 18.080102 | 18.081213 | +0.001112 |
| aligned_xy_mae_px | 34.199460 | 34.199307 | -0.000153 |

这只是工程一致性检查，不是新的完整val/test成绩。若使用缓存版报告精度，应独立生成结果并标明推理实现，不能将原983字成绩直接当成缓存版成绩。

## 文件和入口

- 模型实现：G-HTR/baselines/ghtr/kv_cache.py，model.py的init_kv_cache/decode_step/generate。
- 推理入口：G-HTR/scripts/evaluate_kv_cache.slurm；Python入口evaluate_kv_cache.py，支持--no-kv-cache、--batch-size、--decode-max-steps。
- 旧checkpoint通过显式源码兼容注册和严格模型/config/data/split检查加载；不改checkpoint签名，也不放松训练恢复检查。
- 原始验收：G-HTR/reports/kv_cache_20261123/gpu_benchmark.json、acceptance.json、val_metric_drift.csv。首轮逐点CPU拷贝版本结果保存在initial_gpu_copy_per_point，未丢弃。
- 使用说明：G-HTR/docs/KV_CACHE_INFERENCE.md。
