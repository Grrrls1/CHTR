# CalliRewrite 预训练粗序列模块：双域固定抽样评估

可视化（2026-11-24补充）：[交互图册与笔顺播放](CalliRewrite_预训练粗序列_可视化_20261124/index.html)、[BOOK对照图](CalliRewrite_预训练粗序列_可视化_20261124/BOOK_comparison.png)、[CASIA对照图](CalliRewrite_预训练粗序列_可视化_20261124/CASIA_comparison.png)。每域固定首、中、末三个样本，与此前G-HTR图册使用相同样本ID，不按结果挑选；读取已有预测，无需重新推理。图册目录自带图片和轨迹数据，不依赖run目录。

## 实验条件

- 模型：官方粗序列 CNN/HyperLSTM 第二阶段，p2s-30000；推理batch=1，TensorFlow 2.10、FP32，保留原生数学设置。未微调、未训练或运行SAC。
- 输入：256×256原图。BOOK沿用自建集原图；CASIA沿用此前测试渲染配置，线宽直径8像素、margin=8、supersample=4。GT轨迹仅用于离线评分。
- 采样：每字一个候选、最多10轮×500个Bezier步骤，每48步重置RNN状态，连续12个抬笔停止当前轮，原生覆盖阈值0.95。随机性与样本ID绑定。
- 测试种子：20261120、20261121、20261122、20261123、20261124；每域每次100字。均值和样本标准差ddof=1在五次结果上计算。
- OrdIoU参照GT XYW逐笔画栅格，按原生输出顺序比较并用max(GT笔画数,预测笔画数)惩罚数量错误；ImageCharIoU和AIoU参照输入图像Otsu前景。LDTW单位为256画布像素。
- 预训练权重data分片SHA256：`f766776c78508339d0646db57ba47c1f2e0a87f1439b2b6ec72fbb333d23b671`。
- 代码基线提交：`261b1cbc0c8c9756d15c84843c19e6cbf6c45e06`；转换器SHA256：`900b025414289180c1289fd3a94a3ae730566b42258dc27d6d60dc849a0fff64`。

## 结果

使用用户提供的第二阶段 p2s-30000；未微调、未使用 RL。复用 HiWTR 的原始 5×100 字测试清单：BOOK 并集483、CASIA并集500。清单可能重叠，标准差表示抽样波动。

统一指标使用与 HiWTR/G-HTR 相同的 XYW 栅格化、原图 Otsu 参照、笔顺惩罚、AIoU 和精确 DTW 实现。Bezier按固定1像素弧长导出，DTW的点密度受此转换规则影响。

| 测试域 | ImageCharIoU | OrdIoU | AIoU | LDTW(px) | 原生 ImageCharIoU |
|---|---|---|---|---|---|
| BOOK | 0.8332 ± 0.0035 | 0.0612 ± 0.0089 | 0.7240 ± 0.0038 | 50.3027 ± 0.3887 | 0.8361 ± 0.0039 |
| CASIA | 0.7925 ± 0.0018 | 0.0331 ± 0.0022 | 0.7804 ± 0.0042 | 45.9313 ± 0.3344 | 0.8210 ± 0.0026 |

原生渲染指标采用官方采样器选中的曲线前缀原生重绘；统一XYW指标采用显式曲线转换后重绘。两者分别报告，不按测试成绩挑选。
官方采样器按输入图像像素L1+输入墨迹总量×绘制曲线数/120选取生成前缀，此为原算法的一部分，不读取GT轨迹。固定每字一个候选；随机种子由域名和样本ID生成。

无监督预训练模型未在本数据训练；与经过同域训练的HiWTR相比，训练条件不同。此结果只代表该公开预训练粗序列模块的直接泛化，不能标为完整CalliRewrite。

文件：mean_std.csv、per_repeat.csv、characters.csv/jsonl；predictions/test内保留逐字Bezier、XYW、笔画边界、原生掩码及停止信息。
character_truncated表示原生10轮预算耗尽；最后笔画selected_prefix_end表示原生惩罚目标选中前缀边界，与HiWTR点数上限截断含义不同。

运行目录：`/home/lkh/workspace/CalliRewrite/runs/pretrained_sampled_20261123`

## 原生渲染、转换与计时

| 域 | 原生 ImageCharIoU | 原生 OrdIoU | 原生与统一XYW重绘IoU |
|---|---|---|---|
| BOOK | 0.8361 ± 0.0039 | 0.0600 ± 0.0087 | 0.9482 ± 0.0016 |
| CASIA | 0.8210 ± 0.0026 | 0.0320 ± 0.0023 | 0.8921 ± 0.0012 |

统一XYW重绘与原生Bezier栅格化存在离散化、局部画布裁剪和连续折线连接差异，因此两套形状分数不能当作同一个数。转换规则在测试前已固定；不得按测试分数选择报告哪套结果。
`inference_seconds`计量原生采样循环，包括原生绘制反馈与前缀选择；不含模型加载、输入读取、额外导出重绘、文件写出和离线评分。不把该数直接当作端到端延迟。

## 与已有同清单结果的对照

| 域 | 模型 | ImageCharIoU | OrdIoU | AIoU | LDTW(px) |
|---|---|---|---|---|---|
| BOOK | HiWTR M_TRANSFER | 0.8196 ± 0.0148 | 0.6778 ± 0.0323 | 0.6865 ± 0.0086 | 5.4349 ± 0.5548 |
| BOOK | CalliRewrite pretrained coarse | 0.8332 ± 0.0035 | 0.0612 ± 0.0089 | 0.7240 ± 0.0038 | 50.3027 ± 0.3887 |
| CASIA | HiWTR M_CASIA | 0.6945 ± 0.0100 | 0.5461 ± 0.0322 | 0.7787 ± 0.0064 | 13.3482 ± 0.5174 |
| CASIA | CalliRewrite pretrained coarse | 0.7925 ± 0.0018 | 0.0331 ± 0.0022 | 0.7804 ± 0.0042 | 45.9313 ± 0.3344 |

BOOK 对照使用你的迁移模型，CASIA 对照使用 CASIA 原生模型。HiWTR 已在相应训练域接受监督训练；CalliRewrite 为未在本数据微调的预训练粗序列模块，训练条件不同。
本次结果显示，CalliRewrite 粗序列的图像轮廓重建很强，BOOK 的统一 ImageCharIoU 甚至略高于 HiWTR 迁移模型；但原生与统一两种笔顺 IoU 都很低，LDTW 也较大。当前证据支持 HiWTR 在有序轨迹恢复上的优势，不支持“所有指标全面优于 CalliRewrite”，也不代表完整 RL 方法的结果。

## 交付与复核

两域共983份预测，零缺失、零重复；10个逐次结果完整。主要指标的五次均值与样本标准差已从逐字结果独立复算，与CSV一致。没有空预测，全部前缀重绘目标与原生采样记录一致，最大数值差约0.0113。
报告附件包含 `mean_std.csv`、`per_repeat.csv`、`characters.csv`、`protocol.json`、`comparison_in_domain.csv` 和验收记录；报告开头包含主要实验条件，不依赖上传run目录。Bezier/XYW完整坐标预测仍保存在运行目录的 `predictions/test`。
