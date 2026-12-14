# HiWTR 书法图册和 IEEE 论文补实验｜服务器交接

2026-12-14 · 基准仓库 Grrrls1/CHTR，main 快照 ad953d5 · 对应英文稿 From Handwriting to Chinese Calligraphy，图 4、表 VI–VIII

## 给服务器 Codex 的任务

先做 V0 可视化，交付一个可以离线打开的 BOOK 483 张逐字图册，让作者自己选替换图。首批先出「共、班、旨、伴」四张，不等训练。随后按 P1–P6 补齐表 VIII，分别记录完成、部分完成、阻塞、未开始。数值以实际运行输出为准。独立样本或人工标注不足时，先交付可执行工具、清单和阻塞说明，其他可开展项继续。不要覆盖历史预测、清单、实验报告或论文原图。下列规模是建议执行设计，非已有结果。本文未在服务器执行训练或推理。

**范围**　特征维度 d=64，输入 256×256。C 为 CASIA-only，B 为 BOOK-only，T 为 CASIA 预训练后 BOOK 微调。A 为相应模型未精修的完整串联输出。CR 指 CalliRewrite 官方预训练粗序列 p2s-30000，无 BOOK 微调、无 SAC。不给 G-HTR 做性能排名，不把空间桥梁、256 维、机器人实写混入本轮。后文路径相对 CHTR 根目录。

## 0. 准备与预检

把本交接文件夹放入 models/reports/，保留随附的 candidates.py 和 book483.csv。下列是已知路径与预检命令。若服务器目录不同，修改根目录和环境变量。使用已有 StrokeExtraction 环境和集群调度，先查看 models/ENVIRONMENT.md。CR 另用原 TensorFlow 2.10 环境，不能直接套用 PyTorch 环境。

```bash
cd /home/lkh/workspace/CHTR || exit 1
git status -sb
git rev-parse HEAD
git show -s --oneline ad953d5
py=third_party/StrokeExtraction/.venv/bin/python
h=models/reports/HiWTR_R4_论文补实验与图册交接_20261214
base=models/runs/sampled_cross_domain_test/run_20261120_n100
stage=models/runs/start_noise_stage_cross/run_20261120_v1
dual=models/runs/book_refine/20261214_2042_dual
src=models/reports/HiWTR_R4双域三模型_20261214_附件
run_id="paper64_$(date +%Y%m%d_%H%M%S)"
out="models/runs/$run_id"
art="models/reports/${run_id}_附件"
mkdir -p "$out" "$art"
for p in "$py" "$base/config.json" "$base/predictions" "$stage" "$dual/scores" "$src/per_image.csv" "$src/protocol.json" models/data_splits/full_character_v1.json; do
  test -e "$p" || echo "MISSING $p"
done
"$py" "$h/candidates.py" "$out/book483.csv"
cmp "$h/book483.csv" "$out/book483.csv"
"$py" -m unittest discover -s models/tests -p test_book_refine.py
```

候选脚本只需 Python 3 标准库。预期为 483 个唯一 ID、143 个初筛候选。若 cmp 不同，先查源 CSV、换行符和版本差异。保存 git SHA、未提交差异摘要、依赖版本、机器和 GPU 型号、配置、随机种子及命令行。按 $src/protocol.json 与 $base/config.json 比对权重、样本清单和源码哈希。核对 LMDB、单字缓存和 CR 权重可读性，不在交接包放原始数据库、私有凭据或权重。新代码放独立入口，保留历史冻结实现的哈希。Slurm 资源和 LMDB 共享读锁写法参照 $src/README.md，先做 4 字冒烟，批量任务记录 job ID、日志、断点和失败列表。历史运行目录缺失时按对应 README 恢复到新目录，不要把缺失结果当零分。

## V0. 优先交付可选图册

### 症状和选择规则

当前图 4 的 BOOK 行是「共」ccd_u05171_123058。作者肉眼发现缺笔，先检查缺失发生在原图、参考分笔、模型分笔、路径生成、R4 还是图像导出。参考 6 笔，C 预测 11 笔，B、T 各 6 笔。笔数一致仍可发生漏笔、并笔、错配、重描或局部遮挡。R4 固定笔数，不能补出漏掉的实例。记录具体问题出在哪一列和第几笔，保留原例作误差分析。

|优先看|ID|参考笔数|T+R4 图像 IoU|T+R4 OrdIoU|
|---|---|---:|---:|---:|
|班|ccd_u073ED_42741|10|0.9165|0.9106|
|旨|ccd_u065E8_28145|6|0.9410|0.9092|
|伴|ccd_u04F34_46127|7|0.9395|0.9070|

这些来自旧 BOOK 结果，未人工验收。book483.csv 的 shortlist=1 表示参考至少六笔、T 笔数与参考一致、T+R4 ImageCharIoU > 0.90，组内按 T+R4 OrdIoU 降序。C 的错误照实展示。先出前 20 张联系表，再做 483 张完整可筛选图册，保留负增益或失败案例。不得拿 P1 的新留出图像先挑图再调参。

### 从现有缓存导出

- 参考 models/scripts/dual_r4_figures.py 的 examples(df)。现有函数只取每域三模型平均增益最接近中位数的一个 ID，脚本末尾会直接运行。新增独立导出入口，避免直接 import 触发写文件。旧脚本不会自动产出全图册。
- 原图按 book_refine.g.Experiment(book_refine.g.RUN,gpu=False).assets('BOOK',sid)[0] 加载，token 用 book_refine.c.digest(sid)。初始路径取 $base/predictions/<model>/BOOK/<token>.json，经 c.paths_from 读取。精修路径取 $dual/scores/BOOK/<model>/<token>.json 的 refined。模型目录为 M_CASIA、M_BOOK、M_TRANSFER。
- 预测掩膜按 models/scripts/dual_r4.py 的 evaluate 加载。C 用 $dual/masks/BOOK/<token>.npz，B/T 用 exp.load_stage 对应的 BOOK/TRANSFER。参考数据单独读出用于可视化与评分。检查 sample_id、模型身份、预测哈希、首尾、点数和画布坐标，不要按行号拼接。关闭 exp。没有缓存时按 $src/README.md 恢复，不以旧 job877 图册代替 R4。
- 复用 c.raster、c.masks_union、输入反向 Otsu 和 c.iou。逐列与 $src/per_image.csv 核对，绝对误差 < 1e-7，越界则停止该图导出并列出原因。逐笔画 XYW，抬笔处断开，禁止修图、平移对齐、改粗细或手补笔画。

### 导出物和验收

1. gallery/index.html 支持离线浏览、中文和 ID 搜索、按笔数/IoU/OrdIoU/LDTW/增益/笔数一致筛选、上一张下一张、收藏和导出 selected_ids.csv。采用相对路径和静态页面，file:// 下不依赖联网或浏览器本地 fetch。缩略图懒加载，逐字页单独打开。
2. 逐字页第一行固定七列：原图、C/A、C/R4、B/A、B/R4、T/A、T/R4。第二行展示自动参考 Mask、参考 XYW、T 预测 Mask、T 初始和 R4 的笔顺与方向、前后漏墨/多墨差异图。蓝色漏墨、橙色多墨，带图例。提供逐笔隔离、起点圆圈、终点叉号、方向箭头、笔序编号和播放，注明播放按采样点推进。图上可核对每笔数量、首尾及宽度。可另附 CR，不能混作第七列。
3. 保留原 CASIA 行与旧中位数图。对每个入选候选输出同一 BOOK 图像的全模型列，生成 paper/<id>/matched_examples.pdf、高清 PNG、各列无文字单图和 metadata.json。提供英文标注，统一画布、留足边距，PDF 保留矢量文字，位图至少保留 256 原始像素。新图去掉原内嵌的“双域均为中位数”说明。caption.txt 同步给出英文图注和选例依据，例如 “The CASIA example follows the median-gain rule. The BOOK example was selected from the original evaluation lists for visual inspection of stroke boundaries.” 若未人工选定，交付候选包即可。不得把优选例当作随机或典型案例。
4. 作者选定前不覆盖论文。当地论文对应 figures/matched_examples.pdf 和 experiments.tex 中 fig:examples 图注。若另换图 1，需同一 ID 同步导出原图、参考彩色 Mask、完整参考 XYW 和示例笔画索引，供本地重建 TikZ，禁止只换底图。
5. 给作者一页核对表，逐项记录笔画是否完整、交叉处分离、方向、首尾、宽度、R4 改善是否可见、是否通过。先回传四字预览和可打开目录，再继续下述实验。

## 统一实验约定

所有条件必须共享图像 ID、预处理、坐标、离散评分器和缺失处理。冻结 R4 为原始固定法线、内部点位移上限 3 px、直径残差限幅 ±20%、首尾及退化点锁定，整字/逐笔预测 Mask/锚定/平滑权重 1/0.35/0.004/0.025，Adam 学习率 0.2、20 步，输出最后一步。只用输入图、模型输出及预测 Mask 做优化。参考轨迹仅供评分和明确标出的诊断。A 与 R4 逐笔核对首尾 XYW、笔数、点数、顺序索引、停止状态相同。空预测、截断和失败分别统计。

主指标 ImageCharIoU 用含宽度的离散重绘与输入 Otsu 前景；OrdIoU 按同索引逐笔 IoU 求和除以双方笔数最大值；LDTW 用拼接 XY 的 DTW 累计欧氏代价除以对齐路径长度；AIoU 沿用现有中心线膨胀实现，忽略 W。另报计数准确率、笔数 MAE、XY/W MAE、终点、长度、转角、折返、自交、截断。XY/W 按同序笔画、归一化点索引重采样，主报告先字内平均再逐图等权，列出不可配对分母。沿用 models/experiments/mask_start_core.py 的 score_character，明确首点处理与旧协议的差异。不要混用双域报告的按笔加权辅助误差。

新留出集按去重图像等权，主比较同图配对 bootstrap 2,000 次，种子 20261214，报告差值、95% 百分位区间、胜平负、样本数。相关来源可补按来源分组重采样。旧表的五次清单均值和样本 SD 单列。训练种子间变异另报。以下每项保留 per_image.csv、summary.csv、protocol.json、命令、日志和异常清单，配对实验另交 paired.csv。不得只报获胜配置。

## P1｜冻结独立确认实验 · 表 VIII 第 1 行

- 先审计 full_character_v1.json、旧五清单、全量 job877、旧可视化、调参和筛选日志以及重复图源。旧 6,714 张已做过全量评估，扣掉 483 张不自动成为未触碰集。优先使用全新同域、同类别范围且未参与训练、评测、筛选的新来源图像。核验精确哈希、近重复、同源裁剪、标签生成版本和类别分布，记录排除原因。没有独立样本时标记 BLOCKED；原测试集扩展复测仅标 exploratory。独立新图没有参考时可先报前景指标，轨迹指标记 NA。
- 建议目标 500 张唯一图，按预先固定的类别/复杂度分层抽取，实际可用不足则据实记录。先生成 immutable manifest 和 SHA-256，冻结权重、阈值、筛选目标、渲染器、代码和分析规则。先在验证集完成 P2/P3/P6 开发，再一次性评测全部已冻结条件。新测试结果不得反向用来选参数。
- 主比较 T/A、T/R4、CR，补 B/A、B/R4。复用 evaluate_cross_domain_sampled.py 的推理和双域协议，新增独立 manifest 适配器，旧 dual_r4.py 硬编码历史缓存，不能直接用于新图。CR 参考 models/reports/CalliRewrite_预训练粗序列_双域抽样评估_20261123.md 及服务器 /home/lkh/workspace/CalliRewrite，固定一候选、按 ID 固定随机性、原生前缀选择、按 1 px 弧长转换 Bézier、分别报原生与统一 XYW 重绘。无权重时标明缺项，不能拿旧均值填新表。
- 交付去重审计、冻结清单、逐图预测及 T/R4−T/A、T/R4−CR、T/R4−B/R4 三项配对差。保留 AIoU 和轨迹误差的负结果，不能据此宣称超过完整 CR。

## P2｜中心线与宽度贡献 · 第 2 行

同一 T/A 缓存出发，做 A、R2（仅法线，无 Mask 项）、R3（仅法线，有 Mask 项）、W-only（仅直径，有 Mask 项）、R4（法线和直径，有 Mask 项）。除列明变量外，初始化、正则和迭代预算一致。R4−R3 隔离开放宽度，R4−W-only 隔离开放位移，R3−R2 检验 Mask 项。R4−R2 同时改变两项。

参考 models/scripts/book_refine.py 的 SoftInk.solve 与 variants。当前非 R4 会把宽度上限清零，Mask 项也依赖组名。新增独立适配器或参数化实现，W-only 必须明确启用 Mask 和 R4 的直径上限，并把法向位移始终锁零。测试 W-only 的 XY 逐点不变，R3 的 W 不变，R4 与冻结实现复算一致。报告逐点增宽/减宽/未动/触限及几何代价。已有 val100 只作回归检查，不填独立结果。

## P3｜固定中心线的宽度策略 · 第 3 行

主分析固定 T/A 每个 XY、笔画边界、点数和渲染器，只改 W，不做迭代。比较全局固定直径（建议验证集整数 1–64 px 搜索，最大平均 ImageCharIoU，并列取较小者）、每笔固定预测首点直径、原逐点预测直径。另可在固定 T/R4 中心线上重复并分表。禁止在测试图上逐字选直径。保存每个策略的 XY 哈希、验证曲线和冻结宽度。预期 XY、LDTW、计数、AIoU 不变，若不同先排查实现。按参考宽度变异程度分层，分界只用验证集确定。主报 ImageCharIoU、OrdIoU、W MAE。该实验与 P2 的优化变量消融分开。

## P4｜匹配预算的迁移与样本效率 · 第 4 行

- 仅用 BOOK 训练分区，建议 1%、5%、10%、25%、50%、100% 六档，种子 17、29、43。每个种子生成类别分层、来源分组、嵌套清单，先抽图再展开笔画；B/T 共享每份清单。记录实际图片、类别、笔数及未覆盖类别。B 不用 CASIA 轨迹预训练，T 从同一冻结 C 初始化，其他初始化保持一致。
- 两组都用 d=64、64 笔/400 点，逐阶段匹配有效 batch、优化器、增强、更新次数、学习率日程、验证频率与选优规则。建议主分析采用固定末步，先用开发集确定每阶段统一步数并冻结，报告源预训练成本及各档实际数据遍历次数。不要用旧的不同选优权重替代此控制。
- 参考 models/CALLIGRAPHY_FINETUNING.md、models/scripts/train_single_stroke.py、train_ordered_stroke.py、finetune_calligraphy_point.slurm 和 finetune_calligraphy_stroke.slurm，新增清单与步数控制、检查恢复训练的状态。先在 10% 一对模型短跑核查加载、反传、保存恢复和完整串联。全矩阵 6×2×3=36 套两阶段模型，按每套两阶段独立训练计 72 次阶段训练。资源紧时先做 10%/100% 单种子并标记部分完成。
- 主结果先比 A，可附同一 R4 精修后的结果。输出验证学习曲线、各档同种子差值、种子均值和 SD。不要按独立测试成绩选档位。独立集暂缺时可先完成训练和验证集分析。

## P5｜独立人工标签审计 · 第 5 行

建议独立抽 100 张不同 BOOK 图，按笔数和交叉复杂度分层，另列困难案例；禁止只取图册高分样本。先做 10 张标注规范试行。两人独立看原图，隐藏自动标签、模型和分数，给出逐笔轮廓、顺序、方向及首尾位置；无法辨认或多种合理顺序允许标不确定。保存原始标注和仲裁版。静态图仅能审查合理性，不能证明历史真实运笔。

先交离线标注包、schema、操作说明和空表。评测时按逐笔 Mask IoU 做一对一最大匹配，建议阈值 0.5，报告精确率、召回率、匹配覆盖率和 IoU；仅对匹配笔画比较顺序对一致率、方向准确率、起终点距离，列出未匹配、不确定、可判定分母和标注者一致性。方向按人工起止与预测起止的正反配对距离比较，平局或短点笔单列。参考 models/reports/HiWTR_逐笔人工核验与ARS实验_Linux交接_20261210.md。仅按键判对错属于质检，不能替代独立几何标注。无人标注时状态 WAITING_HUMAN，禁止自动生成“人工”结果。

## P6｜耗时与迭代折中 · 第 6 行

同机、固定并发与线程数、batch=1，记录 CPU/GPU、驱动、精度、框架和硬件限制。先在固定验证图预热 10 张，建议另 100 张各测 3 轮。同一 T 初值记录 0、1、2、5、10、20、40 步质量曲线，20 步仍为主配置。质量曲线可取单次迭代快照，计时必须按各预算独立跑，不能从缓存跳过前向；若比较 CR，重置同图随机种子。

分项计时读取/预处理、笔画推理、点推理、精修初始化与求解、最终渲染，端到端从读取图像到可用渲染输出，不含参考评分与可视化保存。同步 GPU 后取时，记录峰值显存、内存、失败数、均值、中位数和 P95。报告 T/A、T/R4、CR 同机端到端时间与质量曲线。旧 1.94 秒/字只计 CPU 精修，不能复用为端到端结论。

## 回传与验收

优先回传 gallery/index.html 所在完整目录或可解压离线包、首批四字预览、候选表和作者选定后的论文图包。随后回传 status.md，按 V0、P1–P6 分行列状态、实际样本量、命令、提交、作业号、输出路径、失败数、限制和下一步。每个实验一个目录，保留可追溯配置、逐图 CSV、配对统计、英文表格片段与 PDF 图。大型缓存和权重保留服务器，只给路径与哈希。任何新图、表、指标均注明 split、版本和聚合方式。表 VIII 仅在对应验收通过后由论文端移除 Pending；不改旧清单数字，不拼接不同协议。
