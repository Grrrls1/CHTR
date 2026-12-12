# CHTR 逐笔快速核验、筛选、划分与旧 CVAT 任务清理

更新：2026-12-12。当前工作是质量判定，不修改原 mask、轨迹或 LMDB。推荐使用独立本地页面，避免为了简单判定再次创建数百个 CVAT Task/Job。

## 1. 已准备好的数据与入口

解释器：`/home/lkh/anaconda3/envs/test/bin/python`，以下命令从 CHTR 根目录执行。

| 用途 | 原划分 | 已有/本轮候选 | 位置 |
| --- | --- | --- | --- |
| train 数据审计 | train | 既有 Top3：15333 图 | `data/cvat_ranked_v1` |
| 核验规则试标 | val | 随机 30 图，1 包 | `data/quality_review_20261212_v2/val_packages` |
| 正式诊断候选池 | test | 随机 300 图，6 包 | `data/quality_review_20261212_v2/test_packages` |

val/test 候选是从各自原 ready 池均匀无放回随机抽取，种子 20261212；没有按模型表现或质量分数过滤。抽取清单分别在 `val_selection/selection.json`、`test_selection/selection.json`。排序只影响显示，不影响随机纳入。

300 张是本次冻结的候选池规模，不保证最终通过数或统计效力充分。记录所有拒绝、不确定和不适用，不因看到模型收益而追加有利样本。规则若在 val 发现需调整，先固定协议，再正式审核 test。

本轮选样读取源 LMDB 时使用 readonly；新包为独立导出副本。它们尚未人工审核，也尚未上传为新的 CVAT 任务。

## 2. 启动与恢复

先试标 val：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/stroke_quality_review.py \
  --root data/quality_review_20261212_v2/val_packages \
  --output data/quality_review_results_20261212_v2/val \
  --split-file models/data_splits/full_character_v1.json \
  --reviewer lkh --scope mask_path --port 8765
```

打开 <http://127.0.0.1:8765>。本轮已启动这个 val 入口；若进程已退出，重复命令。前台运行时 Ctrl+C 退出；用完全相同参数重启，恢复到未审核项。只监听 localhost，不需要修改或重装 CVAT。

正式审核 test 时使用独立结果目录和端口：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/stroke_quality_review.py \
  --root data/quality_review_20261212_v2/test_packages \
  --output data/quality_review_results_20261212_v2/test \
  --split-file models/data_splits/full_character_v1.json \
  --reviewer lkh --scope mask_path --port 8766
```

train 审计可复用全部旧包，不必重新导出或上传：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/stroke_quality_review.py \
  --root data/cvat_ranked_v1 \
  --output data/quality_review_results_20261212_v2/train \
  --split-file models/data_splits/full_character_v1.json \
  --reviewer lkh --scope mask_path --port 8767
```

数据源、split、审核者或 scope 变化会拒绝复用旧数据库；需要另建结果目录。支持单包 `--root .../batch001`。输出必须位于源包根目录之外。

## 3. 一眼判定的操作与标准

| 操作 | 作用 |
| --- | --- |
| `1` | 当前一笔在既定范围内通过；保存成功后推进 |
| `2` | 当前一笔明确不通过；不强制填写原因 |
| 空格 | 不确定，进入待复核队列，不自动通过 |
| Backspace | 返回上一项，允许改判；保留事件历史 |
| 整字最后的 `1/2` | 独立检查漏笔、多笔和顺序；不替代单笔检查 |
| 导出与备份 | 新目录中的 CSV/JSONL、汇总、事件与 SQLite 快照 |

默认 `mask_path` 表示按以下范围综合判定：

1. 当前 mask 归属于当前笔画，主要笔段完整，无明显串到其他笔画或错分；交叉处允许共享像素。
2. 路径沿对应笔段行进，没有明显偏离、错误连接、缺段或不合理绕行。
3. 首点、终点和箭头方向合理。无法由静态图明确判断的历史方向/笔顺，标“不确定”。
4. 结构检查确认原图中是否有未标的整笔、额外笔画或编号顺序问题。

细微边界偏差的容忍度先用 30 张 val 试标形成简短规则，正式 test 前固定。不要为了速度把看不清的样本判通过，也不要以单一自动 IoU 阈值代替人工判断。IoU/排名在快速核验页面默认不显示。

**宽度不在默认通过范围内。** 可切换查看原始 XYW 渲染，但输出始终 `widths_verified=false`。如果只想看 mask，可以另开 `--scope mask` 的结果目录；这种记录不能导出为路径参考。

可选错误标签：局部缺失、整笔缺失、多笔、归属、顺序、路径/首尾、方向不确定、其他。只按 `2` 不会自动归因为“局部缺失”。这些标签描述当前源标签，不是尚未运行的模型预测错误。

长按按键、保存失败、图像未加载、输入备注时都不会自动连续审核。多个页面修改同一条记录会检测 revision 冲突，冲突后刷新核对，不能覆盖其他页面的新判定。

## 4. 哪些样本保留，以及 train/val/test 怎么做

保留既有 `models/data_splits/full_character_v1.json`，不重新做 80/10/10：

| 原划分 | 原 ready 图数 | 允许用途 |
| --- | ---: | --- |
| train | 56622 | 模型训练、训练数据审计；当前 Top3 属于这里 |
| val | 8121 | 核验规则、缺失比例、匹配/失败处理、参数和选优 |
| test | 6714 | 锁定规则后的最终系统评价和人工核验诊断 |

筛选只在原划分内部产生子集，不把“同一字三个候选”重新分成 train/val/test，不为了补字符覆盖从 test 借训练样本。脚本检查原 split 哈希、ID 互斥和已声明的近重复分组，不重新声称做了穷尽的近重复检测。

筛选规则：

- **单笔参考**：该笔 `accepted` 且审核 scope 包含 mask、路径、方向、首尾点。即使整字因另一笔或漏笔被拒绝，这一笔仍可独立保留。
- **完整整字参考**：所有已有笔画都 accepted，并且独立整字结构 accepted。任何 pending/uncertain/rejected 都不能整字通过。
- **部分完成**：已出现 rejected 但其他笔未审，质量状态可以 rejected，`review_complete` 仍为 false。
- **不确定**：保留待复核，不自动当失败样本删除或转成通过。
- **错误的源标签**：保留审计记录，未经修正不作为精确几何真值；不能只凭“缺失”标记推断缺失部分的正确路径。
- **unknown split**：单列，不能自动用于独立测试。

宽度指标只能称相对于原数据集宽度标签的误差，不能称相对于人工核验宽度的误差。

正式实验仍需保留完整原 test 的系统评价。人工通过 test 子集用于受控诊断，其通过率只代表此次候选池；不能代表全库自动标签通过率。

## 5. 导出、筛选与恢复数据

页面点击“导出与备份”，或者停止服务后执行：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/stroke_quality_review.py \
  --root data/quality_review_20261212_v2/val_packages \
  --output data/quality_review_results_20261212_v2/val \
  --split-file models/data_splits/full_character_v1.json \
  --reviewer lkh --scope mask_path --export-only
```

输出在结果目录 `exports/<UTC时间_唯一后缀>/`：

```text
stroke_reviews.csv / .jsonl
character_reviews.csv / .jsonl
events.jsonl
summary.json
manifest.json                  # 文件 SHA256
reviews.sqlite3                # 在线一致性备份，用于恢复
```

从某次实际导出创建服务器用清单，替换下面的导出路径：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/filter_chtr_quality_review.py \
  --export /absolute/path/to/exports/UTC_unique \
  --split-file models/data_splits/full_character_v1.json \
  --output /absolute/path/to/new_filtered_manifests --scope mask_path
```

输出按 train/val/test/unknown 分开的 accepted 单笔 JSONL 和 accepted 整字 ID。它不会修改 LMDB，不会把审核状态自动合并到旧训练集，也不会把未通过/未审核样本填成通过。保存导出文件的哈希，手工修改导出会导致筛选拒绝。

恢复：停止对应服务；创建新的空结果目录，把导出的 `reviews.sqlite3` 复制到该目录，然后以相同 root/split/reviewer/scope 启动，`--output` 指向新目录。不要只复制正在写入的裸数据库文件而遗漏 WAL；优先使用脚本生成的快照。转移设备时连同完整 package、原 split 和导出一起保留。原数据标签导回 CVAT/LMDB 与审核结果恢复是两套流程。

## 6. 如何清理旧 CVAT 批量任务和 Job

CVAT 删除 Task 时会同时删除其关联 Job、标注和服务端数据；不需要逐个删 Job。本脚本保留 Project，不删除数据库、Docker 卷或本地 package。官方说明：[TasksApi destroy](https://docs.cvat.ai/docs/api_sdk/sdk/reference/apis/tasks-api/#destroy)。

### 6.1 本轮已有的离线清理计划

`data/cvat_cleanup_plan_20261212.json` 根据 `data/cvat_upload_v1.json` 生成：

- Host、组织和源包位置绑定原上传日志。
- Project ID：1。
- Task：225 个，ID 2–226，对应 `CHTR-batch001`～`CHTR-batch225`。
- 不扫描其他项目，不按“名字里有 CHTR”全站删除；手工存在而被上传器保留的任务不纳入。

这是上传日志记录，**不是本轮已登录 CVAT 后确认的实时清单**。snapshot/delete 阶段会在线核对任务名称、项目、标签、标注、Job 和图像元数据。任务改名、移项目或快照后有变化会停止。

### 6.2 先快照，不删除

在终端运行，脚本询问用户名和隐藏输入的密码；也支持已有 `CVAT_TOKEN` 或用户名/密码环境变量，不把密码放进命令或聊天：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/cvat_cleanup.py snapshot \
  --plan data/cvat_cleanup_plan_20261212.json \
  --snapshots data/cvat_cleanup_snapshots_20261212
```

快照保存每个任务的当前 API 标注、标签、任务设置、Job 状态、图像元数据和哈希；同时确认本地 images.zip/XML 与原上传签名一致。**这是标注恢复资料，不是 CVAT 官方完整 Task ZIP 备份。** 原始本地 package 是图像来源，必须保留。已有人工编辑的重要任务，建议另在 CVAT Actions → Backup task 下载官方任务备份，验证成功后再清理。普通 CVAT 导出/导回仍见 [CVAT.md](CVAT.md)。

### 6.3 看完清单和备份后，显式执行删除

先停止他人/其他页面编辑这批旧任务。以下精确确认词只对应当前计划；计划重新生成后确认词也会变：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/cvat_cleanup.py delete \
  --plan data/cvat_cleanup_plan_20261212.json \
  --snapshots data/cvat_cleanup_snapshots_20261212 \
  --confirm DELETE-project-1-225-51a8219c
```

删除不可撤销；会删除这 225 个 Task 和关联 Job。脚本在第一次删除前检查全部任务与快照一致，并在每次删除前复查。仍无法让跨网络的检查与删除成为服务端原子事务，因此删除期间不要继续编辑。已删除 ID 写入 `deletion_receipt.json`；若中途断网/部分删除，不盲目重复整条命令，先核对 receipt 和服务器。可用 `plan --state 原上传日志 --task-id 剩余ID --task-id 另一剩余ID --plan 新计划文件` 只为剩余任务生成计划，再生成新快照。响应丢失时先查服务端，不能只按 receipt 推断任务仍存在。

本轮只生成了离线 plan，未登录、未快照、未删除任何远端任务。当前会话没有 CVAT API 凭证，浏览器连接也不可用；可以在自己的终端使用上述交互登录，不必将密码提供给助手。

旧上传日志必须保留归档。删除后不要拿它再运行旧 uploader；旧 task_id 已失效。新的上传使用新的 Project、任务前缀和 state 文件。

## 7. 如果仍希望在 CVAT 查看新候选

快速判定不需要 CVAT，可以直接用第 2 节页面。新候选包同时保持现有 CVAT 格式；若仍需上传，使用真实已有 uploader：

```bash
# 本地预检，不登录、不创建任务。本轮两条均已通过。
/home/lkh/anaconda3/envs/test/bin/python data/upload_chtr_cvat.py \
  --root data/quality_review_20261212_v2/val_packages --dry-run
/home/lkh/anaconda3/envs/test/bin/python data/upload_chtr_cvat.py \
  --root data/quality_review_20261212_v2/test_packages --dry-run

# 真实上传：交互登录。新 Project 和独立 state，不覆盖旧任务。
/home/lkh/anaconda3/envs/test/bin/python data/upload_chtr_cvat.py \
  --root data/quality_review_20261212_v2/val_packages \
  --project-name CHTR-quality-v2-val --task-prefix CHTR-qv2-val- \
  --state data/quality_review_20261212_v2/val_upload_state.json

/home/lkh/anaconda3/envs/test/bin/python data/upload_chtr_cvat.py \
  --root data/quality_review_20261212_v2/test_packages \
  --project-name CHTR-quality-v2-test --task-prefix CHTR-qv2-test- \
  --state data/quality_review_20261212_v2/test_upload_state.json
```

共创建 7 个 Task，而非 225 个；当前每包最多 50 图，旧 uploader 的 segment_size=100，因此这些小 Task 不会因图数自动拆成多个普通 segment Job。实际 Job 数仍以服务器返回为准。

CVAT 原来的 XML 导入器处理几何标注，不会把“没有改过几何”自动解释为人工通过。只判定时以快速页面的 SQLite/导出为权威；若在 CVAT 实际修正了几何，先从 Task 级导出，按 CVAT.md 用同一包导回独立 LMDB，并重新导出该数据版本、使用新结果目录审核，不能复用旧资产哈希下的判定。

## 8. 后续增加候选

新脚本支持显式原 subset，所有输出拒绝覆盖。例如另开一个不同种子的 val 候选计划：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/prepare_chtr_quality_review.py \
  --lmdb data/chtr_mmah_lmdb --split-file models/data_splits/full_character_v1.json \
  --subset val --count 30 --seed 20261213 --batch-images 50 \
  --output /absolute/path/to/new_selection \
  --export-root /absolute/path/to/new_packages
```

相同 seed 重抽会得到相同候选。不同 seed 可能重叠，脚本不会保证多轮候选互斥；不要把它当作自动补充未审核样本工具。正式 test 扩容需先规定候选序列和停止规则，记录重叠并冻结新版本。

## 9. 实际验证记录

- 新增快速审核后端/前端、划分内随机准备、审核结果筛选、精确清理计划/快照/删除工具。
- 新旧后端共 59 项 unittest 通过（移除测试夹具的重复收集）；JS 模拟 DOM 测试覆盖长按、保存失败不推进、未载入禁止判定、输入焦点屏蔽。
- 已用真实 LMDB 导出 val30/test300，两个根目录的 uploader dry-run 通过；未登录上传。
- 新导出 330 张图、3381 笔的源资产哈希均核对通过；真实 val30 做了独立临时 LMDB 往返，XYW 精确保留，导回仍为未审核状态。
- 本机 val 服务已启动，HTTP 读到真实样本、正确 val 身份及 336 个 pending 项；没有生成真实人工通过记录。
- 浏览器自动化宿主不可用，未完成页面截图与真实浏览器按键视觉验收；开始正式审核前用 val 检查叠图、透明度、方向和缩放是否清楚。
- 原标签和旧 CVAT 任务未修改；未运行训练。测试夹具中的通过/拒绝仅用于工程测试，不是用户审核结果。
