# 使用 CVAT 人工修正 CHTR 标签

**只做快速质量判定、不修改几何标签时，使用 [逐笔快速核验与旧任务清理](QUALITY_REVIEW.md)。**
该流程提供独立 SQLite 保存、1/2 按键、原 train/val/test 保留及新的 val/test 随机候选包，无需重新上传 CVAT。
本页以下内容仍用于需要实际修正 mask/轨迹的 CVAT 往返流程。

现有自动标签可导入 CVAT 修改，再生成独立 LMDB。原始 LMDB 只读，已有输出拒绝覆盖。
图像使用 `image_key` 的 256×256 规范化画布，不能替换成未配准的原图。

## 环境和入口

从仓库根目录运行。导出/导入需要 `numpy`、`opencv-python`、`lmdb`；集成测试另需现有 `torch`。
本机使用 `/home/lkh/anaconda3/envs/test/bin/python`，服务器使用自己的已配置解释器。
不需要安装 CVAT SDK。

```bash
/home/lkh/anaconda3/envs/test/bin/python data/export_chtr_cvat.py \
  --lmdb data/chtr_mmah_lmdb \
  --sample-id ccd_u06C38_15577 \
  --output data/cvat_yong_manual/package
```

`--sample-id` 可以重复使用；未指定时按 `--limit N` 选取前 N 个 ready 样本，默认一张。
当前仅导出完整轨迹 ready 样本，排除 pending。按指标逐字选优和分批导出见下一节。

## 按指标逐字选优，保留完整字符覆盖

默认每字最多保留 3 张候选：先优先选择指标齐全、mask 并集 IoU ≥0.95 的样本，
再按最差一笔轨迹 IoU、整字轨迹 IoU、mask 并集 IoU 从高到低排序，同分按 sample_id 固定顺序。
0.95 是软优先线，**不是删除条件**：即使该字全部低于优先线，也保留最佳候选并标为重点复核。
不足 3 张的字保留现有数量，每个目标字至少 1 张。自动排名不表示人工验收。

按用户要求，缺少完整轨迹的样本不参与；原始全库有 5,629 个字符，
其中 5,608 个至少有一张 ready 图，另 21 个只有 pending 样本的字排除。
这些排除情况写入 summary，不会以“完整覆盖全库所有字”的名义隐藏。

为精修训练集生成候选计划，使用现有固定划分的 train 样本，避免将 val/test 图片用于训练：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/select_chtr_cvat.py \
  --lmdb data/chtr_mmah_lmdb \
  --split-file models/data_splits/full_character_v1.json \
  --per-character 3 --mask-preference 0.95 --batch-characters 25 \
  --output data/cvat_selection_v1
```

该脚本验证划分元数据指纹，并强制核对 train 候选仍覆盖所有 ready 字符。
如果字符覆盖不完整会报错，不会从 val/test 偷补图片。`--split-file` 可省略，表示从全 ready 池选择，
此时计划不保证训练与评测隔离。

生成 `selection.json`（完整候选、排名、分数、批次和源记录哈希）、`candidates.csv`、
`summary.json` 和 `best_candidate_ids.txt`。最后一个文件每字一行，只是自动排名第一的候选 ID，
不是已经确认的金标清单。

一次导出全部批次：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/export_chtr_cvat.py \
  --lmdb data/chtr_mmah_lmdb \
  --selection data/cvat_selection_v1/selection.json --all-batches \
  --output data/cvat_ranked_v1
```

输出根目录中的 `index.html` 是批次导航，`labels.json` 可在 CVAT Project 配置一次。
每个 `batch001/`、`batch002/` 等目录都是完整且独立的 CVAT package：
保留同一字的全部候选，每包最多 25 个字、75 张图片，包含 images.zip、annotations.xml、sidecar 和 source。
`candidates.html` 可比较同字候选，显示三个指标及复核提示；CVAT 中按文件名排序不代表自动候选名次。
导出会验证所选源记录自制定计划以来未变化。`selection.json` 同时随包保存，导回 provenance 保留排名信息。

也可以仅导出指定批次，例如第二批：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/export_chtr_cvat.py \
  --lmdb data/chtr_mmah_lmdb \
  --selection data/cvat_selection_v1/selection.json --batch 2 \
  --output data/cvat_ranked_batch002/package
```

候选优先标记只反映 mask 是否低于优先线或排序指标缺失，不能判断笔顺、拆分或方向正确性。
看完同字候选后选择其中一张精修；同包中的其他候选可以原样保留，导回时也仍是未审核候选。
导入某一批使用该批目录，例如 `--package data/cvat_ranked_v1/batch001`。
不要对只审核了部分候选的一整批声明 `--reviewed-fields` 全部完成。

输出：

```text
package/
  images.zip                创建 CVAT 任务时上传的图片
  images/<sample_id>.png     规范化整字图
  annotations.xml           上传到已创建任务的自动标签
  labels.json               创建任务时粘贴到 Raw 标签配置
  dataset.zip               图片和 XML 的归档副本
  chtr_sidecar.json          来源、原始元数据、资产哈希及关联信息
  source/<sample_id>/        原始轨迹、逐笔 mask、可选原图
```

`chtr_sidecar.json` 和 `source/` 要一直保留在本地，导回依赖它们恢复逐点宽度和核验源资产。
CVAT 只需上传图片和 XML，不需要 sidecar/source。`dataset.zip` 不替代任务创建步骤；
本流程采用已有任务的 Upload annotations，避免不同数据集导入器对 mask/属性支持的差异。

## 在 CVAT 中导入已有标签

1. 创建一个新的图片标注任务，例如 `CHTR-永-pilot`。
2. 在标签配置的 **Raw** 页面粘贴 `labels.json` 的完整 JSON。
   如果任务属于项目，先在项目级配置这些标签；两个标签及全部自定义属性都必须存在。
   Raw 要求属性的 `values` 数组非空：空白文本使用 `[""]`，默认不勾选的复选框使用 `["false"]`。
3. 上传 `images.zip` 创建任务，保留文件名和图片尺寸。
4. 在任务 **Actions → Upload annotations** 选择 **CVAT for images 1.1**，上传 `annotations.xml`。
5. 打开 Job，能看到每笔独立的 mask，以及关联的轨迹折线。

上传 annotations 会替换该任务现有标注。人工修改后先导出保存，不要再次上传初始 XML 覆盖工作。
官方：[导入流程](https://docs.cvat.ai/docs/dataset_management/import-datasets/)、
[CVAT 格式](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/)、
[画笔工具](https://docs.cvat.ai/docs/manual/advanced/annotation-with-brush-tool/)。

## 一条命令批量上传到 CVAT

`upload_chtr_cvat.py` 通过官方 REST API 创建/复用 Project，并为正则匹配到的每个 batch 创建一个 Task，
上传 images.zip，再将 XML 的 mask、折线和属性转换为 API 标注 JSON 写入。
标注按服务端图片文件名匹配，不依赖上传前后帧序号一致；mask 重叠、UID、笔顺属性和轨迹点序保留。
不需要安装 CVAT SDK，使用现有 Conda 环境中的 requests。

先本地预检（不连接 CVAT、不创建任务）：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/upload_chtr_cvat.py \
  --root data/cvat_ranked_v1 --batch-regex 'batch[0-9]{3}' --dry-run
```

上传全部 225 个包：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/upload_chtr_cvat.py \
  --host http://localhost:8080 \
  --root data/cvat_ranked_v1 \
  --project-name CHTR-manual-v1 \
  --batch-regex 'batch[0-9]{3}' \
  --state data/cvat_upload_v1.json
```

程序预检文件后，在终端询问 CVAT 用户名和隐藏输入的密码，不将密码存入进度文件。
也支持环境变量 `CVAT_USERNAME`/`CVAT_PASSWORD`，或 Personal Access Token 环境变量 `CVAT_TOKEN`；
不要把密码作为命令行参数或粘贴到聊天里。
如果你的 Project 名称不同，替换 `--project-name`；已有项目也可以改用 `--project-id 12`（数字从项目 URL 获取）。
Project 名称不存在时自动创建并使用根目录 labels.json 配置标签；存在时校验配置，不修改已有标签。
组织内项目需追加 `--organization 组织slug`，并在后续恢复时保持相同。

任务名为 `CHTR-batch001`～`CHTR-batch225`。每个 Task 使用 image_quality=100、segment_size=100，
顺序导入并等待图片处理完成后才继续写入标注，不会同时提交 225 个图片处理作业。
可先限定某一批，例如 `--batch-regex 'batch130'`，之后使用同一进度文件运行全部匹配规则即可继续。

进度持久化在 `--state` 文件中。中断、断网后直接重复相同命令，会继续已有阶段并跳过已完成任务。
程序创建 Task 后会记录 ID；对标注写入响应丢失的情况，恢复时发现服务端已有标注就保留，不重复覆盖。
不要删除进度文件；已完成 Task 若被改名、移出 Project 或本地包内容改变，脚本会停止，要求检查对应状态。

对**之前手工创建的同名 Task**，默认保留并记为 `existing_preserved`，不覆盖其标注。
如果该 Task 的图片已处理完成、文件名与本批完全一致，但还没有任何标注，
可显式追加 `--adopt-empty-tasks` 补入标注；已有非空标注仍保持原样。
只有已经初始化好图片的手工 Task 才允许采用此方式；不会盲目重发图片上传请求。

测试命令：

```bash
/home/lkh/anaconda3/envs/test/bin/python -m unittest models.tests.test_cvat_upload -v
```

这是脚本和本地接口模拟测试。真实上传需登录你正在运行的 CVAT；仅通过 dry-run 不表示服务端已导入。
官方接口说明：[REST API](https://docs.cvat.ai/docs/api_sdk/api/)、
[命令行工具](https://docs.cvat.ai/docs/api_sdk/cli/)。

## 连续编辑已有 mask

当前本机 CVAT 的 Edit 菜单提示为 **Shift + Double click**：

1. 结束当前绘制/编辑操作，选中目标 `stroke` mask；必要时先隐藏 `trajectory` 折线。
2. 按住 **Shift**，在该笔画的 mask 上双击，直接进入编辑，无需展开对象菜单。
3. 用画笔补像素、橡皮擦除，按 **N** 或顶部完成按钮提交当前 mask 的修改。
4. 对下一笔重复 Shift + 双击；定期 **Ctrl + S** 保存整个 Job。

交叉处不好选中时，先在右侧选中对应笔画，再在它非交叉的区域操作，或暂时隐藏遮挡对象。
每笔仍然是独立 mask，需要明确当前编辑目标。
**Shift + N 是重新绘制形状，不是修改已有 mask 的快捷方式。**

保持 **Remove underlying pixels / 移除底层像素** 关闭：CHTR 的交叉笔画允许共享像素，
启用该功能会在当前笔画绘制处删除其他 mask 的像素。
单笔修改完成与 Job 保存是两个操作，按 N 后还要保存 Job。

## 批量导出、修改、导回

建议先以 50～100 张整字为一个任务验证工作量。例如导出前 100 条 ready 样本：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/export_chtr_cvat.py \
  --lmdb data/chtr_mmah_lmdb \
  --limit 100 \
  --output data/cvat_batch001/package
```

这会生成一个含 100 张图的 `images.zip` 和对应的完整 `annotations.xml`，
每张图内已有全部逐笔 mask/轨迹；不需要为每张图或每一笔创建任务。
也可以重复 `--sample-id` 精确指定本批样本。
`--limit` 按 ready ID 顺序截取，**不是每字挑一张**，不同导出命令使用相同 limit 会选到相同样本。
需要“每字一个代表样本”时，使用上面的逐字选优计划，不能用 `--limit 5608` 代替。

创建一个 CVAT Project 并配置一次 `labels.json`，以后各批任务选择该 Project 复用标签。
每批任务上传自身的 images.zip，再 Upload annotations 导入自身的 XML。
任务可通过 Segment size 拆成多个 Job，便于按小组图片安排进度；仍保留同一批 package。

逐张修改并保存后，从 **Task 级别**导出 **CVAT for images 1.1**，
使用同一批 package 导回：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/import_chtr_cvat.py \
  --package data/cvat_batch001/package \
  --annotations /path/to/batch001_cvat_export.zip \
  --output data/chtr_cvat_batch001_candidate \
  --widths auto
```

只修改部分笔画也可以；其他对象保留原标注并随整批导出，未改轨迹和 mask 会保留原始宽度。
当前导入器要求导出的图片集合与本批 package 完全一致，因此不要将单个 Job 的子集导出
与整批 package 混用。不同批的 package、导出文件和新 LMDB 一一对应。
进度尚不一致时不要对整批指定 `--reviewed-fields`；留为候选状态，完成对应范围审核后再明确记录。

## 修改约定

| 对象/属性 | 含义和操作 |
| --- | --- |
| `stroke` mask | 一笔一个独立对象。允许笔画交叉和像素重叠，不能合并成一张互斥标签图 |
| mask 的 `stroke_uid` | 笔画稳定身份，与对应轨迹相同。已有笔画保持此值 |
| mask 的 `stroke_order` | 从 1 开始的笔顺。修改后必须是连续且不重复的 1..K |
| mask 的 `stroke_type` | `编号_名称`，使用仓库 24 类映射 |
| `trajectory` 折线 | 有序 XY 路径；第一个点即起点；可拖动、增删路径点 |
| `trajectory` 单点对象 | 仅用于原始轨迹确实只有一个点的笔画 |
| 轨迹的 `reverse_direction` | 勾选后，导回时反转轨迹与逐点宽度，起点随之改变 |
| 轨迹的 `start_width_px` | 可选正数，覆盖最终方向的首点宽度直径；空值表示不覆盖 |
| `group_id` | 便于 CVAT 内联选对象；导回通过 `stroke_uid` 关联，不依赖分组或显示顺序 |

仅在 mask 上修改笔顺和笔画类型，轨迹通过 UID 自动跟随。调整笔顺不用修改 UID。
方向复选框在导回时才生效，CVAT 画布不一定会显示方向变化；导回后重新导出会将它重置为 false。
普通折线不直接表达逐点宽度，也不会自动生成新轨迹。

新增笔画时，创建 mask 和对应轨迹，给两者设置相同且不重复的 `stroke_uid`（例如 `new_001`），
并设置 mask 的笔顺和类型。单独画一个 mask 不能生成完整轨迹监督，导入器会拒绝。
删除笔画时同时删除对应 mask 与轨迹，再整理剩余笔顺。
拆分/合并同样需要维护完整的 mask/轨迹配对。

### 断笔连接与轨迹点编辑

先选中 `trajectory` 折线，显示顶点小圆点。当前本机实现的常用操作：

| 操作 | 方法 |
| --- | --- |
| 移动点 | 拖动已有顶点 |
| 插点/替换局部线段 | Shift + 左键单击原顶点 A，松开 Shift，单击添加新点，最后单击同一条轨迹上的原顶点 B |
| 删除点 | 顶点上右键 → Delete point；本机实现也支持 Alt + 左键单击，折线至少留两个点 |
| 延长末端 | Shift + 单击轨迹最后一个顶点，松开 Shift，依次添加点，按 N 完成 |
| 绘制中撤掉最近新点 | 右键；与已有顶点上的 Delete point 菜单区分 |
| 取消当前编辑 | Esc |
| 撤销/重做 | Ctrl + Z / Ctrl + Shift + Z（也支持 Ctrl + Y） |
| 保存 | Ctrl + S |

局部修改必须点击原顶点 B 来接回：A 与 B 之间旧的中间点会被替换，其他部分保留。
如果从中间点开始后直接按 N，可能保留前半段并重建余下尾段；不要把它当作局部接回的结束方式。

断笔分几种情况处理：

- 同一条轨迹中间走向错误或缺少合适的点：用上述 A → 新点 → B 替换对应线段。
- 轨迹提前终止：从最后顶点延长。单击另一条轨迹的端点不会把两个对象自动拼为一条。
- 同一笔的 mask 已是一个对象，但中间漏标了原图墨迹：Shift + 双击该 mask，Shift + 1 补涂，N 完成。
- 同一笔被标成两个独立 mask：可用 J 进入 Join，依次选中两块，再按 J 合并；Join 是区域并集，不自动填补两块之间的空隙。
  本机实现会让合并对象的 group 变为 0，并将两对象间不同的属性重置为默认值；两个 mask 的 UID 不同，
  合并后的 `stroke_uid` 因此可能变为空。合并后必须重新核对 UID、笔顺和笔画类型。
- 两条独立 `trajectory` 需要合成同一笔：Join 不支持折线，需要重画成一条连续轨迹、移除旧轨迹，并检查与最终 mask 的 UID 一一对应。
  最终每笔恰好一个 mask 和一条 trajectory，笔顺为连续的 1..K；两个折线使用相同 UID 会被导回器拒绝。

两个 group 均包含 mask + trajectory 且确属同一笔时：先记下准备保留的 UID；
仅 Join 两个 mask，给新 mask 填回该 UID、正确笔顺和类型；
保留第一段轨迹，从其最后顶点 Shift + 单击后延长，沿第二段走向补到末端，按 N 完成，
再删除第二条旧轨迹。单击第二条轨迹的顶点不会自动拼接它的点序列。
如果第一段方向不合适，可直接重画完整轨迹；最终轨迹的 UID 与新 mask 相同。
可按 G 进入分组，选中新 mask 和最终 trajectory，再按 G 结束。
group 只表示归组，导回按 `stroke_uid` 配对；合并后还需将其后各笔的 `stroke_order` 调整为连续 1..K。

只连接确属同一书写笔画的部分，不因相交或接触就合并不同笔画。
如果原图本身断墨，mask 应忠实保留空隙；当前数据每笔为一条连续且宽度为正的路径，
跨越断墨区的渲染可能产生细连接。制作首批高质量样本时优先选择该字其他完整候选，
避免通过涂实原图空白来掩盖这种表示限制。

### 查看逐点宽度的实际效果

CVAT 中的折线只显示 XY；改变折线显示粗细不会改变 LMDB 的逐点宽度。
`start_width_px` 只覆盖首点直径，也不在 CVAT 内实时渲染。因此不能仅凭 CVAT 的中心线确认宽度审核完成。

可生成配套的本地宽度复核页，直接读取导出包保存的 LMDB 原始逐点宽度：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/review_chtr_cvat_widths.py \
  --package data/cvat_ranked_v1/batch130
```

用浏览器打开 `data/cvat_ranked_v1/batch130/width_review/index.html`，或刷新该批 `candidates.html`，
点击候选下面的“查看逐点宽度与渲染”。页面为独立 HTML，无需启动服务。
选择某一笔后，可对照原图、该笔 mask、真实宽度渲染及差异图；
滑块、宽度曲线和图上单击均可选点，显示 XY、宽度直径、半径及等比例宽度圆。
红色表示渲染超出 mask，蓝色表示 mask 未被渲染覆盖，灰色表示重合。
渲染与导回器使用相同的 `render` 和 2 倍超采样，宽度单位均为 256 画布上的像素直径。

**默认页是原始数据快照，不包含 CVAT 中尚未导出的修改。**
修正后从 CVAT 导出完整 Task 的 `CVAT for images 1.1` XML/ZIP，再生成导回预览：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/review_chtr_cvat_widths.py \
  --package data/cvat_ranked_v1/batch130 \
  --annotations /path/to/cvat_export.zip \
  --widths auto \
  --output data/cvat_ranked_v1/batch130/width_review_corrected_v1
```

预览复用导回器的 mask/轨迹解析、宽度估计、方向反转和首点覆盖逻辑，不写入 LMDB。
`auto` 下未改几何的笔画仍保留原始宽度；要复核全部重新估计的结果，使用 `--widths estimate`，
最终导回时也应使用相同参数。每次生成使用新输出目录，拒绝覆盖。
页面用于检查，不编辑宽度，也不自动记录人工审核完成。

## 多人分工与复核

推荐共用一个 CVAT 服务，以现有 batch Task 中的 Job 为分工单位。
当前上传器设置 `segment_size=100`，每批最多 75 张图，正常情况下每个 Task 只有一个标注 Job，
同字的候选留在同一批。按批分配可避免同一字由多人各自选择、重复精修。

1. 在同一 CVAT 服务创建成员账号；创建 Organization，将标注员加入并设为 Worker。
2. 如果项目在 Personal workspace，在 Project 的 **Actions → Organization** 中选择目标组织并确认转移。
   此操作转移现有项目，不需要重新上传数据。CVAT 的“Distribute among users”不在个人工作区提供。
3. 在 **Jobs** 页筛选本项目、未分配、未完成的标注 Job；已开始的工作继续保留给原标注员。
4. 用 Ctrl/Shift 多选或 Select All 选中 Job，打开 **Actions → Distribute among users**。
   填写多个用户名，检查 Preview 后点击 Distribute；也可上传无表头、每行一个用户名的 CSV。
   系统按 Job 列表顺序轮流分配；它不按笔画数或修补难度平衡工作量。
5. 成员在 Jobs 页筛选自己的 Assignee，进入任务修改并保存。
6. 初修完成后，将 Job 的 Stage 改为 **Validation**，Assignee 改为复核员；复核员通过或提出问题。
   宽度审核仍需配套复核页，不能仅看 CVAT 中的细折线。

注意：全选只覆盖当前页可见资源，翻页会清空选择；调整每页数量或逐页分配。
先分少量批次统一标准，再分剩余数据。每字只选一张精修；
同批其他候选没有审核过时，不要因为 Job 完成就将整批所有候选都标成人工金标准。

宽度复核页的图片、渲染和逐点数据均内嵌在 `width_review/index.html` 中，可以单独发给对应标注员，
无需提供 LMDB 或 `source/`。当前已生成 batch130 的原始宽度页；其他批次需要运行同一生成命令。
可统一放在团队可访问的文件服务上，与 CVAT Job 链接一起发放。
原始页不随 CVAT 修改更新；修改后需要导出 XML/ZIP，再生成带 `--annotations` 的新快照。

其他人必须能访问 CVAT 所在主机；他们浏览器中的 `localhost` 指向各自电脑。
局域网部署可按官方安装文档设置 `CVAT_HOST` 为服务主机的 IP/域名；异地团队需已有可达的域名或 VPN。

官方说明：[Organization](https://docs.cvat.ai/docs/account_management/organization/)、
[批量分配 Job](https://docs.cvat.ai/docs/workspace/jobs-page/#distribute-jobs-among-users)、
[批量选择](https://docs.cvat.ai/docs/workspace/bulk-actions/)、
[手动质量复核](https://docs.cvat.ai/docs/qa-analytics/manual-qa/)、
[部署与访问地址](https://docs.cvat.ai/docs/administration/basics/installation/)。
不要使用 polygon 替换 mask，也不要把多点 points 对象代替有方向的折线；当前导入器会明确拒绝。

## 导回新的精修候选集

在 CVAT 导出任务，格式选 **CVAT for images 1.1**；可使用导出的 ZIP 或其中的 `annotations.xml`。

```bash
/home/lkh/anaconda3/envs/test/bin/python data/import_chtr_cvat.py \
  --package data/cvat_yong_manual/package \
  --annotations /path/to/cvat_export.zip \
  --output data/chtr_cvat_yong_candidate \
  --widths auto
```

宽度策略：

- `auto`：mask 和轨迹未改时精确保留原宽度；任一发生变化或新增笔画时，按修正 mask 的距离变换估计直径。
- `preserve`：只允许 mask/XY 未改的导回；可调整笔顺、类别、反转方向或显式首点宽度。发现几何修改即报错。
- `estimate`：全部笔画重新估计宽度。

距离变换是几何近似，不代表真实压力；轨迹落在 mask 外时估计宽度最低为 1 px，不会自动吸附或修复路径。
这类笔画仍需复核。修改 mask 后保留下来的旧 XY 也不会自动变成正确中心线。
CVAT XML 坐标通常保留两位小数；未改路径匹配原始坐标的两位小数表示后恢复源浮点精度，
真正修改的路径使用 XML 中的坐标。

默认所有导回记录为 `imported_unreviewed`，即使有修改也不会被程序当作人工金标。
完成实际审核后，可显式记录审核人及**此次所有图片**已审核的字段，例如：

```bash
/home/lkh/anaconda3/envs/test/bin/python data/import_chtr_cvat.py \
  --package data/cvat_yong_manual/package \
  --annotations /path/to/cvat_export.zip \
  --output data/chtr_cvat_yong_mask_reviewed \
  --reviewer lkh --reviewed-fields masks order types
```

只有 `masks order types trajectories widths` 五项全部明确确认，`manual_review` 才为 true。
如果一批图片审核进度不同，先按审核范围分别导出/处理，不要对整批声明已审核。

输出包含 `data.mdb`、类别表、summary、manifest 和 `import_report.json`；新增元数据
`annotation_provenance` 保存原始元数据、修改明细、来源哈希和审核范围。
IoU 以 2 倍超采样重新计算，旧自动质量分数仅保留在来源元数据中；几何质量通过与人工审核是独立条件。
这是独立的新数据版本，不能直接沿用旧 `full_character_v1.json` 的元数据指纹。
正式训练前需另建覆盖精修/无标签数据及评测隔离的新清单；当前脚本不改训练配置、不启动训练。

## 一张真实图的本地完整测试

```bash
/home/lkh/anaconda3/envs/test/bin/python -m unittest models.tests.test_cvat_annotations -v

/home/lkh/anaconda3/envs/test/bin/python data/smoke_chtr_cvat.py \
  --lmdb data/chtr_mmah_lmdb \
  --sample-id ccd_u06C38_15577 \
  --output data/cvat_smoke_yong_v1
```

输出目录必须尚不存在。真实“永”字含 5 笔、403 个轨迹点。
测试包含：未修改导回后所有原始 NPZ 数组/图片/mask 完全一致；模拟第一笔平移、第二三笔交换笔顺、
第四笔反向并倒置 XML 对象顺序；确认修改按属性生效；通过现有 `CHTRModelDataset` 严格校验及组 batch；
再导出、导回一次验证不重复反向和不丢宽度。

查看 `report.json`、`preview.png` 或 `preview.html`。
该测试不需要 CVAT 服务，**模拟修改不是人工校正，也不等于 CVAT 服务端/UI 已验证**。
`package/` 可直接用于之后的真实 CVAT 导入试标；不要把 `edited/` 中故意施加的模拟改动作为金标训练。
