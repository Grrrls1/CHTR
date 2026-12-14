# BOOK 原五份清单 · 四字预览

[共](ccd_u05171_123058.png) · [班](ccd_u073ED_42741.png) · [旨](ccd_u065E8_28145.png) · [伴](ccd_u04F34_46127.png) · [共的逐笔拆分](ccd_u05171_123058_trace.png) · [483 字候选表](book483.csv)

原图中「共」左竖左侧有短横。参考第 1 笔仅保留右段，参考第 2 笔左竖也未包含左伸部分。参考第 4 笔是下方长横。该局部在自动分笔时已缺失，参考 XYW 亦缺失。B、T 预测第 1、2 笔同样未覆盖左段，A 和 R4 均没有恢复，导出与评分一致。C 的第 2 笔包含左侧片段，但第 1、2 笔重复分解左竖，整体有 11 笔及错误连接。另看 B/T 第 6 笔，Mask 覆盖较全，点层重绘将横向墨迹缩短，R4 仅部分补偿。拆分图蓝色是相对各自掩码的漏画，橙色为多画。CSV 最接近参考编号只作事后观察，不作校正或重排。四字均待人工核对，保留原论文图。

[前 20 张联系表](top20.png) · [作者核对表](checklist.md) · [班的论文版预览](ban_example.pdf)

服务器 CHTR 根目录下 models/runs/paper_r4/20261214_2144/V0/ 放置 BOOK483.zip、gallery/index.html、paper/ 及 paper_candidates.zip。离线请完整解压，直接打开 gallery/index.html，收藏后导出 CSV。目录包含原图，按交接保存在服务器；Git 只保留四字预览、联系表、示例和导出程序。book483.csv 与候选脚本输出按 LF 归一后相同。483 字逐列核对完成，无越界、无失败。143 份初筛与「共」共 144 套，保留旧 CASIA 行与旧论文图。每份含两域 14 张原分辨率无文字单图、300 dpi PNG、矢量文字 PDF、元数据和英文图注。原图 1 未改动。

依次以 Slurm 提交 models/scripts/paper64/cpu.sh gallery.py gallery 和 models/scripts/paper64/cpu.sh gallery.py paper（8 核，36 GB）。对自选样本可在 paper 后追加 selected_ids.csv 路径。新批次请设置 PAPER_RUN 指向新目录。代码基于 5da8c2d。原论文、旧缓存与交接文件均未改动。
