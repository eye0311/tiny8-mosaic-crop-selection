# VisDrone test-dev 唯一盲测封盘协议 · 2026-12-24

Archived pre-registration. The original evaluation is closed. See README.md for independent use and the r1 validation change.

## 1　对象与出处

仅使用以下 23 个 last.pt。P2 每个种子各十个方法，去 P2 为 s0 三方。默认 Tiny8 固定 K=8、τ=4.0。所有摘要均与同一权重的历史 val 960、640 导出元数据比对。JSON 的 val_provenance 记录 46 个出处。

去 P2 的 stage4_nop2_Tiny8_s0 为简称，实际权重所在目录为 stage4_nop2_M2_Tiny8_s0。Full960 为 b4，Select 为 Select-Mosaic，Kim 为 Kim-SAM adapted augmentation-only，MultiScale 为原生多尺度 b4。排除 best.pt、Tiny4、Tiny16、Tiny8_tau8、去 P2 的 B、SDS 及切片推理。

|组别|方法|项目相对路径|SHA-256|
|---|---|---|---|
|P2_s0|A|`runs/detect/stage2_A_640_s0/weights/last.pt`|`dc507e555930e4cadcbc322ec9cb4c638d283e156234d96ff3e32772c2924d67`|
|P2_s0|B|`runs/detect/stage2_B_interp960_s0/weights/last.pt`|`eb1cc2d896ae01496a1cd45a3c293cfa5e6c4eaf281bfa54713a86911a84f316`|
|P2_s0|C|`runs/detect/stage2_C_orig960_s0/weights/last.pt`|`4f19b9da327138a77698c22e931f0c4d1ca908083e8dabe40a2b0c09a29d15ef`|
|P2_s0|Rand8|`runs/detect/stage3_M2_Rand8_s0/weights/last.pt`|`58b0becb24b140a5e2385987d4c9facb07a1d4373f7cc01bb82638bbd79480af`|
|P2_s0|All8|`runs/detect/stage3_M2_All8_s0/weights/last.pt`|`de996c34d23b67e22d1c71a65201516d0436368009bd55aa0be4f3159cc2547e`|
|P2_s0|Tiny8|`runs/detect/stage3_M2_Tiny8_s0/weights/last.pt`|`2c51b8f8694612b2fecd0347dc1c72c3237c2c22b736c888f8b4560357b23b3a`|
|P2_s0|Full960|`runs/detect/stage4_full960_b4_s0/weights/last.pt`|`86ee0cda87f2d458f2ea80193450d80fa320114c9cecd5600fe740e943fd5975`|
|P2_s0|Select|`runs/detect/stage4_p0_select_mosaic_s0/weights/last.pt`|`beb7cf1fb86bde00076fe51634fc0a4ccae57801f261ac80453d19b3e9e178b3`|
|P2_s0|Kim|`runs/detect/stage4_p0_kim_sam_s0/weights/last.pt`|`9659a33bee10a9ca71e654a30b0620541d4e38e7c71d50833b50f1a2ab18548f`|
|P2_s0|MultiScale|`runs/detect/stage4_p0_multiscale_s0/weights/last.pt`|`4f359da3a2ae46e82c4906c234fc0c81baf136a2e100152266585a52f4bcb030`|
|P2_s1|A|`runs/detect/stage2_A_640_s1/weights/last.pt`|`75468a94cd17f3388c43ad6698962bc51c05c0a435674a057f5a5330a15ce101`|
|P2_s1|B|`runs/detect/stage2_B_interp960_s1/weights/last.pt`|`ab89f5775c8240de3900bf621a3519feb5a559b0236c28c388a006314ee00d59`|
|P2_s1|C|`runs/detect/stage2_C_orig960_s1/weights/last.pt`|`d92467b1c3aaf9ed39793f1a7a71d6f4f8f59b5699da21cf9812ad4c4146d8ec`|
|P2_s1|Rand8|`runs/detect/stage3_M2_Rand8_s1/weights/last.pt`|`472842338d53ec71eca430a88da671d3a0401b8fe87a6fe7b3620051d40ef49c`|
|P2_s1|All8|`runs/detect/stage3_M2_All8_s1/weights/last.pt`|`a3a367d33cc447c7d1d3df373443ac202789bc474cf5ad56e90e0ba7ef55bf78`|
|P2_s1|Tiny8|`runs/detect/stage3_M2_Tiny8_s1/weights/last.pt`|`51433aadb79532c53281f94b64d91d54d072cc2b3161992b16c5d04cd7beb7fc`|
|P2_s1|Full960|`runs/detect/stage4_full960_b4_s1/weights/last.pt`|`14cc3e414f5748212a5f7c854c5363b37c278dea5146767a88df803adc0d950b`|
|P2_s1|Select|`runs/detect/stage4_p0_select_mosaic_s1/weights/last.pt`|`47db8072980e8500a86bef9e703a2e774e07caff0d0a35c6883c0e93d18d1c66`|
|P2_s1|Kim|`runs/detect/stage4_p0_kim_sam_s1/weights/last.pt`|`f431fef5b85b5414a0e7764e4249a63728c2e962ff3cde04a96b1cb3cd6a88f6`|
|P2_s1|MultiScale|`runs/detect/stage4_p0_multiscale_s1/weights/last.pt`|`e40cc84c470766172863b40f923a160f3c1c1df3161148d356b97ed034cf367b`|
|nop2_s0|A|`runs/detect/stage4_nop2_A_640_s0/weights/last.pt`|`85cd97bfd4b2a35615a243ce29f8b2c777a9452f0afc23f33a19c3f249ae311d`|
|nop2_s0|C|`runs/detect/stage4_nop2_C_orig960_s0/weights/last.pt`|`d3d9bfc4853323d961a1ef3ba62586c74a93a374f8137cab7dff5fa12f3a66b2`|
|nop2_s0|Tiny8|`runs/detect/stage4_nop2_M2_Tiny8_s0/weights/last.pt`|`83442450138cb0d425b1e047fad5ab866cf2d20027d20bd7006c64f7d163743b`|


## 2　数据与导出

VisDrone_testdev.yaml 仅把既定 test-dev 映射到 val 接口，使用原十类顺序、绝对数据根目录，无下载钩子。所有样本数、图像清单、标注可用性只在获准运行后确定。不得提前检查真实数据。

每个权重按 960 主评测、640 守卫的顺序各导出一次，共 46 份。复用 analysis/P2_SimAM_s1_diagnosis/export_val_predictions.py，batch=1、rect、FP16、conf=0.001、IoU=0.7、max_det=1000、workers=4、device=0，无 TTA，按类 NMS。解析每份 metrics、inventory 和逐图记录，核对模型摘要、协议、图像集合、类别、GT 及几何一致性。导出器原始 1000 上限统计不作主表。

## 3　指标与缺失处理

1. 原生评测按图截取分数最高 300 框，报告 AP960、AP50@960、AP640、AP50@640。AP 为 IoU 0.50 到 0.95、步长 0.05 的均值，沿用 Stage 1 的匹配和积分。

2. 两尺度另做 COCOeval 分档 AP50、AP50–95，取 top300。按原图像素短边折算 s_ref = min(w,h) × 640 / max(W,H)，分 ≤4、(4,8]、≤8、(8,24]、>24、All。无额外工作点阈值。

3. 960 FROC 以 top300、同类 IoU≥0.5 匹配。P2 s0、P2 s1 和去 P2 s0 各按本组 A@960、score≥0.25 的实际 FP 总数锚定，不复用 val 数字。预算为 0.50、0.75、1.00、1.25、1.50、2.00 倍。同分不拆，选择不超预算的最大前缀，锚点 A 的 1× 固定 0.25。报告 ≤4、(4,8]、≤8、>24、All 的召回及实际 FP、阈值。另列 1/2/5/10 FP/图。

4. Detection ECE including false positives 仅作描述。960、top300、score≥0.1，分箱宽度 0.1，末箱含 1。全部与预测参考短边 ≤4 的 tiny_pred 分列。AP 和召回为 %，差值为 pp，ECE 为 0–1。

5. 若运行时发现原始 VisDrone2019-DET-test-dev/annotations 目录，主协议采用去掉无效类别及 score=0 的原始整数框，独立的官方 Python 复算先执行 dropObjectsInIgr 再每图 top500。两尺度报告 evalClass 原口径和十类等权 macro10_AP。官方复算为本地重建，不冒充服务器结果。

非空标注行去除行尾逗号后须有八列有限数值。官方分支保留原始对象并独立处理忽略区。原生 GT 在裁切后先移除宽或高非正的框，再按类别与 xyxy 精确去重。忽略行序核对各导出，原有坐标容差 0.02 px 仅用于核对。原生 GT 与各导出的过滤数量分别记录，空 GT 图仍纳入评测。

6. 原始目录不存在时标记 UNAVAILABLE_NO_RAW_IGR，跳过官方列，继续其余分析。以第一份读入的 A 组 640 导出中的 YOLO GT 恢复原图整数像素坐标，消除归一化舍入对分档边界的影响，逐份复核，绝不从 YOLO 伪造忽略区。原始目录存在但不完整、缺乏可验证的基本 GT、清单或几何不一致，均按数据异常停机并披露。

## 4　预登记配对与披露

按图像 ID 排序后用 numpy.random.default_rng(20261219) 有放回抽取同样本量，1,000 次，所有方法共享重采样计数。每次在本组重新计算 A 的 FP 总量和各方法阈值。差值为前者减后者，取 2.5% 与 97.5% 分位。每个比较给出四项原生 AP 和 6×5 个 FROC 召回区间，共 29×34 项。COCOeval 与官方复算列点值，不并入这组 CI。

**P2_s0**　B−A、C−B、C−A、Tiny8−A、Tiny8−C、Tiny8−Rand8、Tiny8−All8、Tiny8−Full960、Tiny8−Select、Tiny8−Kim、Tiny8−MultiScale、All8−C、Select−C。

**P2_s1**　B−A、C−B、C−A、Tiny8−A、Tiny8−C、Tiny8−Rand8、Tiny8−All8、Tiny8−Full960、Tiny8−Select、Tiny8−Kim、Tiny8−MultiScale、All8−C、Select−C。

**nop2_s0**　Tiny8−C、Tiny8−A、C−A。

1. 主检验在同一结构和种子内，比较 Tiny8−C 的 1× ≤4 召回。两个 P2 种子的区间下界均高于零才确认跨种子复现。任一种子点值不正即不复现一致方向，区间上界低于零时报告反向证据。其余为未定。

2. 分别检查 Tiny8−Full960 的 AP640、六档 ≤4 召回及 Tiny8−Select 在 0.50–1.25× 的 ≤4、1.50–2.00× 的 >24 召回。只有相应全部逐点区间下界为正才保留整组优势。报告所有预算，不能用子区间代替全曲线。去 P2 独立披露 s0，不外推架构。

3. 同步披露 AP960、AP50、COCO 分档、All8 与所有其他对照，保留负值、跨零、未定及不可用结果。不以跨零推断等效或非劣效。逐点区间仅覆盖图像抽样，不校正多重比较，也不代表训练方差。

4. 每个预登记比较和两个种子的全部结果随正文或补充材料一次披露。仅描述 FPPI 与 ECE。不得按盲测换权重、调参、换阈值、删对照、增训或复测。技术失败保留原件，记录缺失和原因，不自动重启。

均值仅作相同方法的两个训练种子等权描述。保留两个种子的完整原始表。预登记比较按各自训练种子判读，不合并置信区间。

## 5　一次性执行

每组权重和尺度只导出一次，禁止自动重试。保留失败记录。公开版本的历史路径仅供溯源，归档 JSON 的原始 SHA-256 为 `6e54e340d051186e8b42635d1417430cdaa8d3fcbaf4bf07d4390eff7c4683dd`。
