---
id: practices.ultralytics.entry
title: Ultralytics YOLO 系列（YOLO26 / YOLO11 / YOLOv10）PT2E QAT 与 AXERA 交付经验
version: 2
stages: [s2_baseline_validation, s3_prepare_ptq, s4_structure_smoke, s5_qat, s6_export_final, s7_evaluate]
checkpoints: [s2.model_structure, s2.knowledge_route, s3.graph_import, s3.graph_alignment, s4.structure, s4.structure_recheck, s5.knowledge_route, s5.qat_eval, s6.structure, s7.sim_result, s7.board_result]
practice_tags: [ultralytics]
structure_tags: [batchnorm, graph-tracing, quantization-domain, passive-op, requant]
suggested_parameters:
  optimizer: sgd
  lr0: 2e-5
  lrf: 0.1
  qat_ema: false
  observer_frozen: false
---

## 现象

Ultralytics YOLO 系列（YOLO26 / YOLO11 / YOLOv10 及 Detect / Segment / OBB / Pose / Classify 多任务）直接走 PyTorch 2.6 PT2E QAT 与 AXERA 部署时，常见以下问题：

- `prepare_qat_pt2e` 或 `eval` 切换后精度骤降（BN 超参漂移或 `C2f`/`SPPF` 生成器追踪静默分叉）；
- 检测头三尺度 `torch.cat` 引入跨尺度 scale 冲突与冗余 Q/DQ；
- `PSABlock.Attention` 未配置连续 S8 边界或 FX 节点编号漂移导致 regional 配置静默回退为全局 U8；
- 不同任务（Segment / OBB / Pose / Classify）或 `end2end` 模式误套检测六输出 wrapper 与后处理；
- 在 YOLOv10 等系列上盲目沿用无增强微调配方导致前 1–2 epoch 即过拟合退化。

## 成因

1. **PT2E 构图与 BN 重写差异**：Torch 2.6 `export_utils._replace_batchnorm` / `qat_utils` 会把 BN 写死为 `momentum=0.1, eps=1e-5`，覆盖 Ultralytics 原生的 `momentum=0.03, eps=1e-3`；`y.extend(m(y[-1]) for m in self.m)` 会被 dynamo 缓存初值 `y[-1]`，导致 C2f 内所有 bottleneck 退化为并行处理同一输入。
2. **量化域与被动算子边界**：Detect head 内 P3/P4/P5 直接 `Concat` 存在数倍动态范围差异；`aten.detach.default`（one2one 分支）和 `aten.dropout_.default`（Classify head）若未共享上游 observer 会引入多余 requant；AXERA NPU 要求 Split 输入输出及其覆盖的 Reshape 分支共享量化参数。
3. **Regional FX 节点名称易漂移**：`conv2d_*` / `silu__*` / `matmul_*` 等 FX 节点名随网络拓扑、任务 head、PyTorch 版本或导出环境变化，未命中时 quantizer 静默回退为全局量化，ONNX 仍能成功导出但精度不达标。
4. **验证口径与训练配方差异**：PT2E 固定空间尺寸构图要求 val 关闭 `rect` batching；不同系列（如 YOLO26 vs YOLOv10）的 loss 目标与数据增强敏感度不同。

## 判断顺序

1. **S0 图等价性（强制先于一切量化归因）**：逐层对比 eager 与 `export_for_training` 输出，确认 `C2f`/`SPPF` 等模块 `max_abs_diff == 0`，再核对关闭 observer/fake-quant 后 `prepared` 与 `exported.eval()` 对齐，以及 BN 保持 `momentum=0.03, eps=1e-3`。
2. **权重与任务契约核对**：确认 `nc` 与数据集一致后再加载预训练权重（严禁放宽 `state_dict` 加载），并核对当前任务（Detect / Segment / OBB / Pose / Classify）与 `end2end` 模式的输出契约。
3. **量化配置命中核对**：确认 Attention 数量与 regional FX 节点全部命中，再检查导出 ONNX 的 `BatchNormalization`、`_requant`、Attention MatMul dtype 及 Split/Reshape 对齐状态。
4. **精度损失分阶段归因**：若 S0 已通过仍掉点，先做 QAT 权重分段禁 fake-quant 消融（残余舍入，若各组差 `<= 0.2 mAP` 说明属容量损失），再做浮点权重 PTQ 分段消融（自检 `ptq-all-fp32 ≈ eager float`）定位 backbone / neck / head 主因段，辅以 head 输出 SNR 与权重 per-channel range/std 对照。

## 修复

1. **PT2E 构图与基础兼容性（S2–S3）**：
   - 启用 BN 超参保留 patch，确保 `exported` 与 `prepared` 图中 BN 维持 `momentum=0.03, eps=1e-3`（参见 [[structure.batchnorm]]）。
   - 将 `C2f`/`SPPF` 中带列表突变的生成器表达式改为显式 `for` 循环 `y.append(block(y[-1]))`；修复图分叉后必须废弃旧 checkpoint 并从浮点重训（参见 [[structure.graph_tracing]]）。
   - 检测头移除跨尺度 `Concat`（末端汇总型拆解实例，通用改造规范见 [[structure.concat_scale_conflict]]）：原版 Detect head 将 P3/P4/P5 拼在一起存在约 4.9× 动态范围冲突与冗余 Q/DQ；改为 `forward_head(..., concat_flag=False)` 保持 per-scale list 输出（6 输出：`boxes_p3..5`、`scores_p3..5`），在 NPU 量化图之外的 `loss()` 内联 `torch.cat` 汇合保持梯度等价，预训练权重 100% 兼容（`strict=True`）；其余中间 `Concat` 启用 `share_qparam=true`，并将 `aten.detach.default` 与 `aten.dropout_.default` 加入 passive 共享 observer 列表（参见 [[structure.requant]]）。
   - `export_for_training` 固定 `H/W = imgsz`（须可被最大 stride `32` 整除，支持矩形输入如 `352x640` / `800x640`）、仅 `N` 动态（example batch 最小取 `2`）；QAT 验证关闭 `rect` batching，且 smoke 必须使用正式尺寸（如 `imgsz=640`），避免小图构图失真。
2. **量化域与分模型策略（S3–S5）**：
   - **Quantizer 能力**：使用默认 `moving_avg` observer（交付不启用 LSQ），通过输入/输出解耦与 regional output 覆盖构造连续量化域，确保 Conv 融合边界落在 `Conv -> BN (-> Act) -> Q/DQ` 末端。
   - **Attention S8 通用边界**：每个 `PSABlock.Attention` 内第一 `MatMul(Q^T@K)` 输入/输出 S8 → 中间 `Mul/Softmax` 保持 S8 → 第二 `MatMul(V@attn)` 输入 S8、输出恢复 U8。注意模块数量：YOLO26 Detect/Seg/OBB/Pose 为 **2 组**（`model.10` + `model.22`），YOLO11n 与 YOLO26n-cls 仅 **1 组**。
   - **YOLO26 Detect 交付配置**：`end2end=True` 提供 `accuracy`（全局 SiLU input U16/output U8 + Attention S8 + 分类塔最后两尺度 U16）与 `throughput`（全局 SiLU 改 U8 + Attention S8 + clsU16）；`end2end=False`（one2many）必须按 `cv3` 重新发现分类塔，`clsU16` 作用于 Sigmoid 前 logit，最终 score 输出为 U8。
   - **YOLO11 / YOLO26-Seg 与其他任务**：YOLO11n 与 YOLO26n-seg 默认不套用 YOLO26 Detect 的 `clsU16`；YOLO26n-seg 推荐全局 SiLU input U16 + Attention S8，且训练态 `proto` 为 `(mask_proto, semseg)` tuple，validator 仅取第 0 项。OBB / Pose / Classify 先以全局基础配置跑通 smoke 再按拓扑重新发现 Attention S8。
   - **Regional 节点重新发现**：网络结构、任务或 PyTorch 版本变化后必须按导出图拓扑重新发现 Attention S8 与局部 U16 节点并校验命中，严禁跨模型复制旧 FX 节点名。
3. **多任务输出契约与后处理边界**：
   - **Detect**：6 个 per-scale 张量；YOLO26 为 4 通道直接距离（one2one 用 Top-K、one2many 用类别感知 NMS），YOLO11 为 `4*reg_max` DFL 解码 + 类别感知 NMS。
   - **Segment**：检测输出 + `mask_coeff` + `proto`（导出/验证剥离 `semseg`；已知可能存在独立 mask-head requant，不可直接套检测零 requant 断言）。
   - **OBB**：拼接后的 `boxes`、`scores`、`angle`（旋转框解码，不强拆 6 输出）。
   - **Pose**：`boxes`、`scores`、`keypoints`（导出剔除仅训练 RLE loss 用的 `kpts_sigma`）。
   - **Classify**：单个 `logits` `(B, nc)`，**严禁在 ONNX 尾部追加 Softmax**（否则留下未量化浮点尾算子），host 端执行 softmax/argmax，且分类任务不启用 KD。
4. **训练配方注意事项**：
   - YOLO26 交付默认微调配方为关闭数据增强、`SGD`、`lr0=2e-5`、`lrf=0.1`、`warmup=0`、`amp=False`、`qat_ema=False`、`50 epoch`。
   - 若在 YOLOv10 等系列上出现前 1–2 epoch 后即 train loss 降、val loss 升的过拟合退化，不要继续延长无增强微调，应恢复数据增强（如 `mosaic/scale/fliplr/hsv`）并核对 `close_mosaic`、学习率与 loss 目标（如 `E2ELoss` vs `v10DetectLoss`）差异；跨实验对比必须统一 `rect=False` 与 batch 口径。

## 验证

- **S2–S3**：逐层校验 eager vs `export_for_training` `max_abs_diff == 0`、BN `momentum=0.03, eps=1e-3`、预训练权重完整迁移且 regional FX 节点全部命中。
- **S4 / S6**：复用训练侧 `prepare_pt2e_qat_model` 严格加载权重导出 `_slim.onnx`。标准检测 QuantONNX 必须满足：ONNX checker & ORT 通过、`BatchNormalization = 0`、`_requant` Identity = 0、Attention MatMul 输入全 S8 且输出两 S8/两 U8、Split/Reshape 量化参数完成对齐。
- **S5 / S6 / S7**：交付精度以 `convert_pt2e`（真实 Q/DQ）、ORT 与板端 AXModel 为准，不能只看 fake-quant；Pulsar2 转换配置必须与训练配置同名配对并由本次 `_slim.onnx` 生成 Attention S8 layer override（QuantONNX 自带 Q/DQ，无需真实校准集）。使用相同预处理、decode 和阈值分别运行 `onnxruntime` 与 `axengine` 对比精度；若板端掉点，先对齐 QuantONNX 与 NPUBackend 中间层输出。

## 相关

[[structure.batchnorm]]、[[structure.graph_tracing]]、[[structure.concat_scale_conflict]]、[[structure.requant]]、[[structure.pulsar2_config]]、[[stages.s5_qat.error_analysis]]。
