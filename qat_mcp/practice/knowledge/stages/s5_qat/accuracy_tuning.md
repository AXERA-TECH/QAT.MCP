---
id: stages.s5_qat.accuracy_tuning
title: PTQ warm_start、LSQ 对比与通用精度调优指南
version: 1
stages: [s5_qat]
checkpoints: [s5.knowledge_route, s5.train_advice, s5.qat_eval]
findings: [s5_metric_drop, s5_qat_eval_failed, s5_qat_scope_accuracy_drop]
symptoms: [qat_validation_drift, qat_best_selection_mismatch]
---

## 现象

S3 PTQ 精度大幅下降、S5 QAT 训练无法恢复到接近 FP32 基线、或者到达某轮次后精度不再上升/反而退化，以及 S7 编译态仿真与 QuantONNX 存在明显落差。

## 成因

1. **`QAT.axera` / PT2E 默认并非可学习步长（LSQ）**：
   - S3 PTQ 使用 `HistogramObserver`（激活）+ `PerChannelMinMaxObserver`（权重）校准得到初始 `scale` / `zero_point`；
   - S5 QAT 默认使用 `FusedMovingAvgObsFakeQuantize`，其 `scale` 与 `zero_point` 是由 EMA observer 更新的 **buffer**（无梯度），**不会像 LSQ（Learned Step Size Quantization）那样通过 STE 反向传播梯度联合优化 `scale`**。
2. **`warm_start` 与 `observer_frozen` 搭配失当**：
   - `warm_start=true` + 从 epoch 0 立刻 `observer_frozen=true`：`scale` 死锁在 PTQ 初始值上，权重更新后无法自适应调整量化区间，在非 CNN/Transformer/回归任务上常导致精度锁死甚至退化；
   - `warm_start=false`（从 FP32 起训）且 `observer_frozen=false`：缺少 S3 `HistogramObserver`（KL/MSE 最优截断）提供的高质量初始 `scale`，初期 batch 极值抖动大。
3. **位宽与敏感层瓶颈**：部分层（如首尾层、注意力 `MatMul`、归一化或高频/回归分支）在 W8A8 下动态范围过大，或单靠常规监督 loss 难以压低量化误差。

## 判断顺序

1. **S3 PTQ 阶段**：核对校准集代表性与 `HistogramObserver`（抑离群值）是否生效；若 PTQ 权重可加载且未引入不可恢复状态，优先保持 `warm_start=true` 作为高质量 `s_0` 初始化。
2. **S5 优化器与 Observer 策略**：对比 `Prepared`（fake-quant）与 `Converted`（QuantONNX）指标及逐轮曲线：
   - 若 `Prepared` 明显低于 FP32 且早早停滞：核查是否误用了 `sgd` + `observer_frozen=true`；
   - 若 `Prepared` 正常但 `Converted` 明显掉点：核查 `observer` 是否未收敛即导出，或 QDQ/requant 边界失配。
3. **误差归因与位宽排查**：对瓶颈层做逐层 Cosine / SQNR / MSE 对比（FP32 vs 量化图），确认是否需要升位宽或混合精度。
4. **S7 编译态对齐**：依次对比 `QuantONNX (ORT)` → `quant_axmodel.onnx (Reference)` → `final.axmodel (pulsar2 run)`，定位掉点发生在导出、PPQ 校准还是 NPU 编译指令层。

## 修复

1. **两阶段 `warm_start` + 延迟冻结（逼近 LSQ 的稳健替代）**：
   - **起点**：使用 S3 `HistogramObserver` 校准产出的 `ptq_checkpoint`（`warm_start=true`）提供高质量初始 `scale`；
   - **前期自适应**：S5 前期保持 `observer_frozen=false`（配合 `adamw` 或适合架构的优化器），让 `scale` 随权重更新通过 EMA 平滑自适应；
   - **后期冻结**：通过 `observer_freeze_epoch`（如后半程或指标趋稳后）冻结 observer 与 BN 统计量，消除训练末期 `scale` 抖动，缩小 `Prepared` 与 `Converted` 差距。
   - 若项目需进一步引入真 **LSQ**（将激活/权重 `scale` 设为可学习 `nn.Parameter` 并通过 STE 求导），须满足以下**触发条件**：
     - **前置排查已通过**：已排除 `batch=1` 退化、`sgd + observer_frozen=true` 锁死、错误展开 `GLU`/`GELU`/`GroupNorm` 或严重 `passive_chain_qdq` 等结构/配置问题；
     - **两阶段基线已验证**：已完成 S3 `HistogramObserver` `warm_start`，并做过 `observer_frozen=false` + `observer_freeze_epoch` 延迟冻结与学习率阶梯消融；
     - **`Prepared` 仍停滞**：`Prepared`（fake-quant）指标仍显著低于 FP32 且在中后期停滞（若 `Prepared` 正常而仅 `Converted` 掉点，应先查 observer 收敛/冻结或 QDQ 边界，**不要直接切 LSQ**）。
   - **PyTorch PT2E 真 LSQ 实操要点**（直接复用内置模板 `practice/templates/ax_quantizer_lsq.py` 与单层 `Conv2d` 自包含样例 `practice/templates/lsq_conv_example.py`）：
     1. **Quantizer 替换**：仅在 `is_qat=True` 时，将非动态激活（配 `HistogramObserver`，16-bit 激活 `eps` 用 `2**-23`，4/8-bit 用 `2**-12`）和权重（Conv / Linear / ConvTranspose，对称 per-channel `S4`/`S8`，配 `PerChannelMinMaxObserver`）的 `observer_or_fake_quant_ctr` 替换为 `torch.ao.quantization._learnable_fake_quantize._LearnableFakeQuantize`；
     2. **PTQ 校准初始化**：先用 `is_qat=False` 做 PTQ 校准，通过 `copy_ptq_qparams_to_lsq()` 将 `scale`、`zero_point`（`int32`）与 `min_val`/`max_val` 复制到 LSQ 图；重尾激活模型推荐设置 `use_raw_minmax_for_activation=True`、`activation_range_margin=1.5~2.0`（避免 `HistogramObserver` 截尾引发严重 outlier clipping），并扩大校准集样本覆盖；
     3. **训练态切换与激活 scale 稳定性（关键避坑）**：训练前调用 `enable_lsq_param_learning()`（内部执行 `enable_param_learning()` + `enable_fake_quant` + `disable_observer`）。16-bit 激活初始 scale 常为 `1e-5~1e-3`，在固定绝对 lr 下极易漂移甚至变负（4/8-bit 也可能发生量程坍缩），推荐传入 `freeze_activation=True`（冻结标量 activation `scale/zero_point`，仅学习连续权重与 per-channel weight scale），或在 `split_lsq_optimizer_param_groups()` 中为激活 scale 单独指定极小学习率并配合 `clamp_lsq_scales()` 下界保护；
     4. **优化器参数组隔离**：在 `prepare_qat_pt2e` 之后构建优化器，必须调用 `split_lsq_optimizer_param_groups()` 将 `_LearnableFakeQuantize` 的 `scale` 拆出到 `weight_decay=0.0` 且配独立小学习率（通常 `0.1x ~ 0.5x` 主学习率）的参数组；
     5. **导出前对称有符号边界校验**：若训练或后处理中对对称有符号边界（`S16` 或 `MatMul`/`GridSample` 的 `S8`/`S16`）做过分位裁剪，导出前必须调用 `symmetrize_signed_activation_quantizers()` 强制 `zero_point=0`（默认保留非对称 `S8`），再执行 `disable_observer` + `convert_pt2e()`。
2. **学习率、SWA 与训练节奏**：
   - 出现早轮次达峰后退化时，优先**降低学习率阶梯消融**（例如 `1e-4 -> 2e-5 -> 1e-5`，恒定低 lr 或温和衰减），而非盲目增加 epoch；
   - 收敛后期可对多个末期 checkpoint 做 **SWA（连续权重与 qparam 平均）**，再基于训练集校准分位做 **逐模块激活 outlier 分位裁剪 + 局部激活 scale 精调**（详见 [[stages.s5_qat.error_analysis]]）。
3. **位宽与混合精度（覆盖 `U4`/`S4`/`U8`/`S8`/`U16`/`S16`）**：
   - 按目标硬件吞吐/精度权衡选择位宽组合（权重对称 per-channel `S4`/`S8`；激活 `U4` 仅限 `Conv`/`ConvTranspose`/`Gemm`，常规层 `U8`/`S8`/`U16`/`S16`，`MatMul`/`GridSample` 输入对称 `S8`/`S16`），先用 `qat_quant_domain_profile` 基于 FP32 真实分布评估再决定全局域与局部混合精度，参见 [[structure.quant_spec]]。
4. **知识蒸馏与目标对齐（逼近 `<0.1 dB` 严苛目标的关键手段）**：
   - 对音频分离、检测回归等连续输出任务，若常规监督 loss 逼近量化下限，引入 **原 FP32 Teacher 蒸馏**（output/feature L1/MSE/Cosine）叠加 **与评估指标对齐的可微辅助 loss**（如可微 SI-SDR），可显著压低权重漂移与异常样本掉点。
5. **S7 仿真不一致排查**：
   - 若 `QuantONNX (ORT)` 与 `quant_axmodel.onnx` 正常但 `final.axmodel` 掉点，按二分/逐算子小模型复现编译态差异（如 S16 `Erf` LUT 缺陷可通过局部 S8 边界或保留原生 `Gelu` 规避）；同时核对 Host 前后处理 CPU vs CUDA 差异（参见 [[stages.s5_qat.error_analysis]]）。

## 验证

每轮调优均使用 S2 冻结的同一验证集与评估协议对比 `Prepared`、`Converted` 与 S7 仿真指标，登记 `training_config_actual` 与真实消融记录。

### 通用容忍误差参考（内置默认 `practice/metric-tolerances.yaml`）

当项目未显式配置 `[profile.s5].max_drop_from_baseline` 时，MCP 在 `s5.qat_eval` 与 S7 评测中会按 `practice/metric-tolerances.yaml` 的默认容忍阈值（相对 S2 FP32 基线）生成 `metric_warnings` 与 `lsq_candidate_after_observer_tuning` 等诊断提示（`[profile.s5]` 显式配置优先覆盖）：

| 任务类型 | 常见指标 | 默认容忍掉点参考 | 说明 |
| :--- | :--- | :--- | :--- |
| 图像分类 | `top1` / `top5` / `accuracy` | $\le 0.5\%$ | 全局池化对局部噪声较鲁棒 |
| 目标检测 | `map` / `map50` / `map50_95` | $\le 1.0\%$ | 回归框坐标对特征微扰较敏感 |
| 语义/实例分割 | `miou` | $\le 1.0\%$ | 稠密像素边界对截断误差敏感 |
| 语音识别 (ASR) | `wer` / `cer`（越低越好） | $+0.5\%$ 以内 | Attention 离群值易引发解码错词 |
| 音频分离/增强 | `si_sdr` / `sdr` (`pesq` / `stoi`) | `si_sdr` $\le 0.5\text{ dB}$（严苛 $\le 0.1\sim 0.2\text{ dB}$） | 相位/幅度重建误差直接表现为底噪与金属音 |
| 重建/超分 | `psnr` / `ssim` | `psnr` $\le 0.5\text{ dB}$、`ssim` $\le 0.01$ | 对数 MSE 对均匀量化网格高度敏感 |

## 相关

[[stages.s5_qat.entry]]、[[stages.s5_qat.error_analysis]]、[[stages.s5_qat.metric_drop]]、[[structure.quant_spec]]、[[structure.requant]]。
