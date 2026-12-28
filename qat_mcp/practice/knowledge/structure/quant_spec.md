---
id: structure.quant_spec
title: AXERA QuantONNX 违规报告
version: 1
stages: [s4_structure_smoke, s6_export_final]
checkpoints: [s4.structure, s4.readiness_onnx, s4.structure_recheck, s6.final_export, s6.structure]
findings: [s4_quant_spec_verify_failed, s6_quant_spec_verify_failed]
structure_tags: [quantization-domain]
---

## 现象

S4 或 S6 的 AXERA_QUANT_SPEC 报告记录部署图量化域、图类型或 Q/DQ 边界违规。**默认情况下 `AXERA_QUANT_SPEC` 仅作为参考（`spec_mode = "advisory"`），不阻断流程；最终以 Pulsar2 试编译（`s4.pulsar2_compile`）和正式转换（`s6.convert_axmodel`）能否通过作为 Gate。**（仅当项目显式配置 `[toolchain.axera_quant_spec] spec_mode = "strict"` 时才作为强门禁。）

## 成因

可能是量化配置与算子规范不一致，或导出与图简化链路丢失约束需要的类型信息。

## 判断顺序

在结构 CheckResult 的 `quant_spec.violations` 中按 `rule` 和 `location` 找到违规算子或 Q/DQ 边。核对部署图的量化类型、粒度、量化参数和 Pattern 边界。对于 `value_info` 缺失或不完整的错误，核对导出和图简化链路是否保留了中间张量的类型与形状。

S6 在 `s6.final_export` 保存最终部署 ONNX 和外置数据的校验结果。比较 S4 复检图与 S6 最终图的违规项，确认差异是否来自最终导出或简化。修复后重新登记最终图和相关数据的哈希。

## 修复

按违规位置修正量化配置、量化器或导出过程，并登记相应回归证据。

## 激活类型与量化域选型约定（`U4`/`S4`/`U8`/`S8`/`U16`/`S16`）

- **全位宽与算子合法集合（`AXERA_QUANT_SPEC` §4–§5）**：不要把量化域局限于 `U16`/`S16`；量化域由 **`(signed/unsigned, qscheme, bitwidth: 4/8/16, qmin/qmax)`** 共同决定：
  - **激活支持类型**：`U4`（**仅限 `Conv` / `ConvTranspose` / `Gemm`**，非对称 `0..15`）、`S8`（对称或非对称）、`U8`（非对称 `0..255`）、`S16`（对称 `-32767..32767`，`zero_point == 0`）、`U16`（非对称 `0..65535`）；
  - **权重支持类型**：对称 per-channel **`S4`**（`-7..7` 或 `-8..7`，按算子与 Pulsar2/芯片支持）或 **`S8`**（`-127..127` / `-128..127`）；
  - **反向约束（§5.3、§5.4）**：`MatMul(activation, activation)` 两个激活输入与 `GridSample` 特征输入**仅允许对称有符号 `S8` 或 `S16`（且 `zero_point == 0`），禁止 `U4`/`U8`/`U16`**。
- **区分 Attention MatMul 与 Fused Linear**：
  - `nn.Linear` 导出后的 `MatMul(activation, const_weight) + Add(bias)` 属于 fused linear 模式，其 activation 输入跟随全局默认域（如 `U4`/`U8`/`S8`/`U16`/`S16`），权重保持 per-channel `S4`/`S8`，**不应套用 attention MatMul 的强制对称有符号输入约束**。
  - 只有两侧均为激活的 `MatMul(activation, activation)` 需要沿 passive 链（`Transpose/Reshape/Slice/Pad/Identity/Dropout` 等）回溯到上游 anchor 并约束为对称 `S8` 或 `S16`。
- **基于 FP32 真实激活分布的分级域选择路线（勿以 QuantONNX scale 反推）**：
  1. 在原始 FP32 权重 + 真实数据集样本上做前向采样（可调用 `qat_quant_domain_profile`），统计各算子输出的 `min/max/span/max_abs`、非负比例与候选域（`U4/U8/S8/U16/S16`）的 SQNR/步长比；**不要从已量化 QuantONNX 的 scale 反推浮点分布**。
  2. **非负不是 unsigned affine（`U4`/`U8`/`U16`）的唯一条件**：unsigned affine 通过 `zero_point` 同样可表达负值；对称分布下 unsigned 与 signed 步长相当，但偏斜或单侧离群分布下非对称 unsigned 可带来最高接近 `+6 dB` 的局部 SQNR 收益。
  3. **按精度/吞吐目标组合位宽**：
     - **吞吐/带宽优先（W4A8 / W8A4 局部 / W8A8）**：权重可在 `Conv`/`Linear`/`Gemm` 等支持算子上评估 per-channel `S4` 或 `S8`；激活默认 `U8`/`S8`（或仅在 `Conv`/`ConvTranspose`/`Gemm` 局部使用 `U4`），attention `MatMul`/`GridSample` 覆写为对称 `S8` 或 `S16`；
     - **精度优先（W8A16 / W4A16 / 混合精度）**：优先评估 **全局非对称 `U16`（或敏感层 `U16` + 其余 `U8`/`S8`）+ 仅必要边界（attention `MatMul`/`GridSample`）对称 `S16`/`S8`**；仅当整网几乎全为严格零中心对称且希望零 requant 边界时，才选全局对称 `S16`。
  4. **恒正输出接 Attention MatMul（如 `Softmax -> MatMul`）**：精度优先时保留 `Softmax` 输出为 unsigned（如 `U8`/`U16`，避免被下游强行覆写为 signed 损失约 1 bit 分辨率），在 `Softmax` 与 `MatMul` 之间显式插入独立对称 signed 边界（`DQ(U8/U16) -> Identity -> Q(S8/S16)`）。
  5. **Observer `eps` 下限与对称性**：16-bit 激活 observer 的 `eps` 不应沿用面向 4/8-bit 的 `2**-12`（建议 `2**-23`），避免小动态范围激活被 scale 下限截断；对对称 `S16` 或 `MatMul`/`GridSample` 的 `S8` 边界做分位裁剪后必须在导出前确保 `zero_point == 0`（否则 Pulsar2 `AxQuantizedMatMul` 报非对称错误）。

## 验证

修复后重导出并复跑对应结构 Checkpoint。登记新验证报告，以及试编译实际使用的图和 SHA-256。

## 相关

AXERA 阶段设计 §6、§8。

迁移自 `practices.qat-axera.quant_spec`。
