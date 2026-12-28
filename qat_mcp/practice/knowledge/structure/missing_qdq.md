---
id: structure.missing_qdq
title: 量化路径中的缺失 Q/DQ 与浮点尾部
version: 2
stages: [s3_prepare_ptq, s4_structure_smoke]
checkpoints: [s3.structure_preflight, s3.graph_alignment, s3.quant_config, s3.ptq_baseline, s4.structure, s4.readiness_onnx, s4.structure_recheck]
findings: [s3_structure_qdq_risk, s4_missing_qdq, s4_qdq_coverage_low, s4_float_tail_remaining, s4_toolchain_qdq_skipped, s4_special_op_boundary]
---

## 现象

S3 预检发现预期量化的边缺少注解，或 PT2E convert 后缺少对应的 Q/DQ。S4 也可能从 QuantONNX 发现 Q/DQ 覆盖不足或未声明的浮点尾部。

## 成因

QAT.axera 可能缺少实际 ATen 算子或融合模式的 annotator，也可能只覆盖了部分输入输出边或量化域。配置筛选、融合边界变化和导出链路丢失 Q/DQ 也可能产生类似现象。

## 判断顺序

1. 记录实际 ATen 算子、输入输出边和相邻子图。用 AXERA_QUANT_SPEC 核对目标平台对该算子及量化域的支持，结合 QatScope 区分应量化的边、预期浮点边界和只承担索引功能的整型分支。
2. 核对实际加载的 QAT.axera 路径和量化器。在 `qat_mcp/adapters/vendor/QAT.axera` 的对应实现中，检查 `utils/ax_quantizer.py` 或 `utils/quantizer.py` 的算子分派、全局和区域配置，再检查对应工具模块的 `OP_TO_ANNOTATOR` 和模式匹配。
3. 比较 prepared 图的 `quantization_annotation`（`input_qspec_map`、`output_qspec`）、observer 或 fake quant 与 convert 图的 Q/DQ。确认 QatScope 已覆盖且目标平台支持后，若对应算子、模式或目标边缺少工具链注解，归因给 QAT.axera。若 PT2E convert 图已包含该边的 Q/DQ、QuantONNX 中才消失，沿 S4 导出、图优化和简化链路定位。

## 修复

确认 QAT.axera 覆盖缺口时，用 `scope=framework_runtime`、`repair_target=toolchain` 归类 Finding，在 `s3.toolchain_patch` 创建的 workspace 候选快照补齐算子分派、annotator 和对应边的量化域规则。按 AXERA_QUANT_SPEC 确定 dtype、量化范围、粒度和共享量化参数的位置。若已有工具链支持，按证据修正 S3 的量化选择配置或 S4 的导出路径。

## 验证

登记修复后的工具链指纹，使用该快照重做 `s3.graph_import`、`s3.graph_alignment`、`s3.quant_config` 和 `s3.ptq_baseline`。重新 prepare、convert 和导出，在 S4 复查目标边和相邻边界的 Q/DQ、dtype、量化参数与 requant，并保存结构报告。

## 相关

[[stages.s3_prepare_ptq.entry]]、[[structure.quant_spec]]、[[structure.requant]]。
