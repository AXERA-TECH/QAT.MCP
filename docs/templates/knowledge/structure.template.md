---
# 必填：与相对路径一致（去掉 .md，用 "." 连接目录与文件名）
id: structure.<topic_name>
title: <简明中文标题：描述跨模型结构/算子问题>
version: 1

# 路由维度：按需保留适用的阶段与 Checkpoint（值必须来自 practice.yaml）
stages:
  - s2_baseline_validation
  - s3_prepare_ptq
  - s4_structure_smoke
checkpoints:
  - s2.model_structure
  - s3.structure_preflight
  - s4.structure
  - s4.structure_recheck

# 标签：必须已在 qat_mcp/practice/knowledge/tags.yaml 注册（或同步补充）
structure_tags:
  - quantization-domain
symptoms:
  - qparam_mismatch
# 可选：关联单一主题的 Finding code（必须来自 finding-codes.yaml 或 adapter_*）
# findings:
#   - s4_requant_nodes_remaining

# 可选：排序优先级（整数，数值越小越靠前）
# priority: 10
---

## 现象

说明在 S2/S3/S4/S6 的哪个检查点、哪种模型结构下会触发该问题，以及典型日志、报错或指标退化特征。

## 成因

解释该现象在 PT2E 构图、FakeQuant、QuantONNX 导出或 AXERA NPU（Pulsar2）编译阶段的根本原因。

## 判断顺序

1. 先核对哪些证据或检查项（如 `qat_quant_domain_profile`、`qdq_redundancy`、`qat_error_profile` 或 ONNX 拓扑）。
2. 如何区分本问题与其他相似症状（排除前置问题）。
3. 给出明确的触发判定条件。

## 修复

按隔离 workspace 规范给出可操作的修复步骤（明确属于 S2 结构修改 / S3 量化配置或框架补丁 / S4 导出修复）：

1. **首选方案**：...（说明是否保持原 FP32 权重 `strict=True` 加载兼容）
2. **备选方案 / 权衡**：...

## 验证

1. S2（若修改模型结构）：验证 `s2.weight_load`（`strict=True`）、`s2.equivalence`（CPU/CUDA 等价性）与 `[model.contract]` 同步。
2. S3/S4：验证 `s4.structure` / `s4.structure_recheck` 与 `s4.pulsar2_compile` 通过。
3. S5–S7：确认正式 QAT 与 AXModel 指标达到容差要求。

## 相关

- [[structure.requant]]
- [[structure.quant_spec]]
