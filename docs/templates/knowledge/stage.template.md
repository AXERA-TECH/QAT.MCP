---
# 必填：<stage_id> 必须与目录名及 stages 列表一致（如 s1_env_setup .. s7_evaluate）
id: stages.<stage_id>.<topic_name>
title: <阶段号> <通用阶段问题或检查专题>
version: 1

stages:
  - <stage_id>
checkpoints:
  - <stage_prefix>.<checkpoint_name>

# 可选：关联单一主题的 Finding 或症状
# findings:
#   - <finding_code>
# symptoms:
#   - <symptom_tag>
---

## 现象

描述在该阶段执行检查或 Gate 验收时出现的通用问题（不依赖特定模型或项目）。

## 成因

说明触发该失败或告警的常见环境、配置、流程或工具链原因。

## 判断顺序

1. 第一步核对哪个工具输出或 CheckResult 字段。
2. 第二步如何定位根因并判断是否需要跨阶段回退。

## 修复

给出通用、模型无关的修复步骤或推荐调用的 MCP 工具序列。

## 验证

说明需要重跑哪些 Checkpoint 或调用 `qat_flow_advance` 确认恢复通过。

## 相关

- [[stages.<stage_id>.entry]]
