---
# 必填：将 <project_id> 替换为 Project TOML 中的 [project].id
id: projects.<project_id>.<topic_name>
title: <项目名>：<具体问题或适配约定>
version: 1

stages:
  - s2_baseline_validation
checkpoints:
  - s2.model_structure

# 需在项目知识包（或内置包）的 tags.yaml 中注册 projects: [<project_id>]
project_tags:
  - <project_id>
# 可选：补充模型族或结构标签以便联合匹配
# practice_tags: []
# structure_tags: []
# symptoms: []
---

## 现象

描述在该具体项目中遇到的输入/输出契约、数据加载、权重映射、评测口径或部署环境问题。

## 成因

说明与该项目代码库、训练脚本或业务部署管线相关的直接原因。

## 判断顺序

1. 检查项目入口脚本、配置字段或数据集划分。
2. 核对 CheckResult 中的实际证据字段。

## 修复

给出面向该项目的最小改动步骤（说明在隔离 workspace 中的改动范围，不修改原只读仓库）。

## 验证

说明通过哪个 Checkpoint（如 `s2.baseline` / `s4.structure` / `s7.board_result`）及具体验收指标确认修复生效。

## 相关

- 可引用通用结构或模型族条目，例如 [[structure.output_contract]]
