---
id: stages.s1_env_setup.toolchain_pin
title: S1 工具链版本与哈希不符
version: 1
stages: [s1_env_setup]
checkpoints: [s1.toolchain, s1.convert_toolchain]
findings: [s1_toolchain_pin_mismatch, s1_convert_toolchain_pin_mismatch]
---

## 现象

工具链检查记录的源码版本、Pulsar2 版本或文件哈希与 Project pin 不符。

## 成因

路径可能解析到另一个安装，或本地源码或可执行文件在记录 pin 后被更新。

## 判断顺序

检查实际加载路径和版本报告，再比对文件哈希或 Git 提交。分别核对本地工具链与上游版本查询记录。

## 修复

恢复已固定的工具链，或明确选择新版本并按项目流程重新登记 pin。

## 验证

重跑版本和哈希检查，确认后续 Job 使用同一工具链。

## 相关

AXERA 阶段设计 §3.3–3.5。

拆分自 `practices.qat-axera.environment_setup`。
