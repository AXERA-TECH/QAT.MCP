## 变更摘要

<!-- 简述本次 PR 改了什么、为什么改 -->

## 变更类型

- [ ] 知识库条目新增 / 更新（`qat_mcp/practice/knowledge/`）
- [ ] 功能新增 / 优化
- [ ] Bug 修复
- [ ] 文档更新

## 知识库提交检查清单（如涉及知识库）

- [ ] 已参考 `docs/templates/knowledge/` 对应分层模板（`structure/`、`practices/`、`stages/`、`projects/`）
- [ ] `id` 与相对路径一致，正文包含「现象 / 成因 / 判断顺序 / 修复 / 验证」
- [ ] 已同步更新 `qat_mcp/practice/knowledge/tags.yaml`（如有新标签）与 `index.yaml`（含 `version` 递增）
- [ ] 已脱敏：无本机绝对路径、内网 IP、Token 或客户敏感数据

## 验证命令

- [ ] `uv run --locked ruff check .`
- [ ] `uv run --locked mcp-axera knowledge lint`
- [ ] `uv run --locked --with onnx==1.19.1 pytest -q`
