# 编写知识条目

知识包由 `index.yaml`、`tags.yaml` 和以 YAML frontmatter 开头的 Markdown 条目组成。MCP 默认加载交付包内的 `qat_mcp/practice/knowledge/`。项目可以在 Project TOML 的 `[project].knowledge` 指向额外的知识包目录，路径相对于 TOML 文件。 [内置知识索引](qat_mcp/practice/knowledge/index.yaml)

## 项目知识包示例

以下三个文件可直接作为起点。将 `my-project` 换成 Project 的 `id`，同步修改目录、标签和条目 ID。

```text
project-knowledge/
  index.yaml
  tags.yaml
  projects/my-project/fp32_output.md
```

`index.yaml` 只登记包和文件。条目标签在 Markdown frontmatter 中维护。

```yaml
pack_id: my-project-knowledge
version: "1.0.0"
files:
  - path: projects/my-project/fp32_output.md
```

`tags.yaml` 注册该包新增的标签。项目包可引用内置包已经注册的标签。

```yaml
projects: [my-project]
```

`projects/my-project/fp32_output.md` 中的 `id` 对应相对路径，去掉 `.md` 后用点连接各级目录。

```markdown
---
id: projects.my-project.fp32_output
title: FP32 部署输出核对
version: 1
stages: [s2_baseline_validation]
checkpoints: [s2.model_structure]
project_tags: [my-project]
---

## 现象

训练入口与部署 forward 返回的张量不同。

## 判断顺序

依据部署输入运行 FP32 forward，逐项比对输出名称、顺序、形状和 dtype。

## 验证

在 s2.model_structure 的证据中记录实际张量签名，并与部署 Contract 核对。
```

跨模型条目放在 `structure/`，模型族条目放在 `practices/<模型族>/`，项目经验放在 `projects/<项目>/`，与模型无关的阶段条目放在 `stages/<stage-id>/`。目录表示适用范围，排序使用优先级和匹配分数。项目的 `[model].practice_tags` 为自动查询提供模型族标签，条目引用的标签在知识包的 `tags.yaml` 中登记。可用 `snippets/` 保存辅助说明。

入场条目以 `stages.<stage-id>.entry` 命名，用阶段、子流程或 Checkpoint 选择，查验步骤写在正文。问题条目围绕一类故障，用 Finding 或症状匹配，正文按现象、成因、判断顺序、修复、验证和相关材料组织。 [RoPE 示例](qat_mcp/practice/knowledge/structure/rope.md) · [requant 示例](qat_mcp/practice/knowledge/structure/requant.md)

## Frontmatter 字段

| 字段 | 值与来源 |
|---|---|
| `id`、`title`、`version` | 必填。ID 全局唯一并与路径一致，标题为字符串，新 ID 从 `version: 1` 开始。同一 ID 发布后的内容变更才递增版本，同轮开发沿用待发布版本。 |
| `stages`、`subflows`、`checkpoints` | 字符串列表，引用当前 Practice 中的 ID。`stages/<stage-id>/` 的目录名必须和条目的 `stages` 一致。 |
| `structure_tags`、`model_tags`、`practice_tags`、`project_tags`、`symptoms` | 字符串列表，对应 `tags.yaml` 的 `structure`、`models`、`practices`、`projects`、`symptoms`。 |
| `rule_codes`、`findings` | 字符串列表。规则引用 Checkpoint 的 `rules[].id`，Finding 引用 `finding-codes.yaml` 或 `agent_*`。 |
| `recipes`、`prompt_id` | 分别为 PatchRecipe ID 列表与 Prompt ID 字符串。未注册引用由 lint 提示。 |
| `suggested_parameters`、`training_defaults` | JSON 兼容的参数对象。S5 的 `training_defaults` 使用训练参数注册表的核心键。模型族和项目可用 `suggested_parameters` 覆盖默认值或提供项目扩展键，Profile 显式配置优先。检查清单写在正文。 |
| `qat_scope` | S2 的量化范围建议。可声明 `include_modules`、`exclude_modules`、`exclude_roles`、`forward_change`、`required_recipe`，以及 `applies_to.model_tags` 和 `applies_to.variants`。 |
| `promote_to_rule`、`priority` | 分别为 `<checkpoint>/<rule_id>` 字符串与排序用整数。 |

需要为 S2 提议量化范围时，可在 frontmatter 中声明如下内容。模块名应与实际模型一致，声明 `forward_change: true` 时由 S2 的补丁流程完成并验证改动。

```yaml
qat_scope:
  include_modules: [backbone, head]
  exclude_modules: [postprocess]
  exclude_roles: [postprocess]
  forward_change: false
```

## 校验与检索

在交付仓库根目录运行 lint，可同时校验内置包和指定项目包。

```bash
uv run --locked mcp-axera knowledge lint --project /absolute/path/project.toml
```

迁移、拆分或合并产生新 ID 时，在正文的「相关」小节以普通文本注明来源，例如「迁移自 `practices.qat-axera.quant_spec`」或「拆分自 `practices.qat-axera.formal_training`」。能核实旧版本时附上对应的 `vN`。历史 ID 用于审计，历史正文从相应版本的归档知识包读取。

同类 Finding 可在 `finding-codes.yaml` 使用相同的 `knowledge_topic`。lint 提示引用缺少主题的 Finding 时，在对应的内置或项目注册表补充主题。lint 也会提示混合多个已知诊断主题、问题条目缺少诊断小节、参数字段夹带检查清单、核心训练参数类型不合规及通用阶段条目使用扩展训练键。 [训练参数注册表](qat_mcp/practice/training-config.yaml)

启动 MCP 后，通过 `qat://knowledge/index` 查看已加载条目的 frontmatter，通过 `qat://knowledge/<id>` 读正文。可以用 `qat_knowledge_search` 验证匹配信号，例如传入 `{"stage":"s4_structure_smoke","findings":["s4_requant_source"]}`。
