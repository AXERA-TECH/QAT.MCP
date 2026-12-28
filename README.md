# QAT.MCP (`mcp-axera`)

本仓库提供面向 AXERA NPU 的 QAT stdio MCP 服务和 S1–S7 工作流定义。流程包含环境与工作区、FP32 基线、PT2E 与 PTQ、QuantONNX 预检与试编译、正式 QAT、最终 AXModel 导出与编译、评测。每次运行绑定一个 Project、一个 ModelSpec 和一个 Profile。

> 文档导航：[AXERA 设计索引](docs/design-axera/README.md) · [七阶段流程](docs/stages.md) · [知识路由](docs/knowledge-routing.md) · [知识条目编写指南](knowledge-authoring.md) · [知识路由提交模板](docs/templates/knowledge/README.md) · [协作约定](AGENTS.md)

## 启动

在交付仓库根目录执行以下命令。服务端要求 Python 3.11 或更高版本。项目的训练和编译解释器在受信 Project TOML 中配置。

```bash
uv sync --locked --python 3.12
uv run --locked mcp-axera --project /absolute/path/project.toml
```

将同一命令登记到支持 MCP `2026-07-28` 的 Host。服务端从标准输入接收 MCP 消息。Agent 在 `server/discover` 的 `_meta["io.github.qat-mcp/discovery"]` 读取流程定义，也能读取 `qat://practice/qat-axera`。stdio 上的 `tools/list` 返回当前可调用工具。

省略 `[project].state_dir` 时，状态保存在源码旁的 `<项目目录名>-qat/`，也可显式指定源码目录外的位置。新工作区位于 `workspaces/<workspace_id>/`，其中 `pkg/` 是隔离源码，`flow/` 是事件日志，`attempts/` 保存各次尝试的检查证据，`jobs/` 保存任务日志、指标和产物。

## S1 环境与工具链

在目标执行机创建隔离工作区后，Agent 使用 `nvidia-smi` 检查 GPU、驱动和 CUDA 兼容性，再从 PyTorch 2.6.0 的官方 CUDA 构建 `cu118`、`cu124`、`cu126` 中选取兼容版本。项目需要编译 CUDA 扩展时，也核对 `nvcc --version`。 [PyTorch 2.6.0 安装源](https://pytorch.org/get-started/previous-versions/#v260)

默认使用 uv。`QAT_WORKSPACE` 指向 `qat_workspace_create` 返回的源码路径 `path` 的父目录，即 `<state_dir>/workspaces/<workspace_id>`。训练与导出环境安装在 `envs/qat/`，编译与仿真环境安装在 `envs/axera/`，两者与 `pkg/` 同级。AXNN 9.0 使用 Linux x86_64、CPython 3.13。下面的编译环境用 PyTorch 2.8.0 CPU 启动 AXNN 自带的 Pulsar2。

```bash
QAT_PYTHON="$QAT_WORKSPACE/envs/qat/bin/python"
AXERA_PYTHON="$QAT_WORKSPACE/envs/axera/bin/python"

uv venv --python 3.13 "$QAT_WORKSPACE/envs/qat"
uv venv --python 3.13 "$QAT_WORKSPACE/envs/axera"

uv pip install --python "$QAT_PYTHON" \
  --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_TAG}" "torch==2.6.0"
uv pip install --python "$QAT_PYTHON" \
  "onnxruntime==1.21.0" onnx-simplifier "onnx<1.20.0" "onnx-ir<0.1.16" \
  "onnxscript==0.6.2" onnx-graphsurgeon "onnxslim==0.1.98"

uv pip install --python "$AXERA_PYTHON" \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0"
uv pip install --python "$AXERA_PYTHON" \
  "https://huggingface.co/AXERA-TECH/Pulsar2/resolve/main/9.0/axnn-9.0-cp313-cp313-linux_x86_64.whl" \
  "onnxruntime==1.21.0" "onnx<1.20.0" "onnx-ir<0.1.16" "onnxscript==0.6.2"

uv pip check --python "$QAT_PYTHON"
uv pip check --python "$AXERA_PYTHON"
```

使用默认 uv 环境时省略 `[project].python` 和 `[toolchain.axnn].python`，MCP 依据当前 workspace 解析解释器。使用 Conda 时，将对应字段指向 Conda 环境的实际 `bin/python`，并沿用该环境前缀进行安装和检查。两种环境都在 `[profile].torch_version` 填写实际 CUDA 构建版本，例如 `2.6.0+cu118`。Pulsar2 默认取编译解释器同目录的 `pulsar2`。`[toolchain.pulsar2]` 配置 `version` 和 `launcher_sha256`。用短路径安装的 uv 启动器可用 `tail -n +2 "$QAT_WORKSPACE/envs/axera/bin/pulsar2" | sha256sum` 计算正文 pin。MCP 同时验证启动器指向当前编译环境的 Python。配置显式 `path` 时使用完整文件的 `sha256`，已有完整文件 pin 也可继续使用。

S1 通过 `qat_checkpoint_run` 记录工作区、运行环境、数据路径、工具链和入口检查，再由 `qat_flow_advance` 验收。运行环境检查包含依赖导入和实际 CUDA 张量运算。转换工具链检查调用 `pulsar2 version` 并验证编译解释器可以导入 AXNN 9.0。

`server/discover` 和 Practice 资源提供 S1 的七个有序 subflow。Agent 按蓝图创建 workspace、运行检查、按需安装依赖或补齐入口，再请求 Gate 验收。`s1.env_probe` 在训练环境创建前也能读取 GPU 和驱动信息。`s1.env_deps` 报告训练与编译环境的依赖缺项，以及按驱动报告的 CUDA 上限和 Profile pin 推导的 PyTorch wheel 来源。最终环境验收由 `s1.env` 完成。

每次新运行的 `s1.toolchain` 比较随包 AXERA_QUANT_SPEC 的提交与 GitHub 默认分支 HEAD，记录 `up_to_date`、`different` 或 `unavailable`。发现差异或 GitHub 暂不可达时，门禁仍依据本地验证器及其哈希。QAT.axera 以本地源码为准。 [母版版本和哈希](qat_mcp/adapters/vendor/manifest.json)

## 接入项目任务

由部署者在 TOML 的 `entrypoints` 和 `operations` 注册校验过的项目入口及 argv 模板。MCP 调用只选择当前阶段允许的操作。项目入口将指标和产物写入对应 Job 目录，输出下列格式的 `check.json`。

```json
{
  "passed": true,
  "data": {"metric": 0.9},
  "artifacts": ["report.json"]
}
```

对于 Job 类型的检查，`qat_checkpoint_run` 第一次调用返回 `job_id`。通过 `qat_job_status` 轮询终态，再用相同 checkpoint 和 `job_id` 登记结果。Gate 会复算证据 SHA-256。训练、评估、导出和转换可由对应 Action 工具启动。

S2 通过 `qat_eval(mode=float)` 评估 FP32 基线，等数据和结构检查通过后启动。配置了 `export.float_precheck` 时，用 `qat_export(purpose=float_precheck, opset=21)` 运行 float ONNX 预检。项目的 argv 模板可用 `{opset}` 接收 21。导出 Job 或结果解析出错时，仍将 Job ID 提交给 `s2.float_onnx`，S2 会保留错误并记录跳过。S4 和 S6 的 QuantONNX 验收继续使用各自的门禁。

通用操作可通过 `result_schema`（JSON Schema Draft 2020-12）约束成功结果的 `data` 字段，并通过 `required_artifacts` 声明必须登记的 Job 相对路径。Profile 可声明 `quant_config`，由只读工具 `qat_resolve_config` 返回其 workspace 相对路径及 SHA-256。

默认使用 `axera` Adapter。下游任务可声明产物输入。变量 `{source_checkpoint}` 由 Adapter 从相应 CheckResult 或 Handoff 解析，Job 对其执行 SHA-256 校验。

S1 默认使用随包固定版本交付的 QAT.axera utilities 和 AXERA_QUANT_SPEC。注册项目入口时可在 argv 模板中用 `{qat_axera_root}`、`{axera_quant_spec}`、`{pulsar2}` 获取工具链路径。母版目录保存上游许可证、版本和文件哈希。 [母版清单](qat_mcp/adapters/vendor/manifest.json)

```toml
[operations."export.final"]
entrypoint = "export"
args = ["--checkpoint", "{source_checkpoint}", "--output", "{job_dir}"]

[operations."export.final".inputs.source_checkpoint]
checkpoint = "s5.best_checkpoint"
artifact = "best.pt"
```

额外的项目适配通过受信包的 `qat_mcp.adapters` entry point 注册，由 Project 显式选择。

Job 默认在 `{job_dir}` 中运行。用 `{workspace}` 引用源码目录，固定入口模板也通过该目录查找模块。既有脚本依赖源码 cwd 时，在对应的 `[operations."…"]` 中设置 `cwd = "workspace"`，并显式将产物写到 `{job_dir}`。

使用 `cwd = "workspace"` 时，worker 会比较执行前后的源码清单。源码发生变化会使 Job 失败，`qat_job_logs` 可查看变动的相对路径。

### 交付产物与 S7 评测

正式 QAT 通过 `{init_checkpoint}` 获取 S3 PTQ 决策选中的权重。`s3.ptq_baseline` 在 Job 结果的 `data` 或 `data.ptq_result` 提供 `verdict`、`warm_start`，初始化权重分别来自 S3 的 `ptq_checkpoint` 或 S2 的 `fp32_checkpoint`。

S2 起，阶段 Handoff 提供 `dataset` 和 `fp32_reference`，包含原 CheckResult 的 ID、证据引用和结果数据。默认 Adapter 从 `s2.dataset` Job 实际传入的 `{dataset}` 参数记录数据集路径，项目结果也可显式提供 `dataset_path`。S3 起，Handoff 同时在 `ptq.ptq_metrics` 提供已登记的 PTQ 指标，支持 Job 在 `data` 或 `data.ptq_result` 下提交 `ptq_metrics`、`metrics` 或 `ptq` 指标对象。后继阶段校验 `handoff_in` 通过后可直接读取这些字段。

`s2.dataset` 在 `data.dataset_manifest` 指定已列入 `artifacts` 的 JSON 文件。文件包含 `train`、`validation` 样本 ID 数组及 `validation_protocol`。项目为每条样本提供稳定 ID。MCP 检查重复、划分重叠和样本数，保存清单哈希及划分摘要。

`s3.quant_config` 在 Job 的 `artifacts` 中登记冻结后的 JSON 或 YAML 配置。多个候选文件时，用 `data.quant_config.path` 指明实际配置的 Job 相对路径，可同时提供 `sha256`。S3 PTQ、S4 预检、Smoke 和复检、S5 正式训练与评估及 S6 最终导出都必须在 argv 中使用 `{quant_config}`，也可用解析到同一证据的 `operations.inputs` 别名。Handoff 的 `quant_config` 记录生产 CheckResult、路径和哈希。回退并重新冻结后，下游 Job 按新的配置绑定。

Smoke Job 提交有限的 `data.loss` 或 `data.selected.loss`，报告 `checkpoint_loadable: true` 或 `strict_reload: true`，并登记非空权重。复检绑定 `{smoke_checkpoint}`。试编译登记非空的 `.axmodel`。多个候选产物时，在报告的 `data.smoke_checkpoint` 或 `data.preflight_axmodel` 中提供确切的路径和可选哈希。通过后在 `delivery_outputs` 查看验收后的绑定。

正式训练沿用项目 FP32 训练的保存周期，可按 epoch 或固定步数保存。训练结果在 `data.best_selection` 中提供 `selected_metric`、`direction`（`max` 或 `min`）、`selected_checkpoint` 和 `candidates`。每个候选提供 `checkpoint`、数值 `metric` 和统一的 `epoch` 或全局 `step`。同一 epoch 有多个候选时也记录 step。相同指标优先较早 epoch，再比较 step。训练产物至少登记选中的权重，`s5.best_checkpoint` 将同一文件登记为 `best.pt`。MCP 核对选择与哈希后，S5 Gate、Handoff、QAT 评估和 S6 导出均绑定该文件。

`s5.train_complete` 通过 `data.coverage_manifest` 提交已登记的 JSON 文件。其中 `training` 逐轮提供 `epoch` 和实际训练的 `sample_ids`，`selection` 为每个候选提供 `checkpoint` 和用于打分的 `sample_ids`。每轮及每次候选评估须分别覆盖 S2 的完整训练集和验证集。`data.epochs` 记录训练轮次，`data.protocol` 使用 S2 的验证协议。`s5.qat_eval` 和 `s7.sim_result` 使用同一协议，覆盖清单包含实际评估的 `sample_ids`，并通过 `data.metrics.samples` 提供数量。

S5 评估和 S6 导出使用 `{best_checkpoint}`。S6 结构终检、指标评估和配置生成使用 `{quant_onnx}`，最终编译额外使用 `{pulsar2_config}`。S7 仿真使用 `{axmodel}`。同一产物也可通过 TOML 已登记的输入变量传入。项目结果将文件列入 `artifacts`，有多个候选时在 `data` 用对应字段指定 Job 相对路径或 `{"path": "文件名", "sha256": "…"}`。最终导出的图与外置权重通过 AXERA_QUANT_SPEC 校验并绑定。

最终编译 Job 须在 `artifacts` 登记非空的 `.axmodel`，有多个时以 `data.axmodel.path` 指定最终产物。`s6.convert_axmodel` 登记时校验文件并计算 SHA-256，项目提供的 `data.axmodel.sha256` 或 `data.axmodel_sha256` 须与实际值一致。验收后的引用写入 `delivery_outputs.axmodel`，S6 Handoff 和 S7 入站使用同一绑定。

`[profile.s7]` 支持 `mode = "auto"`、`"board"` 或 `"simulation"`。自动模式根据 `board_available` 和仿真能力选择。通过 `minimum_metrics` 和 `maximum_metrics` 设置指标阈值，`device` 和 `protocol` 可固定板端评测的设备和协议。将板端报告写入 workspace 的 `artifacts/board/`，然后用 `qat_checkpoint_record` 登记相对路径、报告 SHA-256、指标和实际评测的 AXModel SHA-256。S6 与 S7 的报告保存在对应 Handoff，并通过 `qat_flow_status.delivery` 查看。

板端登记同时在 `artifact_refs` 中提供全量验证样本清单及 SHA-256，并通过 `coverage_manifest` 指定该文件。S7 校验所选模式的全量覆盖后才生成验证交付报告。升级前已完成的运行保留原记录，尚在推进的运行须从首个缺少覆盖证据的阶段补跑。

S7 报告记录原生 FP32 与正式 QAT 评估的 CheckResult 和指标。S2、S5 与 S7 的评估使用同一口径时，项目在结果中提供相同的 `data.protocol`，板端通过登记参数 `protocol` 提供。报告只对声明了相同协议的指标计算差值。S7 尚未完成时，核心报告视图的 `s7_status` 根据当前 Attempt 显示 `not_run`、`blocked` 或 `failed`。

## 源码修改与工作区关闭

在 S2–S4 修改 workspace 源码前，用 `qat_patch_import(action="prepare")` 检查快照。编辑后以 `action="preview"` 提交 `scope` 和 `reason`。操作员从 workspace 根目录打开 `proposal.review_diff.path`，核对 diff、SHA-256 和 scope，再签署 `signing_payload`。文件路径和哈希随签名载荷绑定。以 `action="import"` 重传预览参数、`based_on_seq`、`expires_at`、`confirm: true`、`signer` 和 `signer_token`，签名配置同阶段回退。S2 模型补丁保留原生 FP32 基线，等价性入口通过 `{pre_patch_source}` 读取补丁前源码。涉及语义变更时声明 `semantic_change: true`，然后登记独立的 `s2.patch_baseline`。

用 `qat_workspace_close(confirm=true)` 关闭工作区。结束进行中和排队的 Job 后即可关闭，并用 `qat_workspace_create` 创建新工作区。关闭保留源码、日志和证据。

可在受信 Project TOML 的 `[patch_recipes.<id>]` 注册相对 TOML 的统一 diff，并声明 `scope` 和可选的 `semantic_change`。`qat_patch_plan` 准备候选源码，`qat_patch_apply(dry_run=true)` 预览签名载荷，签署后应用。`qat_patch_revert` 用相同机制恢复最新 PatchBundle 之前的源码，并回到该补丁归属阶段。

`scope=config` 的手工导入和 recipe 支持 `pt2e_quantizer`、`runtime` 和 `export_convert` 三个 `config_scope` 值。S3 蓝图在各配置补丁步骤中提供具体值，签署登记后重新验证图和 PTQ。`export_convert` 归 S4，历史 S4 调用可省略该字段。`config_scope` 随预览签名写入 PatchBundle，并用于确定回滚阶段。

## 知识路由

内置知识包含跨模型的 `structure/` 条目和 `stages/<stage-id>/` 的通用入场与诊断条目。模型族条目放在 `practices/<模型族>/`，项目经验放在 `projects/<项目>/`。`[model].practice_tags` 声明已登记的模型族标签。`[project].knowledge` 可指向额外的 Markdown 知识包，也支持已有的 YAML 条目列表。 [知识目录](qat_mcp/practice/knowledge/) · [S1–S7 路由](docs/knowledge-routing.md)

S1–S7 蓝图均提供 `analyze_failure`。检查失败后，Agent 通过 `qat_flow_history` 分页读取历史，用当前 CheckResult 的 `check_id` 和 `attempt_id` 筛选对应的 `check_failed` 路由事件。无结果或仅匹配通用知识时，事件标记 `needs_agent_analysis: true`。Agent 结合登记的证据、关联 Job 日志、报告和上游 Handoff 给出归因与验证步骤。历史事件可从知识引用的 `reasons` 判断是否命中规则、Finding、症状或结构标签。

新条目使用 YAML frontmatter 和 Markdown 正文。必填字段为 `id`、`title`、正整数 `version`，ID 与条目相对路径对应。项目包模板、完整字段表和校验命令见编写指南。 [知识条目编写指南](knowledge-authoring.md)

原生 FP32 全量基线 `s2.baseline` 登记通过后，MCP 依次自动登记 `s2.knowledge_route` 和 `s2.qat_scope_plan`。这两个步骤在 `server/discover` 中带有 `auto_run: true`，结果可从 `qat_flow_status` 的 `checks` 查看。项目可以在结构 Job 的 `data` 提供实际 FP32 图的 `graph_operators`、覆盖声明 `graph_complete`，以及 `modules` 模块类型映射。RoPE 探查结果见知识路由证据中的 `data.structure_checks.rope`。折叠走 S2 的 patch 与回归流程，涉及语义变更时使用 `s2.patch_baseline` 单独登记评估结果。

`s2.qat_scope_plan` 是独立子流程。S2 内的知识路由证据仍有效时，可调用同名 Checkpoint 单独重跑量化范围规划。

`s2.qat_scope` 的项目入口可用 `{qat_scope_plan}` 接收已登记的规划 JSON。S2 Handoff 的 `qat_scope_provenance` 可追溯冻结检查、规划与知识路由。使用既有配置的入口可继续执行，交接也会保存可用的规划建议。

S3 在 S2 Handoff 校验后自动登记 `s3.knowledge_entry`，提供入场查验项。检查失败或产生 Finding 时会自动查询诊断知识。`s3.knowledge_route` 汇总 readiness、结构预检、图导入、图对齐、量化配置和 PTQ 对应的失败或 Finding。各来源的 CheckResult 和路由事件 ID 保存在 `data.sources` 中。

需要修复本地 QAT.axera 时，用 `qat_axera_toolchain_patch` 的 `stage` 动作创建隔离候选源码。编辑后用 `inspect` 获取指纹，审阅通过后将指纹与 `confirm: true` 传给 `import`。后续项目入口通过 `{qat_axera_root}` 使用登记的快照。图导入、图对齐、量化配置和 PTQ 重验后，`s3.handoff_out` 通过 `qat_flow_advance` 生成交接并进入 S4。

`qat_flow_status` 返回当前阶段的 `knowledge_refs`，路由事件见 `qat_flow_history`。可以调用 `qat_knowledge_search` 手动查询，如传入 `{"structure_tags":["rope"]}`。通过 `qat://knowledge/index` 查索引和 frontmatter，通过 `qat://knowledge/structure.rope` 读正文。落盘索引位于 `<state_dir>/knowledge/index.json`。阶段检查顺序以 Practice 蓝图为准。

S4 在 S3 Handoff 校验后自动登记 `s4.knowledge_entry` 和 `s4.deferred_findings`。在 `s4.structure` 和 `s4.structure_recheck` 的 Job 结果中通过 `data.onnx.path` 指定部署图，并将图和外部权重文件登记在 `artifacts`。只有一份已登记的 ONNX 时可省略 `data.onnx.path`。MCP 在 Job 内运行内置 AXERA_QUANT_SPEC，并登记 `data.quant_spec` 和 `qat-axera-quant-spec.json`。已配置的外部验证器使用约定的 CLI，登记退出判定及错误摘要。

`s4.readiness_onnx` 默认消费结构报告。注册自定义诊断时，可通过 `{quant_spec_report}` 使用同一报告。试编译可通过 `{quant_onnx}` 接收复检通过的部署图。Smoke 复检与试编译通过后，`s4.handoff_out` 调用 `qat_flow_advance` 生成交接。

S3/S4 的诊断汇总从原路由事件读取知识引用。S4 延迟 Finding 同时记录 S3 源检查的路由事件 ID。S5 的内置知识提供正式训练、候选选优和复评的查验项。S5/S7 在归因就绪后通过蓝图中的 `qat_flow_diagnose` 登记诊断，并保存失败 CheckResult 对应的知识引用和路由事件 ID。项目配置诊断入口时，可预先运行该入口以补充证据。

S5 Handoff 校验通过后，S6 自动登记 `s6.knowledge_entry`。业务检查失败或产生 Finding 时，MCP 会关联相应的知识路由事件，可用 `s6.knowledge_route` 汇总。最终 QuantONNX 规范违规的默认 scope 是 `export_pipeline`，会提供回 S4 的候选。已有失败结果可用原 Job ID 重新登记以补齐 scope。

Job 输出的 `data.findings` 使用已登记码或 Adapter 私有 `adapter_*` 码。项目知识条目如需直接引用 Adapter 私有码，可登记在自定义 Practice 文件旁的 `finding-codes.yaml`，使用 `schema_version: 1` 和 `codes: [{code: adapter_扩展码}]`。`agent_*` 用于人工和 Agent 注记。Job 报告未注册码或 `agent_*` 时，MCP 将 CheckResult 记为 `error`，在 `data.evidence.reason` 写入 `unregistered_finding_code` 并保留原始 Job 证据。该 CheckResult 省略 `findings`，S2 Float ONNX 仍可按 Gate 规则跳过。

## S5 正式训练配置

`s5.train_advice` 逐项合并通用默认值、模型族或项目知识建议和 Profile 显式值，优先采用 Profile，再采用知识建议。结果通过 `training_config_sources` 记录每项来源，通过 `training_config_extensions` 列出项目扩展键，通过 `conflicts` 记录冲突。核心键及类型见注册表。 [训练参数注册表](qat_mcp/practice/training-config.yaml)

在 Project TOML 的 `[profile.training_config]` 配置项目值，并为支持读取配置的正式训练入口添加 `{training_config}`。以下示例假定项目入口支持 `--training-config`。

```toml
[profile.training_config]
lr = 0.0001
epochs = 20

[operations."train.formal"]
entrypoint = "train"
args = ["--weights", "{init_checkpoint}", "--quant-config", "{quant_config}", "--training-config", "{training_config}"]
```

MCP 在 Job 目录写入 `training_config.json`，优先采用当前 Attempt 内有效且带知识来源版本的 `s5.train_advice`，需要时即时解析。`s5.train_complete` 登记快照路径、文件 SHA-256、来源、冲突和可用的建议 CheckResult ID。两种取值方式都会登记 `training_config.knowledge_provenance`，其中包含查询 ID、各知识包版本和 Profile 覆盖前入选参数的知识条目版本。建议的 `training_config_sha256` 是配置对象的规范化哈希。入口未引用占位符时沿用原有参数，并登记 `training_config_bound: false`。项目入口可通过 `data.training_config_actual` 回报实际使用的配置供审计。

## 阶段回退

`server/discover` 公布允许的回退规则。Agent 从 `qat_flow_status.route_candidates` 查看当前证据匹配的候选。S5/S7 先用 `qat_flow_diagnose` 登记归因，再把返回的 `diagnosis_id` 交给 `qat_flow_route`。使用 `dry_run: true` 可以预览要重跑的阶段和会失效的 Handoff。

Handoff 失效时，`blocked_reasons` 返回首个受影响的阶段和原因。环境指纹变化回 S1，Contract 变化回 S2。Job 的明确环境错误通过 Finding 提供回 S1 的候选。修改 Project TOML 的 `[model.contract]` 后重启 MCP 服务以加载新配置。既有 Checkpoint 在重新验收后才带有新指纹。原生 FP32 基线失效时，可签名回滚至原生源码后重建基线，也可关闭工作区并开启新一轮。

如果 `blocked_reasons` 显示 `input_fingerprint_unavailable`，待环境探测恢复后重查 `qat_flow_status`，在同一个 Attempt 继续。探测持续失败时，可预览并由操作员签署 `t_s1_probe_unavailable` 回 S1。若解释器路径确认缺失，状态显示 `input_fingerprint_missing` 原因，并提供现有 S1 回退候选。

只有 `[project].env_keys` 将 `CUDA_VISIBLE_DEVICES` 传给 Job 时，该变量才参与 QAT 环境指纹。若旧 S1 证据曾绑定一个 Job 未继承的值，升级后会提示回 S1 重新验收。

需要人工确认时，部署者在 Project TOML 的 `[project].route_allowed_signers` 配置 OpenSSH allowed signers 公钥清单，格式如 `operator ssh-ed25519 公钥内容`。操作员审阅预览后，将 `signing_payload` 原样写入文件，签名时保留原始字节。

```bash
ssh-keygen -Y sign -f /path/to/operator_key -n qat-mcp-route proposal
```

提交同一个回退请求，并附上 `confirm: true`、`signer`、`proposal.sig` 正文作为 `signer_token`，以及预览中的 `expires_at` 和 `based_on_seq`。回退后从目标阶段重新验收，历史交接与决定可从 `qat_flow_history` 查询。

`qat_flow_confirm`、`qat_flow_force`、`qat_flow_waive` 采用同一签署流程。S2 语义补丁的评估结果需要人工确认。`force` 和 `waive` 作用于 Practice 允许的失败项，签署后原始 CheckResult 保留。S3 签署对齐残差例外后仍需完成量化配置与 PTQ。

## 贡献知识库（Knowledge Contributions）

QAT.MCP 的知识路由库（`qat_mcp/practice/knowledge/`）会在 S1–S7 各阶段与失败诊断时自动匹配并下发给 Agent 和工程师。**非常欢迎并鼓励客户、社区用户以及 Coding Agent 将实战中沉淀的模型族 QAT 配方、算子/结构改造经验与排障闭环提交回本仓库**，让每一位后来者都能自动复用。

我们按适用范围提供了 4 类标准知识路由模板（详见 [知识路由提交模板说明](docs/templates/knowledge/README.md)）：

- **跨模型结构与量化域问题（`structure/`）**：[structure.template.md](docs/templates/knowledge/structure.template.md)
- **模型族 QAT 交付经验（`practices/<family>/`）**：[practice.template.md](docs/templates/knowledge/practice.template.md)
- **通用阶段排障专题（`stages/<stage-id>/`）**：[stage.template.md](docs/templates/knowledge/stage.template.md)
- **具体项目/客户场景经验（`projects/<project-id>/`）**：[project.template.md](docs/templates/knowledge/project.template.md)

### 提交方式

1. **客户 / 非代码贡献者（GitHub Issue）**：直接点击仓库 **Issues → New Issue → 知识条目提交（Knowledge Submission）**（表单模板见 [knowledge-submission.yml](.github/ISSUE_TEMPLATE/knowledge-submission.yml)），填写现象、根因、修复步骤与脱敏验证结果，维护者会整理合入知识包。
2. **开发者 / 社区用户（Pull Request）**：复制对应模板到 `qat_mcp/practice/knowledge/`，同步更新 `tags.yaml` 与 `index.yaml`（参考 [编写知识条目](knowledge-authoring.md)），运行以下命令确认 0 warning 后提交 PR：
   ```bash
   uv run --locked mcp-axera knowledge lint
   uv run --locked pytest -q tests/test_knowledge.py
   ```
3. **Coding Agent 自动沉淀**：在项目 QAT 调优或排障完成后，直接指示 Agent 读取 `docs/templates/knowledge/README.md` 与对应模板，自动脱敏生成条目并通过 `knowledge lint` 验证后发起 PR。

## 验证

```bash
uv run --locked ruff check .
uv run --locked mcp-axera knowledge lint
uv run --locked pytest -q
uv run --locked --with onnx==1.19.1 pytest -q
```

## 许可证

本项目基于 [BSD 3-Clause License](LICENSE) 发布。随包附带的上游工具链组件（`qat_mcp/adapters/vendor/`）各自保留其原始许可证声明。
