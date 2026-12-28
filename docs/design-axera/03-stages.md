# 03 七阶段流程

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[04-ptq.md](04-ptq.md)、[06-mcp.md](06-mcp.md)

## 1. 总览

| Stage | 名称 | 目标 | 出口 |
|---|---|---|---|
| S1 | `s1_env_setup` | 环境与工作区 | 环境 + 路径 + 入口 + 工具链 |
| S2 | `s2_baseline_validation` | 基线与模型验证 | 数据集 + FP32 模型结构与基线 + QatScope + 变更验证 |
| S3 | `s3_prepare_ptq` | PT2E 构图、量化配置与 PTQ | 图对齐 + 配置 + PTQ 指标 |
| S4 | `s4_structure_smoke` | 结构预检与 Smoke | 结构 + smoke + 复检 + preflight |
| S5 | `s5_qat` | 正式 QAT | 训练完成 + best + qat_eval |
| S6 | `s6_export_final` | 导出、终检与最终 AXModel 转换 | 交付 ONNX + 配置 + 最终 AXModel |
| S7 | `s7_evaluate` | 板端/仿真评测与报告 | 权威评测 + S7Report |

> Stage ID 采用 `s3_prepare_ptq`、`s7_evaluate` 等新命名；如果实现中沿用旧 ID，需要在 Practice 中做兼容映射。

## 2. 通用约定

- **交互模式（工具箱 + Gate）**：MCP 在 init（`server/discover`）时把完整 S1–S7 流程定义（各 Stage 的 `entry`、`subflows`、工具映射、`checkpoints`、`gate`、`transitions`）返回给 Agent；Agent 作为调用者逐 Stage 调用对应工具箱动作与 `qat_checkpoint_run` 完成当前阶段工作，最后调用 `qat_flow_advance` 由 MCP 校验 Gate、生成 `HandoffEnvelope` 并放行到下一 Stage；
- 每个 Stage 有 `entry`、`subflows`、`gate`、`handoff_out`；
- Checkpoint 有 `severity` / `blocking` / `runner` / `rules` / `evidence`；
- Gate 只消费 CheckResult，不消费 Agent 自由文本；
- 任何跨阶段回流都写 `Decision`；
- `force` / `waive` 必须 human-only；
- Stage 重入创建新 Attempt；
- 知识路由 advisory，不改变 Gate。当前检查失败后，Agent 按蓝图判断是否需要自行分析，使用该 CheckResult 触发的知识路由结果。 [触发条件与分析所需证据](06-mcp.md#11-mcp-init-流程下发serverdiscover)

## 3. S1 环境与工作区

### 3.1 Subflow

`s1.workspace_init` 为 bootstrap 入口：无 workspace 时由 Agent 先调用 `qat_flow_start`（或 `qat_workspace_create`）获取 `workspace_id` 与初始 `FlowContext`，再检查 `s1.workspace`。

```text
bootstrap: qat_flow_start(project?, mode?) -> workspace_id + 初始 FlowContext

s1.workspace_init
  -> checkpoint.run(s1.workspace)

s1.env_check
  -> checkpoint.run(s1.env_probe)
  -> checkpoint.run(s1.env_deps)
  -> 按目标机探测结果安装缺失依赖（P0 由 Agent 执行，P1 支持 environment.install）
  -> checkpoint.run(s1.env)

s1.dataset_path_check
  -> checkpoint.run(s1.dataset_path)

s1.toolchain_check
  -> checkpoint.run(s1.toolchain)
  -> checkpoint.run(s1.convert_toolchain)

s1.entrypoint_check
  -> checkpoint.run(s1.entrypoints)
  -> entrypoint.scaffold（只补缺失）
  -> checkpoint.run(s1.entrypoints)

s1.failure_analysis
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）

s1.handoff_out
  -> 生成 S1Handoff
```

### 3.2 Checkpoint

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s1.workspace` | blocker | true | 目录、mode、source state、workspace.json |
| `s1.env_probe` | info | false | 探测目标执行机的 Python ABI、平台、驱动、CUDA 和 GPU |
| `s1.env_deps` | warning | false | 读取已安装依赖版本，按驱动报告的 CUDA 能力和 Profile pin 列出兼容的 PyTorch wheel 源及缺项 |
| `s1.env` | blocker | true | 依赖版本与导入、PyTorch CUDA 实际执行、entrypoint probe |
| `s1.dataset_path` | blocker | true | 路径存在/可读；内容校验在 S2 |
| `s1.toolchain` | blocker | true | 校验本地 QAT.axera utilities 和 AXERA_QUANT_SPEC，并记录 GitHub 版本检查 |
| `s1.convert_toolchain` | blocker | true | Pulsar2 版本符合 pin，AXNN 9.0 在 CPython 3.13 中可导入 |
| `s1.entrypoints` | blocker | true | role 解析、文件存在、manifest |

### 3.3 Gate

```text
s1.workspace
s1.env
s1.dataset_path
s1.toolchain
s1.convert_toolchain
s1.entrypoints
```

S1 不允许 force。环境、路径、toolchain、入口不成立时，后续结论不可信。

每次新的 QAT 运行在 `s1.toolchain` 查询 AXERA_QUANT_SPEC 的 GitHub 默认分支 HEAD，将它与随包清单中的提交比较。检查证据记录双方提交及 `up_to_date`、`different` 或 `unavailable`。有差异或 GitHub 暂不可达时，仍按当前运行固定的本地验证器及哈希判断门禁。更新母版通过独立维护操作完成。QAT.axera 以本地源码为准，校验本地文件和 pin。

### 3.4 S1Handoff

包含：

```text
workspace_id / mode / source_state
env_fingerprint
dataset_path
toolchain
entrypoints / manifest hash
checks
```

### 3.5 AXERA 依赖与安装

**AXNN 9.0 使用 CPython 3.13（`cp313-cp313`）、Linux x86_64。** 在目标项目执行机上为该 wheel 准备满足 ABI 的隔离环境。MCP 服务端 Python 由服务自身的运行要求决定。

1. 工作区创建后，Agent 在目标执行机运行 `nvidia-smi`，记录 GPU、驱动版本和驱动报告的 CUDA 能力。项目需要编译 CUDA 扩展时，另用 `nvcc --version` 记录本地 Toolkit 版本，并检查扩展的编译要求。
2. 从 PyTorch 2.6.0 官方 CUDA 构建 `cu118`、`cu124`、`cu126` 中选择与驱动、GPU 架构、Python ABI 和系统兼容的 wheel 源。选择以目标执行机的探测结果为准。没有兼容构建时，记录原因并阻断 S1。 [PyTorch 2.6.0 官方安装源](https://pytorch.org/get-started/previous-versions/#v260)
3. P0 由 Agent 安装，P1 可通过声明式 `environment.install` 执行同一计划。默认使用 uv。`QAT_WORKSPACE` 指向 `qat_workspace_create` 返回的源码路径 `path` 的父目录，即 `<state_dir>/workspaces/<workspace_id>`。训练与导出环境安装在 `envs/qat/`，编译与仿真环境安装在 `envs/axera/`，两者与 `pkg/` 同级。AXNN 9.0 使用 Linux x86_64、CPython 3.13。下面的编译环境用 PyTorch 2.8.0 CPU 启动 AXNN 自带的 Pulsar2。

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

使用默认 uv 环境时省略 `[project].python` 和 `[toolchain.axnn].python`，MCP 依据当前 workspace 解析解释器。使用 Conda 时，将对应字段指向 Conda 环境的实际 `bin/python`，并沿用该环境前缀进行安装和检查。两种环境都在 `[profile].torch_version` 填写实际 CUDA 构建版本，例如 `2.6.0+cu118`。Pulsar2 默认取编译解释器同目录的 `pulsar2`。`[toolchain.pulsar2]` 固定 `version`，默认 uv 启动器用 `launcher_sha256` 固定移除解释器启动段后的脚本正文，并单独核对启动段所选的解释器。用 `path` 指定编译器绝对路径时配置完整文件的 `sha256`。

CPython 3.13 已验证可安装 `onnx-simplifier` 0.5.0 和 `onnxsim` 0.8.1。

安装后，使用实际执行任务的解释器验证各依赖可导入，记录 `torch.__version__`、`torch.version.cuda`、`torch.cuda.is_available()`，并在项目选定的 GPU 上执行一次 CUDA 张量运算。重新校验 AXNN 的 Python ABI 和版本。S1 证据记录实际安装版本、wheel 来源、解释器和驱动信息，供 `env_fingerprint` 和后续复验使用。

AXNN 9.0 wheel 提供 `pulsar2` 命令，工具链配置可将该命令用作编译入口。S1 执行 `pulsar2 version` 校验实际可用的编译器。

AXNN 9.0 编译器导入时使用 PyTorch 2.6.0 缺少的 `torch.float4_e2m1fn_x2` 和 `torch.float8_e8m0fnu`。使用该 wheel 的 `pulsar2` 命令时，为编译器单独准备 CPython 3.13 环境并安装兼容的 Torch。训练与导出使用项目的 CUDA PyTorch 2.6.0。训练环境中可固定 `onnxslim==0.1.98` 以满足 PyTorch 2.6.0 的 SymPy 版本要求。

## 4. S2 基线与模型验证

### 4.1 Subflow

```text
s2.handoff_in
  -> checkpoint.run(s2.handoff_in)

s2.dataset_check
  -> checkpoint.run(s2.dataset)

s2.model_inspect
  -> checkpoint.run(s2.model_structure)

s2.baseline_eval
  when s2.dataset 和 s2.model_structure 均通过
  -> qat_eval(mode=float)
  -> checkpoint.run(s2.baseline)

s2.knowledge_scope
  when s2.baseline 已登记且通过
  -> 自动登记 s2.knowledge_route，可显式重跑

s2.qat_scope_plan
  when s2.knowledge_route 已登记且通过
  -> 自动登记 s2.qat_scope_plan
  -> S2 内可用有效的知识路由证据单独重跑规划

s2.model_surgery / s2.agent_surgery
  when findings.any(model_forward / network_structure)
       或 qat_scope.forward_change
  -> qat_patch_plan / qat_patch_apply
     或 qat_patch_import
  -> checkpoint.run(s2.weight_load)
  -> checkpoint.run(s2.model_structure)
  -> checkpoint.run(s2.equivalence)

s2.qat_scope_freeze
  -> checkpoint.run(s2.qat_scope)
  -> 可通过 {qat_scope_plan} 绑定规划 JSON

s2.patch_baseline
  when patch.semantic_change
  -> checkpoint.run(s2.patch_baseline) 提交补丁后评估 Job
  -> checkpoint.run(s2.patch_baseline, job_id) 登记结果

s2.float_onnx_precheck
  when capability('export.float_precheck')
  -> qat_export(purpose=float_precheck, opset=21)
  -> checkpoint.run(s2.float_onnx)

s2.failure_analysis
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）

s2.handoff_out
  -> 生成 S2Handoff
```

### 4.2 Checkpoint

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s2.handoff_in` | blocker | true | S1Handoff / model / contract / checks |
| `s2.dataset` | blocker | true | 配置、路径、类别、样本可读、全量扫描 |
| `s2.model_structure` | blocker | true | FP32 模型的模块结构、ModelSpec 声明、eager forward 与 Contract；语义 patch 后复检 |
| `s2.baseline` | blocker | true | 原生 FP32 全量评估；指标齐全；协议一致 |
| `s2.knowledge_route` | info | false | 原生 baseline 通过后自动探查 RoPE，并查询 QatScopeProposal / 诊断知识 |
| `s2.qat_scope_plan` | info | false | 知识路由通过后自动规划量化范围，输出 forward patch 需求；无适用建议时使用默认范围 |
| `s2.weight_load` | blocker | true | strict load：missing/unexpected/shape mismatch=0 |
| `s2.equivalence` | blocker | true | CPU/CUDA 随机输入 cos/MAE/max_abs |
| `s2.qat_scope` | blocker | true | 校验/冻结 QatScope |
| `s2.patch_baseline` | blocker | when semantic_change | 采样评估，不覆盖官方 baseline |
| `s2.float_onnx` | warning | false | opset 21、checker、ORT、Contract |

### 4.3 Gate

```text
s2.dataset
s2.model_structure（当前 workspace 状态）
s2.baseline
s2.qat_scope
s2.float_onnx（capability；检查失败或导出报错可 skip）
s2.weight_load（有 model_forward/network_structure patch）
s2.equivalence（同上）
```

### 4.4 规则

- baseline 必须是 **pre-patch**；
- patch 后 strict load / equivalence 失败不能进入 S3；
- 语义变更才做 patch_baseline；
- QatScope 默认 full model，排除已声明 pre/post；无 knowledge 是正常路径；
- float ONNX 失败记录后跳过。

RoPE 探查对所有项目默认执行，时点为原生 FP32 全量基线登记通过后。探查结果保存在 `s2.knowledge_route` 的独立证据中，并绑定所用的 baseline CheckResult。Adapter 可在结构结果中提供实际 FP32 forward 图的 `graph_operators`（字符串列表）和 `graph_complete`（布尔值，声明部署输入及相关图路径的覆盖），以及 `modules`（模块路径到类型的映射）。显式旋转位置编码算子属于确认信号，算子组合、模块名及 workspace Python 源码中的 RoPE 调用和内联旋转公式属于疑似信号。缺少足够图证据时使用 `insufficient_evidence`，完整图及已检查信号均无命中时使用 `not_detected`。探查覆盖限于已提交的图证据及启发式规则。执行折叠仍按 S2 模型 patch 及回归流程。语义变更后的评估单独登记为 `s2.patch_baseline`，原生指标保留作对照。

静态 Practice 用 `required_when_operation` 表示 Adapter 宣告该操作时必须取得 CheckResult。S2 的 float ONNX 预检启用 `skip_on_failure` 和 `skip_on_error`，记录结构检查失败、导出 Job 失败或结果解析错误。Gate 和 Handoff 保留原判定并记录跳过原因。缺失、过期、任务取消或丢失仍需处理后才能推进。S4 和 S6 的 QuantONNX 检查继续按各自门禁执行。

S2 FP32 基线使用 Adapter 绑定的模型、数据集和评估配置。量化配置的解析与冻结放在 S3。S2 Blueprint 的模型修改分支通过 `qat_patch_import` 登记 Agent 编辑，并从新 Attempt 执行补丁回归检查。原生基线及其依赖按旧源码 digest 验证。

S2 Handoff 的 `qat_scope_provenance` 记录冻结结果、规划 CheckResult 及知识路由来源。配置 `{qat_scope_plan}` 时，`plan_binding` 同时记录 Job 实际读取的规划文件及哈希。已有项目配置仍可直接冻结范围，Handoff 可附上当时有效的规划建议。

S2 失败分类：

| 失败 | 处理 |
|---|---|
| ImportError / shared lib / ABI / CUDA init，且 `env_fingerprint` 未变 | `s2_env_unavailable` -> S1 |
| `env_fingerprint` 已变 | `handoff_invalidated(cause=env_fingerprint_changed)` -> S1 |
| 指标掉点 / 协议不一致 / 指标缺失 | 留在 S2 |
| checkpoint 不存在 / 不可加载 | 留在 S2 |
| 数据集路径 / 样本问题 | 留在 S2 |
| CUDA 不可用但入口正常，等价性需要 CUDA | `s2_equivalence_cuda_unavailable`，留在 S2 |

S1 的环境校验是入口级，不保证 S2 全量 eval 不会暴露 lazy import、CUDA 初始化或环境漂移。

#### 4.4.1 FP32 模型结构检查

AXERA Adapter 在 workspace 中用项目入口构建 `ModelSpec` 对应的 FP32 模型并加载声明的 checkpoint。`s2.model_structure` 检查实际模型变体、模块清单以及 ModelSpec 已声明的关键模块类型与连接约束。Adapter 用 `input_spec` 构造样例输入，按项目声明的部署入口和张量映射执行 eager forward，对照 Contract 校验输入与输出的数量、顺序、shape 和 dtype。具体模型约束由项目或 Adapter 提供。

首次通过后才能开始全量 FP32 基线。应用 `model_forward` 或 `network_structure` 补丁后，使用原 FP32 checkpoint 重新检查修改后的模型。证据记录相对于实际 pre-patch source state 的模块变化。项目或 PatchRecipe 声明了预期结构变化时，逐项校验实际变化。strict load 和数值等价性仍由各自的 Checkpoint 验收。

CheckResult 记录模块清单、声明约束逐项结果、样例输入和实际张量签名，证据绑定 `model_spec_hash`、checkpoint SHA-256、Contract revision、`workspace_digest` 和 `env_fingerprint`。发生模型、checkpoint、Contract 或源码变更时，S2 Gate 要求当前状态下的新结果。结构失败留在 S2，环境故障沿用本阶段的 S1 回流规则。

本检查通过项目的 eager 路径运行。S3 `s3.structure_preflight` 继续诊断 PT2E/QDQ 风险，S4 `s4.structure` 验收导出后的 QuantONNX。

#### 4.4.2 数据集与 FP32 基线证据

由项目 Adapter 校验训练和评估 split，保存数据清单摘要、样本数和样本可读性证据，任务声明类别时同时校验类别。评估前后复核评估清单与 FP32 checkpoint 哈希。报告记录实际评估 split、样本数、输入形状、设备、指标、评估器和任务配置版本。

`s2.baseline` 绑定提交时的 `s2.dataset` 与 `s2.model_structure` CheckResult。依赖被重跑或证据失效时，该基线需要重新验证。基线使用项目的全量评估模式，不接受缓存指标或小样本联调结果。

### 4.5 S2Handoff

包含：

```text
checkpoint（FP32）
dataset / baseline metrics
model_structure（当前 check_id / evidence_refs）
contract
QatScope
weight mapping / patches
float ONNX
checks
```

## 5. S3 PT2E 构图、量化配置与 PTQ

### 5.1 Subflow

```text
s3.handoff_check
  -> checkpoint.run(s3.handoff_in)

s3.knowledge_entry
  -> S2Handoff 通过后自动登记入场知识和默认查验项

s3.inspect
  -> checkpoint.run(s3.readiness_torch)
  -> checkpoint.run(s3.structure_preflight)
  -> checkpoint.run(s3.graph_import)
  -> checkpoint.run(s3.graph_alignment)
     graph_import 必须先于 graph_alignment

s3.knowledge_route
  -> 自动路由失败点的规则、症状、结构标签与 Finding
  -> 可显式运行 checkpoint.run(s3.knowledge_route) 汇总当前诊断建议，含量化配置和 PTQ 的失败或 Finding
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）
  -> PT2E 量化器配置修复的 prepare、preview、import 均声明 scope=config、config_scope=pt2e_quantizer
  -> 运行时配置修复的 prepare、preview、import 均声明 scope=config、config_scope=runtime
  -> 从新 S3 Attempt 重新验证图导入、图对齐、量化配置与 PTQ

s3.patch_runtime
  when findings.any(scope=framework_runtime, repair_target=pt2e_graph)
  -> qat_patch_plan
  -> qat_patch_apply(require_confirm)
  -> checkpoint.run(s3.graph_alignment)

s3.toolchain_patch
  when findings.any(scope=framework_runtime, repair_target=toolchain)
  -> 在 workspace 的独立候选目录准备本地 QAT.axera 源码
  -> 核对候选指纹，确认后登记补丁及前后指纹

s3.toolchain_revalidate
  when QAT.axera 工具链改动已登记
  -> 新工具链下重跑 s3.graph_import、s3.graph_alignment
  -> s3.quant_ptq 重新登记量化配置及 PTQ 证据

s3.report_semantic
  when findings.any(scope=model_forward / network_structure)
  -> checkpoint.run(s3.model_forward_findings)

s3.quant_ptq
  when check:s3.graph_alignment.status == pass
  -> checkpoint.run(s3.quant_config)
  -> checkpoint.run(s3.ptq_baseline)

s3.handoff_out
  -> qat_flow_advance 校验 S3 Gate
  -> 生成 S3Handoff 并进入 S4
```

子流程组织参考 [v2 S3 阶段流程](../design-v2/detailed/s3.md#3-阶段流程)。入场知识列出默认检查，失败知识依据具体检查和 Finding 补充诊断建议，两者均为建议。工具链修复只登记当前 workspace 的本地 QAT.axera 源码快照。修复记录包含前后指纹，已有 S3 构图、量化配置及 PTQ 证据按绑定失效，保留 S2 原生 FP32 证据。使用同一新工具链版本的其他模型分别按独立运行重验。AXERA_QUANT_SPEC 版本变化继续按独立 pin 处理。

结构预检或后续 PT2E 检查发现应量化的边缺少 Q/DQ 时，可用 `s3_structure_qdq_risk` 路由。Agent 根据 AXERA_QUANT_SPEC、QatScope 和实际 ATen 算子核对预期量化域，再比较 prepared 图的量化注解与 convert 图。确认目标量化域受支持且 QAT.axera 缺少对应算子或边的注解时，归入 `framework_runtime`，修复目标为 `toolchain`。在 workspace 的 QAT.axera 候选快照内补齐算子覆盖和量化域规则，按 `s3.toolchain_revalidate` 与 `s3.quant_ptq` 重新登记证据，并通过 S4 QuantONNX 结构检查验证导出边界。

### 5.2 Checkpoint

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s3.handoff_in` | blocker | true | S2Handoff hash / model / checkpoint / contract / model_structure / checks |
| `s3.knowledge_entry` | info | false | S2Handoff 通过后自动登记默认查验项 |
| `s3.readiness_torch` | info | false | BN、dropout、device、observer、graph_tracing 诊断 |
| `s3.structure_preflight` | warning | false | 源码/float 图 QDQ-blocking 结构前瞻；只产 Finding |
| `s3.graph_import` | blocker | true | 项目导入、模型构建、FP32 权重加载、eager forward |
| `s3.graph_alignment` | blocker | true | export_for_training / prepare_qat_pt2e / 逐层对齐 |
| `s3.knowledge_route` | info | false | 汇总当前有效诊断证据的知识引用；供 Agent 判断修复与回流 |
| `s3.quant_domain_profile` | info | false | 可选：基于 FP32 权重与真实样本统计各层激活分布，按 AXERA_QUANT_SPEC 全位宽域（`U4`/`S4`/`U8`/`S8`/`U16`/`S16`）推荐全局/区域量化域、区分 attention MatMul 与 fused linear、审计 `U4`/对称约束 |
| `s3.quant_config` | blocker | true | 配置生成/解析/dry-run；hash；节点存在 |
| `s3.ptq_baseline` | blocker（执行） | true | 校准、convert_pt2e 评估、掉点归因、warm start |

### 5.3 Gate

```text
s3.handoff_in
s3.graph_import
s3.graph_alignment
s3.quant_config
s3.ptq_baseline
```

`readiness_torch`、`structure_preflight` 和 `quant_domain_profile` 不进 Gate。

Force 语义：

```text
s3.graph_alignment: forceable
s3.quant_config: not forceable
s3.ptq_baseline: not forceable
```

`graph_alignment` 数值对齐 Finding 可以签署 force 或 waive，以继续验证量化配置和 PTQ。模型契约问题、缺失证据及其他检查失败仍按原门禁处理。

### 5.4 PTQ 位置

PTQ 在 S3，不在 S4：

```text
图对齐
  -> quant_config
  -> ptq_baseline
  -> S4 structure/smoke
```

原因：

- PTQ 需要已对齐的图和配置；
- PTQ 指标决定 S5 warm start；
- S4 smoke 可以使用 PTQ checkpoint；
- 失败归因清晰：配置/校准回 S3，结构回 S2/S3。

详细契约见 [04-ptq.md](04-ptq.md)。

### 5.5 S3Handoff

包含：

```text
prepared graph
PTQResult:
  check_id
  quant_config path/hash
  calibration_manifest
  ptq_metrics / fp32_reference / drop
  ptq_checkpoint / sha256
  verdict / warm_start / attribution
structure findings
checks
```

S3Handoff 的 `HandoffEnvelope.ptq` 必须指向该 `PTQResult`。

S3Handoff 通过 `dataset` 和 `fp32_reference` 继续携带 S2 的数据集检查及原生 FP32 基线。S4–S7 的入口和出口使用同一组源 CheckResult。PTQ 指标位于 `ptq.ptq_metrics`，可用同级的 `check_id` 和 `evidence_refs` 回查原始项目结果。

## 6. S4 结构预检与 Smoke

### 6.1 Subflow

```text
s4.handoff_in
  -> checkpoint.run(s4.handoff_in)

s4.knowledge_entry
  -> S3Handoff 通过后自动登记结构、Smoke 和试编译的默认查验建议

s4.deferred_findings
  -> S3Handoff 通过后自动读取对应 S3 Attempt 的延迟 Finding
  -> 校验证据和来源，登记候选修复归属与失效告警

s4.export_precheck
  -> qat_export(purpose=precheck)
  -> checkpoint.run(s4.structure)

s4.readiness
  when capability('s4.readiness_onnx') 且已有 s4.structure 结果
  -> checkpoint.run(s4.readiness_onnx)，结构检查失败时仍可诊断

s4.knowledge_route
  when S4 检查失败或产生 Finding
  -> 自动路由并关联源 CheckResult
  -> 可显式运行 checkpoint.run(s4.knowledge_route) 汇总当前诊断
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）

s4.smoke
  when check:s4.structure.status == pass
  -> qat_train(purpose=smoke)
  -> checkpoint.run(s4.smoke)

s4.recheck
  when check:s4.smoke.status == pass
  -> checkpoint.run(s4.structure_recheck)

s4.pulsar2_preflight
  when check:s4.structure_recheck.status == pass
  -> qat_convert(runner=pulsar2, purpose=preflight, onnx=s4.structure_recheck.onnx)
  -> checkpoint.run(s4.pulsar2_compile)

s4.handoff_out
  -> qat_flow_advance 校验 Gate，生成 S4Handoff
```

### 6.2 Checkpoint

预检由 Adapter 依据 S3Handoff 生成 QuantONNX。检查报告绑定输入 checkpoint、量化配置和 ONNX 的 SHA-256。项目具有单独的 ORT 参考图时，分别登记两份图，并记录 ORT 验收的对象。AXERA 结构规则和试编译使用同一份部署输入图。

默认 Practice 要求 S3 PTQ、S4 预检、Smoke、结构复检、S5 正式训练和 S6 最终导出使用当前 `s3.quant_config` 冻结的同一份配置。Adapter 解析 `{quant_config}`，并接受解析到同一份文件的 `operations.inputs` 别名。配置缺失、配置文件哈希不符或 Job 未绑定配置时阻断执行。Job 及其 CheckResult 保存配置文件路径、SHA-256 和生产它的 CheckResult ID。S3 重新冻结配置后，下游 Job 以新交接为准。

通用 Adapter 在 `export.precheck` 与 `s4.structure_recheck` 的 Job 内调用随包 AXERA_QUANT_SPEC 验证器。部署图在项目结果的 `data.onnx.path` 指定，且须列入 `artifacts`。只有一个已登记 ONNX 时可省略该字段。校验默认开启 `check_value`。报告保存验证器版本、输入图和外部数据哈希及逐条违规。**默认处于参考模式（`[toolchain.axera_quant_spec].spec_mode = "advisory"`），违规仅记录到 `data.quant_spec` / `data.quant_spec_advisory` 作为诊断参考，不阻断流程，实际以 `s4.pulsar2_compile` / `s6.convert_axmodel` 能否通过 Pulsar2 编译为 Gate；仅当显式配置 `spec_mode = "strict"` 时才由规范错误阻断对应结构 Checkpoint。**项目已报告 ONNX checker 或 ORT 加载失败时，记录规范检查跳过原因。没有自定义 readiness 入口时，MCP 提供基于该报告的默认诊断。

Smoke 使用 Profile 声明的短训练配置，并记录初始化 checkpoint、训练完成标志、有限 loss 和可加载的 QAT checkpoint。结构复检从 smoke CheckResult 引用的 checkpoint 重导出，核对训练时记录的模型图与配置，并登记新 ONNX 及结构检查结果。

`export.precheck`、`s4.structure_recheck` 与 `s4.pulsar2_compile` 始终面向 `[model.contract]` 声明的静态推理/部署图（通常 `batch=1`）。若项目在 Smoke（或后续 S5 正式训练）启用 `batch > 1` 的动态 batch 真前向（`torch.export.export_for_training(..., dynamic_shapes=...)`），导出动态图时 `example` 输入的 batch 维最小须取 `2`（配合 `Dim("B", min=1, max=max_batch)`，避免 PyTorch 2.6 对 `batch=1` 静态特化触发 `ConstraintViolationError`），且产出的 `smoke` checkpoint 必须能 `strict=True` 加载回静态部署图完成 `s4.structure_recheck`。

Smoke Job 提交有限的 `data.loss`（兼容 `data.selected.loss`）、加载验证结果 `checkpoint_loadable: true`（兼容 `strict_reload: true`）及已登记的非空权重文件。复检使用 `{smoke_checkpoint}` 绑定该权重。试编译登记非空 AXModel 及其哈希。项目可用 `data.smoke_checkpoint` 和 `data.preflight_axmodel` 的 `path`、`sha256` 明确产物，只有一个候选文件时由 Adapter 解析。MCP 将经过校验的产物引用写入 CheckResult 的 `delivery_outputs`。

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s4.handoff_in` | blocker | true | S3Handoff / PTQ / quant config / checks |
| `s4.knowledge_entry` | info | false | 交接通过后自动登记入场知识 |
| `s4.deferred_findings` | info | false | 消费交接所绑定 S3 Attempt 的延迟 Finding，只输出候选和告警 |
| `s4.structure` | blocker | true | ONNX checker、ORT、BN=0、requant=0、QDQ 覆盖、输出契约 |
| `s4.readiness_onnx` | info | false | 缺失 QDQ、requant 来源、CAT、特殊算子、toolchain 诊断 |
| `s4.knowledge_route` | info | false | 汇总当前有效失败证据和 Finding 的诊断建议 |
| `s4.smoke` | blocker | true | 1 epoch / 小比例；退出码、loss finite、checkpoint |
| `s4.structure_recheck` | blocker | true | smoke 后重导出并复检，记录通过的 QuantONNX 产物引用及 SHA-256 |
| `s4.pulsar2_compile` | blocker | true | preflight 编译；axmodel hash；不交付 |

### 6.3 Gate

```text
s4.structure
s4.smoke
s4.structure_recheck
s4.pulsar2_compile
```

S4 不允许 force。结构/编译问题不能被训练吸收。

S4 延迟 Finding 视图读取 S3 Handoff 对应的历史 CheckResult，包含未进入 Gate 的诊断证据。使用当前交接链校验模型、Contract 和工具链证据，带显式绑定的 Finding 同时核对这些绑定。告警和候选单独保存。只有当前 S4 检查再次确认的问题可用于修复或回退，工具链问题交给 S3。

### 6.4 失败回流

| 失败 | 回流 |
|---|---|
| model_forward / network_structure | S2 |
| framework_runtime / toolchain / config（`pt2e_quantizer` 或 `runtime`） | S3 |
| export_pipeline / 其他 config | S4 |
| smoke 训练失败 | S4 查配置/脚本；必要时 S5 配置 |
| pulsar2 编译失败 | S4 config / S3 toolchain |

### 6.5 S4Handoff

包含：

```text
smoke checkpoint
structure / recheck / preflight compile
PTQResult 引用（check_id / warm_start / ptq_checkpoint）
quant config hash
checks
```

S5 从 S4Handoff 读取 PTQ 引用，决定 `warm_start` 和 init checkpoint。

## 7. S5 正式 QAT

### 7.1 Subflow

```text
s5.handoff_in
  -> checkpoint.run(s5.handoff_in)

s5.knowledge_route
  -> checkpoint.run(s5.knowledge_route)
  -> checkpoint.run(s5.train_advice)
  -> 内置建议核对初始化权重、冻结配置、完整训练划分和候选选优，参数取项目显式配置及适用知识

s5.formal_train
  -> qat_train(purpose=formal)
  -> checkpoint.run(s5.train_complete)

s5.select_best
  when check:s5.train_complete.status == pass
  -> checkpoint.run(s5.best_selection)（项目提供选择记录时）
  -> checkpoint.run(s5.best_checkpoint)
  -> qat_eval(mode=qat)
  -> checkpoint.run(s5.qat_eval)

s5.diagnose
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）
  -> checkpoint.run(s5.diagnose)（项目提供诊断入口时）
  -> 归因就绪后调用 qat_flow_diagnose 登记 S5Diagnosis / 候选 manual route

s5.handoff_out
  -> 生成 S5Handoff
```

### 7.2 Checkpoint

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s5.handoff_in` | blocker | true | S4Handoff / PTQ / contract / checks |
| `s5.knowledge_route` | info | false | 汇总当前有效失败证据、结构特征及 Finding 的知识路由；不进 Gate |
| `s5.train_advice` | info | false | 训练参数建议；显式配置优先 |
| `s5.train_complete` | blocker | true | Job 成功、epoch、loss finite、checkpoint |
| `s5.best_selection` | info | false | 记录项目确认的 best；可附候选与选择依据 |
| `s5.best_checkpoint` | blocker | true | 确认项目选出的 best 权重可加载并包含 QAT state；项目提供选择记录时可引用 selection_id |
| `s5.qat_eval` | blocker | true | 绑定 best 权重与正式训练所用的 S3 冻结量化配置；与 S2 基线同口径；掉点在容差 |
| `s5.error_profile` | info | false | 可选：隔离 FP32 参考模型，执行三段式误差分解（权重漂移 vs 伪量化残差 vs 导出差）、Host CPU/CUDA 拆分、局部 vs 传播误差分离、`raw/q001` outlier 与标量常量审计、`scale_floor` 命中与 `qparam_source` 审计、未受保护高 bit 边界审计及成本感知分组双向消融；不进 Gate |
| `s5.diagnose` | info | false | 失败时生成 S5Diagnosis；候选 manual route；不进 Gate |

正式训练沿用项目原有 FP32 训练的权重保存周期，可按 epoch 或固定步数保存。项目在训练结果中报告候选、用于选 best 的指标及优化方向。指标相等时选择 epoch 较小的候选，在同一 epoch 使用更早的全局步数。按步保存且只记录 step 时，按全局步数打破平局。

### 7.3 初始化

```text
warm_start=true  -> S3 PTQ checkpoint
warm_start=false -> S2 FP32 checkpoint
```

无论 PTQ verdict 是 `acceptable` 还是 `qat_required`，S5 正式 QAT 都必须执行；不存在跳过 S5 的路径。

正式训练和全量 QAT 评估的 `{quant_config}` 均指向当前交接链的 `s3.quant_config` 产物。项目可使用映射到同一文件的 `operations.inputs` 别名。QAT 评估同时绑定已确认的 `{best_checkpoint}`。

每轮正式 QAT 覆盖 S2 声明的完整训练划分。用于候选权重选优的指标与最终 QAT 复评使用完整验证划分。MCP 对照 S2 样本清单核对实际训练与验证的样本 ID，缺样、重复、错划分或评估协议不一致会阻断 S5 Gate。 [证据格式](06-mcp.md#数据集覆盖证据)

#### 7.3.1 训练配置

`training-config.yaml` 统一约定核心键。`seed` 是整数，`epochs` 和 `batch` 是正整数，`early_stop_patience` 是整数或 `null`。`optimizer` 取 `sgd` 或 `adamw`，`lr` 为正数，`weight_decay` 为非负数，`lr_scheduler` 为非空字符串。`augment`、`observer_frozen`、`dropout_frozen` 和 `qat_validate` 是布尔值；可选 `observer_freeze_epoch` 和 `observer_freeze_steps` 为正整数或 `null`，用于表达何时冻结 observer。`epochs` 是上限，项目可提前停止，已执行轮次仍按完整覆盖验收。

配置逐键按 `[profile.training_config]`、适用知识的 `suggested_parameters`、`training_defaults` 的顺序取值，记录来源及冲突。通用知识包只声明核心键，模型族和项目知识、Profile 可声明扩展键并原样透传。Profile 的核心键不合法时返回 `invalid_argument`。无效知识参数由 lint 提示，解析时可继续采用有效的低优先级值。S5 参数合并独立于返回摘要的 `top_k`，包括适用的零分入场条目。

`train.formal` 的 argv 可引用 `{training_config}`。MCP 采用当前 Attempt 内有效且已记录知识来源版本的 `s5.train_advice`，缺少这类结果时按相同规则即时解析，把配置写入 Job 目录的 `training_config.json`。`s5.train_complete` 登记配置文件、文件 SHA-256、参数来源、冲突和可用的建议 CheckResult ID。建议中的 `training_config_sha256` 是规范化配置对象的摘要，Job 和证据的 SHA-256 绑定实际文件字节。

`s5.train_advice` 和 Job 的 `training_config` 证据均保存 `knowledge_provenance`。它包含查询 ID、当时的知识包标识和版本、参与合并的各包版本，以及 Profile 覆盖前每个入选知识参数所对应的条目版本。同一条目只记一次，来源覆盖摘要 `top_k` 之外的贡献者。Job 提交后冻结该记录，即时解析时也会保存。已有记录继续按原样读取。

旧入口沿用原有训练配置，登记 `training_config_bound: false`。项目可回报 `training_config_actual` 供审计。训练配置建议不改变全量覆盖和最佳权重的验收规则。

核心训练配置使用 `batch` 键（`[profile.training_config]` 若误写 `batch_size` 仅作为扩展键透传，不会覆盖核心 `batch`）。当模型受显存或静态部署图约束时，项目侧可通过以下任一方式落实 `batch > 1`：
- **梯度累积**：保持静态 `micro_batch=1`（或较小 micro-batch）前向，累积多步梯度后执行 `optimizer.step()`；显存占用低、无需动态图导出。
- **动态 batch 真前向**：使用 `export_for_training(..., dynamic_shapes=...)`（`example batch >= 2` 与 `Dim("B", min=1, max=max_batch)`）执行真 batch 前向；吞吐与训练稳定性更佳，但显存随 batch 增大，且训练产出的 `best.pt` 仍须可 `strict=True` 加载回静态推理/部署图用于 `s5.qat_eval` 与 S6 最终导出。

无论采用哪种方式，项目训练脚本不得静默忽略 `batch` 配置而退化为单步 `batch=1` 更新，建议在 `training_config_actual` 中如实记录实际生效的 `batch`、`micro_batch`、`grad_accum_steps` 或 `dynamic_batch` 状态。

### 7.4 Gate

```text
s5.handoff_in
s5.train_complete
s5.best_checkpoint（确认训练候选中胜出的权重与已登记的 best.pt 内容一致）
s5.qat_eval
```

#### 7.4.1 S5 精度门槛与低轮次诊断

- `s5.train_advice` 与 `s5.train_complete` 在实际/配置 `epochs` 显著低于知识建议值（`selected < suggested` 且满足 `selected <= 5` 或 `selected * 4 <= suggested`）时，在 `data.training_diagnostics` 记录 `low_formal_epochs` 提示。
- `s5.qat_eval` 通过时，MCP 合并 `[profile.s7]` 与 `[profile.s5]` 的 `minimum_metrics`、`maximum_metrics`（`[profile.s5]` 优先），以及 `[profile.s5].max_drop_from_baseline`（统一数值或 per-metric 表），并与 `s2.baseline` 同指标对比写入 `data.baseline_comparison`（`fp32`、`qat`、`drop`）。
- 指标未达标或缺失时写入 `data.metric_warnings`、`data.diagnostic_hints`（含 `low_formal_epochs`、`observer_convergence_unverified`、`prepared_converted_gap`、`qdq_boundary_audit`）及 Finding（`s5_metric_drop` / `s5_qat_eval_failed`），提示先对比 Prepared 与 Converted 输出、核查 observer 收敛/冻结与 QDQ 边界，避免盲目增加 epoch。
- `[profile.s5].strict_metrics` 默认为 `false`（仅告警、不阻断 Gate）；显式设为 `true` 时，`s5.qat_eval` 置为 `fail` 并阻断 S5 Gate。

### 7.5 S5Handoff

包含：

```text
best_checkpoint（best.pt 的 CheckResult ID、路径、SHA-256）
best_selection（保存在 s5.best_checkpoint 的结果中）
init_checkpoint / init_source = ptq | fp32
QAT metrics
training config / sources
contract
lineage
checks
```

### 7.6 S5 失败：Agent 自查，不自动回退

S5 失败不自动跳到 S2/S3/S4，流程停在 S5。

Agent 自查顺序：

```text
qat_job_logs
qat_job_status
qat_checkpoint_results
qat_findings
s5.diagnose
```

`s5.diagnose` 生成 `S5Diagnosis`，记录：

```text
failure_checkpoint
failure_check_id
category = s2 | s3 | s4 | s5
suspected_cause
evidence_refs
knowledge_refs
knowledge_route_event_id
candidate_transitions
```

`S5Diagnosis` 保存当前失败 CheckResult 触发的知识引用。引用取自同一 Attempt 内以 `failure_check_id` 为来源的失败路由事件，并保留该事件 ID。没有对应事件时，知识引用为空。

判断：

```text
训练脚本 / 配置问题
  -> 修 workspace
  -> qat_flow_retry(S5)

数据 / 基线 / Contract / QatScope 问题
  -> qat_flow_route -> S2

PTQ / quant config / 图问题
  -> qat_flow_route -> S3

结构 / 导出配置问题
  -> qat_flow_route -> S4
```

跨阶段路由是 **manual transition**：

```text
manual: true
require_confirm: true
requires_diagnosis: true
diagnosis_category = s2 | s3 | s4
reason 必填
```

`t_s5_manual_to_s2` 只能接受 `diagnosis.category=s2`，其余同理。

S5 的 route/retry 必须记录诊断证据：

```text
job_id
checkpoint_id
log_tail
metric
suspected_cause
evidence_refs
```

Agent 不能自签；`qat_flow_route` 需要人类确认。

## 8. S6 导出、终检与最终转换

### 8.1 Subflow

```text
s6.handoff_in
  -> checkpoint.run(s6.handoff_in)

s6.knowledge_entry
  -> S5Handoff 通过后自动登记最终导出、终检与编译的入场建议

s6.final_export
  -> qat_export(purpose=final, wait=false)
  -> checkpoint.run(s6.final_export)

s6.output_contract
  -> checkpoint.run(s6.output_contract)

s6.convert_metrics
  -> qat_eval(mode=convert)
  -> checkpoint.run(s6.convert_metrics)

s6.structure
  -> checkpoint.run(s6.structure)

s6.pulsar2_config
  -> qat_export(purpose=pulsar2_config)
  -> checkpoint.run(s6.pulsar2_config)

s6.convert_axmodel
  -> qat_convert(runner=axnn, purpose=convert, config=s6.pulsar2_config)
  -> checkpoint.run(s6.convert_axmodel)

s6.knowledge_route
  when S6 业务检查失败或产生 Finding
  -> 自动路由并关联源 CheckResult
  -> 可显式运行 checkpoint.run(s6.knowledge_route) 汇总原始路由事件
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）

s6.handoff_out
  -> 生成 S6Handoff
```

### 8.2 Checkpoint

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s6.handoff_in` | blocker | true | S5Handoff / best / checks |
| `s6.knowledge_entry` | info | false | 交接通过后自动登记入场建议 |
| `s6.knowledge_route` | info | false | 汇总当前有效失败证据及 Finding 的原始知识路由 |
| `s6.final_export` | blocker | true | 从 best 导出 `_slim.onnx`；hash |
| `s6.output_contract` | blocker | true | 输出数量/顺序/名称/dtype；无训练分支 |
| `s6.convert_metrics` | blocker | true | convert 模式评估；与 QAT/FP32 对比 |
| `s6.structure` | blocker | true | 最终 ONNX 结构复检 |
| `s6.pulsar2_config` | blocker | true | 按当前 ONNX 生成配置；节点存在 |
| `s6.convert_axmodel` | blocker | true | 最终 AXModel 转换；退出码 0；AXModel hash；无未支持算子 |

在登记 `s6.final_export` 或 `s6.structure` 时，MCP 自动将当前最终 QuantONNX 的 `qdq_redundancy.dtype_counts` 与上游 S4（优先 `s4.structure_recheck`，回退 `s4.structure`）进行对比，并在 CheckResult 中写入结构化 `quant_domain_drift`（含 `drifted`、`s4_checkpoint`、`s4_check_id`、`s4_dtype_counts`、`s6_dtype_counts`、`delta`、`added_dtypes`、`removed_dtypes`、`relative_drift`）。当出现新增/消失 dtype 或相对漂移 `>= 5%` 时，以 advisory 方式向 `diagnostic_hints` 追加 `quant_domain_drift` 提示（不改变 Gate 通过状态）。

在登记 `s6.convert_axmodel` 时，转换 Job 必须把非空的最终 `.axmodel` 列入 `artifacts`。只有一个 AXModel 时由 Adapter 识别，有多个时通过 `data.axmodel.path` 指明最终产物。项目可提供 `data.axmodel.sha256` 或 `data.axmodel_sha256`，MCP 在登记时计算并核对。缺失、空文件或哈希不符阻断该检查点。校验通过的引用写入 CheckResult 的 `delivery_outputs.axmodel`。

### 8.3 Gate

```text
s6.final_export
s6.output_contract
s6.convert_metrics
s6.structure
s6.pulsar2_config
s6.convert_axmodel
```

### 8.4 失败回流

| 失败 | 回流 |
|---|---|
| 输出契约 / 导出 wrapper | S4（export_pipeline），再 S6 |
| convert 掉点 | S4 结构 / S3 对齐 / S2 基线 |
| 结构终检 | S4 |
| Pulsar2 配置 | S6 重生成；PT2E 量化配置或 toolchain 回 S3 |
| 最终 AXModel 转换 | S6 重试；toolchain 回 S3；结构回 S4 |

最终 QuantONNX 出现 AXERA_QUANT_SPEC 违规时，MCP 为 `s6_quant_spec_verify_failed` 补充默认 `export_pipeline` scope，供 Agent 选择回到 S4 的候选。项目登记的显式 scope 优先。

S6 的默认 scope 可由诊断改写；改写必须记录：

```text
scope_reclassified_from
repair_target_reclassified_from
diagnosis_id
```

### 8.5 S6Handoff

包含：

```text
final _slim.onnx
Pulsar2 config path / sha256
final AXModel path / sha256 / compiler
convert report
output contract / structure / checks
```

S6Handoff 的 `axmodel` 与 `delivery.artifacts.axmodel` 指向同一个已登记的最终产物。S7 通过 `s7.handoff_in` 取得该引用，板端或仿真评测绑定其 SHA-256。

## 9. S7 评测与报告

### 9.1 Subflow

```text
s7.handoff_in
  -> checkpoint.run(s7.handoff_in)

s7.knowledge_route
  -> checkpoint.run(s7.knowledge_route)

s7.select_eval_mode
  -> auto / board / simulation -> resolved_mode

s7.board_measure
  when resolved_mode=board
  -> qat_checkpoint_record(s7.board_result)

s7.sim_measure
  when resolved_mode=simulation
  -> qat_convert(runner=axnn, purpose=simulate, axmodel=S6Handoff.axmodel)
  -> checkpoint.run(s7.sim_result)

s7.diagnose
  -> Agent analyze_failure（失败知识路由无具体证据匹配时）
  -> checkpoint.run(s7.diagnose)（项目提供诊断入口时）
  -> 归因就绪后调用 qat_flow_diagnose 登记 S7Diagnosis / 候选 manual route

s7.final_report
  when Gate pass
  -> 生成 S7Report

s7.core_delivery
  when S1–S6 pass 且 S7 未完成/blocked
  -> 生成 CoreDeliveryReport
```

### 9.2 Checkpoint

| Checkpoint | severity | blocking | 规则 |
|---|---|---|---|
| `s7.handoff_in` | blocker | true | S6Handoff / final ONNX / AXModel / checks |
| `s7.knowledge_route` | info | false | 汇总 S7 失败证据、后端漂移及 Finding 的知识路由；不进 Gate |
| `s7.select_eval_mode` | info | false | 按配置与设备可用性解析 `requested_mode -> resolved_mode`（`board` / `simulation`）；不进 Gate |
| `s7.board_result` | external | true（board） | 板端精度/性能；绑定 S6 AXModel hash；自动对比 S2 FP32 / S5 QAT / S6 convert |
| `s7.sim_result` | job/command | true（simulation） | 仿真精度/性能；AXModel hash 绑定；自动对比 S2 FP32 / S5 QAT / S6 convert |
| `s7.diagnose` | info | false | 失败时诊断；生成 S7Diagnosis / 候选 manual route；不进 Gate |

### 9.3 Gate

板端和仿真精度均使用 S2 声明的完整验证划分。S7 校验实际样本清单、协议、指标阈值和已登记 AXModel 绑定。调试子集可用于诊断。

```text
s7.handoff_in
s7.board_result（resolved_mode=board）
s7.sim_result（resolved_mode=simulation）
```

### 9.4 状态

Flow / Delivery 状态：

```text
in_progress
core_delivered
sim_verified
board_verified
```

S7Report 的 `final_status` 只允许：

```text
sim_verified
board_verified
```

S1–S6 完成但 S7 未完成/blocked 时：

```text
flow.delivery_status = core_delivered
S7Report 不生成
生成 CoreDeliveryReport
```

### 9.5 S7Report

包含：

```text
requested_mode / resolved_mode / authoritative_source
axmodel（来自 S6Handoff）
evaluation report
fp32 / qat / evaluation metrics
comparisons
lineage
warnings
```

S7Report 在 `fp32_reference`、`qat_reference` 和 `convert_reference` 中分别记录原生 `s2.baseline`、`s5.qat_eval` 与 `s6.convert_metrics` 的指标、协议、源 CheckResult ID 和证据引用。评估各方使用同一个非空 `protocol` 标识时，`comparisons`（`fp32` / `qat` / `convert`）对共同的有限数值指标计算「S7 减参考值」。协议缺失或不同时保留原始证据，并记录无法计算的原因。协议标识由项目定义，涵盖数据集划分、预处理、后处理和指标口径。

此外，登记 `s7.sim_result` 与 `s7.board_result` 时，MCP 自动计算 S7 相对 S6 QuantONNX（`s6.convert_metrics`）的 `convert_comparison`；当任意指标退化超过阈值（默认 `> 0.05`，按指标方向判定）时，写入 `metric_warnings`（`reason: s6_to_s7_backend_drift`）并以 advisory 方式向 `diagnostic_hints` 追加 `backend_lut_or_compiler_drift`，辅助区分后端 LUT/编译器漂移与上游 QAT 问题。

### 9.6 CoreDeliveryReport

当 S1–S6 完成但 S7 未完成/blocked：

```text
delivery_status = core_delivered
s7_status = not_run | blocked | failed
artifacts = best.pt / final _slim.onnx / Pulsar2 config / final AXModel
checks = S1–S6 GateVerdict 引用
warnings = 未做 S7 评测，不代表 sim_verified/board_verified
```

S6 Handoff 保留核心交付报告的原始版本。只读状态根据当前 S7 Attempt 更新报告视图与哈希。尚无阻塞或评测失败证据时为 `not_run`，评测模式不可用、Gate 推进受阻或已有评测证据失效时为 `blocked`，所选板端或仿真评测失败时为 `failed`。开始新 Attempt 后按新证据重新判断。

### 9.7 S7 失败：先诊断，再路由

S7 失败后不直接重跑，也不默认回 S4。先执行诊断：

```text
s7.diagnose
  -> 读取 S6Handoff.axmodel / board_result / sim_result
  -> 读取 S3 ptq_metrics / S6 convert_metrics / S5 qat_eval / S2 baseline
  -> 分类根因
  -> 生成 diagnosis report + 候选 transition
```

分类：

| 根因 | 候选目标 |
|---|---|
| PTQ / quant config / graph / toolchain / 量化精度异常 | **S3（默认）** |
| structure / export config | S4 |
| QAT training / checkpoint | S5 |
| final export / AXModel / Pulsar2 config / hash mismatch | S6 |
| evaluation protocol / board / simulation measurement | S7 |
| dataset / FP32 baseline / Contract / QatScope（诊断确认） | S2（例外） |

规则：

- S7 默认回 S3，因为 PTQ / quant config / 工具链都在 S3；
- 只有诊断明确证明是 dataset / FP32 baseline / Contract / QatScope 问题时，才允许 S2 例外；
- `s7_sim_performance_fail` / `s7_board_performance_fail` 默认 `scope=config`，但诊断后默认路由 S3，可例外改写为 S2/S4/S5/S6；
- AXModel 缺失 / hash mismatch / 转换配置问题 -> S6；S7 不重新转换；
- `S7Diagnosis` 写成 `Artifact(kind=report)`，通过 `qat://reports/{workspace_id}/s7-diagnosis` 读取；
- `qat_flow_status.allowed_actions` 返回候选：

```json
{
  "tool": "qat_flow_route",
  "kind": "diagnostic",
  "args_hint": {
    "transition_id": "t_s7_manual_to_s3",
    "diagnosis_id": "s7d_...",
    "reason": "..."
  },
  "requires_confirm": true
}
```

所有 S7 路由：

```text
manual: true
require_confirm: true
reason / diagnosis_id 必填
```

## 10. 跨阶段转移

交接链中的首个失效 Handoff 决定证据重建的目标阶段。`t_any_handoff_invalidated_to_s1` 到 `t_any_handoff_invalidated_to_s7` 对应各个生产阶段。回退保留目标阶段之前通过验证的 Handoff。

```yaml
transitions:
  - { id: t_s1_s2, from: s1_env_setup, on: gate_passed, to: s2_baseline_validation }
  - { id: t_s2_s3, from: s2_baseline_validation, on: gate_passed, to: s3_prepare_ptq }
  - { id: t_s3_s4, from: s3_prepare_ptq, on: gate_passed, to: s4_structure_smoke }
  - { id: t_s4_s5, from: s4_structure_smoke, on: gate_passed, to: s5_qat }
  - { id: t_s5_s6, from: s5_qat, on: gate_passed, to: s6_export_final }
  - { id: t_s6_s7, from: s6_export_final, on: gate_passed, to: s7_evaluate }

  - id: t_s1_probe_unavailable
    from: "*"
    on: handoff_probe_unavailable
    to: s1_env_setup
    require_confirm: true

  # 环境不可用：指纹未变，回 S1 重新探测/修复
  - id: t_any_env_to_s1
    from: "*"
    on: checkpoint_failed
    when: >-
      findings.has(code='s2_env_unavailable') or
      findings.has(code='s3_env_unavailable') or
      findings.has(code='s4_env_unavailable') or
      findings.has(code='s5_env_unavailable') or
      findings.has(code='s6_env_unavailable') or
      findings.has(code='s7_env_unavailable')
    to: s1_env_setup
    reason: 环境本身不可用；env_fingerprint 未变
    priority: 300

  # 环境指纹/入口失效：回 S1 重建 handoff 链
  - id: t_any_handoff_invalidated_to_s1
    from: "*"
    on: handoff_invalidated
    when: "event.handoff_stage == 's1_env_setup' or event.cause == 'env_fingerprint_changed'"
    to: s1_env_setup
    reason: S1Handoff 失效（环境指纹变化或入口 scaffold）
    priority: 300

  - id: t_s3_semantic_to_s2
    from: s3_prepare_ptq
    on: checkpoint_failed
    when: "findings.any(scope='model_forward') or findings.any(scope='network_structure')"
    to: s2_baseline_validation
    require_confirm: true

  - id: t_s4_semantic_to_s2
    from: s4_structure_smoke
    on: checkpoint_failed
    when: "findings.any(scope='model_forward') or findings.any(scope='network_structure')"
    to: s2_baseline_validation
    require_confirm: true

  - id: t_s4_runtime_to_s3
    from: s4_structure_smoke
    on: checkpoint_failed
    when: "findings.any(scope='framework_runtime') or findings.any(scope='config', config_scope=['pt2e_quantizer','runtime'])"
    to: s3_prepare_ptq

  - id: t_s4_export_to_s4
    from: s4_structure_smoke
    on: checkpoint_failed
    when: "findings.any(scope='export_pipeline') or findings.any(scope='config', exclude_config_scopes=['pt2e_quantizer','runtime'])"
    to: s4_structure_smoke

  # S5：Agent 自查后手动路由
  - id: t_s5_manual_to_s2
    from: s5_qat
    on: manual
    manual: true
    to: s2_baseline_validation
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s2

  - id: t_s5_manual_to_s3
    from: s5_qat
    on: manual
    manual: true
    to: s3_prepare_ptq
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s3

  - id: t_s5_manual_to_s4
    from: s5_qat
    on: manual
    manual: true
    to: s4_structure_smoke
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s4

  - id: t_s6_to_s4
    from: s6_export_final
    on: gate_failed
    when: "findings.any(scope='export_pipeline') or findings.any(scope='config')"
    to: s4_structure_smoke

  - id: t_s6_checkpoint_to_s4
    from: s6_export_final
    on: checkpoint_failed
    when: "findings.any(scope='export_pipeline') or findings.any(scope='config')"
    to: s4_structure_smoke

  - id: t_s6_to_s3
    from: s6_export_final
    on: checkpoint_failed
    when: "findings.any(scope='framework_runtime')"
    to: s3_prepare_ptq

  - id: t_s6_semantic_to_s2
    from: s6_export_final
    on: checkpoint_failed
    when: "findings.any(scope='model_forward') or findings.any(scope='network_structure')"
    to: s2_baseline_validation
    require_confirm: true

  # S7：诊断后手动路由
  # 例外：仅诊断确认 dataset / baseline / contract / QatScope 时使用
  - id: t_s7_manual_to_s2
    from: s7_evaluate
    on: manual
    manual: true
    to: s2_baseline_validation
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s2

  # 默认：PTQ / quant config / graph / toolchain
  - id: t_s7_manual_to_s3
    from: s7_evaluate
    on: manual
    manual: true
    to: s3_prepare_ptq
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s3

  - id: t_s7_manual_to_s4
    from: s7_evaluate
    on: manual
    manual: true
    to: s4_structure_smoke
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s4

  - id: t_s7_manual_to_s5
    from: s7_evaluate
    on: manual
    manual: true
    to: s5_qat
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s5

  - id: t_s7_manual_to_s6
    from: s7_evaluate
    on: manual
    manual: true
    to: s6_export_final
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s6

  - id: t_s7_manual_to_s7
    from: s7_evaluate
    on: manual
    manual: true
    to: s7_evaluate
    require_confirm: true
    requires_diagnosis: true
    diagnosis_category: s7
```

说明：

- `manual: true` 的 transition 不参与自动求值，只由 `qat_flow_route` 按 `transition_id` 调用；
- S5/S7 失败默认停在当前阶段；
- Agent 只生成诊断和候选，不完成 human confirm；
- S5 的 QatScope 掉点作为诊断线索，确认根因后走 `t_s5_manual_to_s2`。
- stdio 由 Agent 显式调用 `qat_flow_route`。Finding、Gate 或 Handoff 触发条件用于校验候选路径。服务端登记决定，创建目标阶段 Attempt，并保留目标阶段之前仍有效的交接链。

## 11. 失效与重入

| 变化 | 影响 |
|---|---|
| workspace_digest | S1 之后全部 stale |
| env_fingerprint | S1 checks 失效 |
| model_spec_hash / checkpoint | S2 及下游失效 |
| contract revision | S2 基线 / Handoff 失效 |
| QatScope | S3–S7 失效 |
| quant config | S3 PTQ / S4–S7 失效 |
| toolchain | S3–S7 失效 |
| dataset | S2 baseline 及下游失效 |
| patch | 按 scope 失效 |

stdio 在 S1 环境和转换工具链检查中分别记录 QAT、AXNN 环境指纹。指纹包含所用 Python、ABI、安装包版本和执行设备相关信息。S2 验收绑定 `[model.contract]` 的摘要。后续验收校验已登记的指纹和合同摘要。Handoff 失效时，MCP 发布返回首个失效 Handoff 生产阶段的候选，Agent 显式调用现有回退工具。候选和回退记录保留失效原因与 Handoff ID。

任务失败时，Adapter 对日志尾部的最终异常分类。环境指纹仍有效时，AXERA 环境清单中明确缺失的顶层依赖，以及明确的共享库、版本、ABI 和 CUDA 初始化错误记录为对应阶段的 `sN_env_unavailable` Finding。普通导入错误保留在当前阶段，供 Agent 结合 Job 日志诊断。环境指纹变化时，使用 S1 Handoff 失效路径。

QAT 环境指纹只在 `project.env_keys` 将 `CUDA_VISIBLE_DEVICES` 传给 Job 时绑定它的值。S1 的 CUDA 验证使用 Job 的环境变量白名单。旧指纹若曾包含 Job 未继承的 GPU 可见性值，需要在 S1 重新验收一次。

Python 身份或 GPU 驱动探测暂时无结果时，MCP 报告可重试的 `input_fingerprint_unavailable`。Gate 暂停推进并保留当前 Attempt、交接记录和交付状态。探测恢复后，重查状态即可在原 Attempt 复核。若探测持续失败，操作员可签署 `t_s1_probe_unavailable` 的预览，回 S1 修复环境。签署后执行前仍需确认探测不可用。若已确认解释器路径缺失，则按 `input_fingerprint_missing` 使 S1 Handoff 失效，走现有的 S1 回退路径。

旧证据继续使用原来的校验契约。重新运行对应 Checkpoint 后写入新指纹。若原生 FP32 基线因环境或 Contract 变化而失效，最新补丁能直接恢复原生源码时可以签名回滚后重新建立基线，也可关闭工作区启动新一轮。

## 12. 相关文档

- [04-ptq.md](04-ptq.md)
- [05-domain.md](05-domain.md)
- [06-mcp.md](06-mcp.md)
- [07-verification.md](07-verification.md)
- [08-roadmap.md](08-roadmap.md)
