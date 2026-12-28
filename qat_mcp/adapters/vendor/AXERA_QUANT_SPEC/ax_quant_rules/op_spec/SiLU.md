# SiLU

规则定位：`Pattern`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- SiLU 由 Sigmoid 和 Mul 子图表示，Pattern 输入和输出必须量化。
- Sigmoid 与 Mul 等 Pattern 内部节点之间不插入 Q/DQ。
- Pattern 内部节点不再应用独立算子规则，内部结果不得被 Pattern 外部消费。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
