# Relu

规则定位：`quant-only / 分支局部融合尾`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 对称量化时，Relu 前后都必须具有完整 Q/DQ，输出 `zero_point = 0`，不形成融合尾。
- 非对称独立形式用于 graph input 或被动传递子图之后，Relu 前后都具有完整 Q/DQ，输出 `zero_point = 0`。
- 非对称融合尾形式中，已定义非被动量化计算 X 与 Relu 之间不插入 Q/DQ，Relu 输出连接完整 Q/DQ，输出 `zero_point = 0`。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。

## 与 Pattern 的关系

- 融合只拥有选中的 Relu 分支；X 的其他消费者分别遵循各自规则。
