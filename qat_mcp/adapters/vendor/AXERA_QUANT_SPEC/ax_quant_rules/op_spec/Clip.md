# Clip

规则定位：`quant-only / 分支局部融合尾`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- min 和 max 只允许省略或使用直接引用的 FP32 initializer；动态 min 或 max 不符合 ax quant spec。
- 静态边界值不限定为 ReLU6 等固定范围。
- 对称量化时，Clip 前后都必须具有完整 Q/DQ，不形成融合尾。
- 非对称量化允许独立形式或分支局部融合尾；融合主算子与 Clip 之间不插入 Q/DQ。
- 输出 `zero_point` 遵循输出量化方式：对称时为 0，非对称时位于存储类型范围内。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。

## 与 Pattern 的关系

- 融合只拥有选中的 Clip 分支；主算子的其他消费者分别遵循各自规则。
