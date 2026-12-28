# Sub

规则定位：`量化或原生模式`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 浮点数据模式为 quant-only：两个数据输入和输出都必须具有完整 Q/DQ。
- 两个输入与输出的整数量化类型、`scale` 和 `zero_point` 相互独立。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。
- FP32 initializer 数据操作数必须经过完整 Q/DQ；整数 initializer 表示量化数据时必须经过 DQ。
- shape 或 index 算术允许使用无 Q/DQ 的原生整数模式。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。

## 与 Pattern 的关系

- 算子可以作为非对称 Relu 或静态 Clip 的分支局部融合主算子；融合尾之前不插入 Q/DQ。
- 算子位于 SiLU、GLU 等更大 Pattern 内部时，由最大 Pattern 接管。
