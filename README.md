# tiny_GPT

一个极简的 GPT 模型实现，专为从零学习大语言模型（LLM）核心原理而设计。

整个项目仅依赖 PyTorch，通过不到 100 行的核心代码，完整跑通了从数据预处理、模型构建、训练到自回归生成的全流程。

**初学者可以在几个小时内通过本项目搞懂大模型最基本的原理。** 阅读代码时，只要哪里不懂，直接复制对应代码段去问 AI，配合本 README 的架构说明，可以快速建立对 Transformer 的完整认知。

> **️ 教学定位说明**
> 本项目为教学用途，刻意省略了 Batch 维度、多头注意力（Multi-Head）、KV Cache 等工程优化，专注于展示 GPT 的核心数学原理与数据流。

##  核心特性

- **字符级 Tokenizer**：直观展示文本到 Token ID 的映射过程。
- **手写单头自注意力机制**：从零实现 Q/K/V 投影、缩放点积与因果掩码（Causal Mask）。
- **现代 Transformer 架构**：采用 Pre-Norm 结构，包含 LayerNorm 与残差连接（Residual Connection）。
- **自回归生成**：支持多项式采样解码，展示大模型逐字生成的原理。

## ️ 模型架构

模型采用了标准的 Decoder-only 架构，数据流如下：

1. **Embedding**：词嵌入（Token Embedding） + 可学习的位置编码（Positional Embedding）
2. **Attention 子层**：`x = x + Attention(LayerNorm(x))`
3. **FFN 子层**：`x = x + FFN(LayerNorm(x))`
4. **LM Head**：线性层映射回词表大小，输出预测 logits

##  快速开始

### 环境依赖

- Python 3.8+
- PyTorch 2.0+

### 运行训练与生成

直接运行主脚本即可开始训练并生成文本：

```bash
python minigpt.py
