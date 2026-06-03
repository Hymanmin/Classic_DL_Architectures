# 为什么 Transformer 不再需要循环：从自注意力重写序列建模
> 深度学习经典网络系列 15  

Seq2Seq + Attention 已经把一个关键判断讲清楚了：解码器不应该只依赖一个固定向量，而应该在生成每个目标 token 时动态访问源序列。

Transformer 继续向前走了一步。它保留了 Encoder-Decoder 的整体任务框架，但把 RNN、LSTM、GRU 这类循环主干完全拿掉，改用 self-attention 构建编码器和解码器的核心计算。

这不是简单地“把 RNN 换成 Attention”。它真正改变的是上下文构造方式：过去依赖时间递推把信息一步步传过去，现在让每个 token 直接和其他 token 建立关系。

![Transformer 结构图](./images/transformer_architecture.svg)

---

## 一、从 Seq2Seq + Attention 到 Transformer：这个转变为什么合理

Transformer 最初面对的仍然是机器翻译这类 Seq2Seq 任务。任务接口没有变：

$$
p(y\mid x)=\prod_{t=1}^{M}p(y_t\mid y_{<t},x)
$$

训练目标仍然是目标端自回归交叉熵：

$$
\mathcal{L}=-\sum_{t=1}^{M}\log p(y_t\mid y_{<t},x)
$$

也就是说，Transformer 没有改变“输入源序列、输出目标序列”这件事，也没有改变目标端逐步预测的训练目标。真正改变的是模型内部的信息路径。

在 RNN Encoder-Decoder 里，Encoder 逐步读入源序列，Decoder 逐步生成目标序列。Attention 加进来以后，Decoder 可以动态访问 Encoder 的所有隐藏状态，但 Encoder 和 Decoder 自己内部仍然是循环链。

这就留下两个问题。

第一，串行计算仍然存在。第 $t$ 个状态依赖第 $t-1$ 个状态，训练时难以像卷积或矩阵乘法那样充分并行。

第二，序列内部的远距离关系仍然要通过多步状态传递。即便有 Attention 帮 Decoder 读源端，源端内部 token 之间、目标端内部 token 之间的关系建模仍然受递推链影响。

Transformer 的逻辑是：既然 Attention 已经证明“按相关性动态读取信息”有效，那为什么还要让主干继续依赖循环？能不能让序列内部每个位置也直接通过注意力互相读取？

这就是 self-attention 成为主干的合理性。

---

## 二、Self-Attention 机制：每个 token 都向整段序列发起查询

Self-attention 的核心公式是：

$$
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

对一段输入序列表示：

$$
X\in \mathbb{R}^{B\times T\times d_{model}}
$$

Transformer 会通过三个线性层得到：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

其中：

- $Q$ 表示每个位置要查询什么；
- $K$ 表示每个位置能被什么方式匹配；
- $V$ 表示每个位置真正提供给下游聚合的信息。

因为 $Q,K,V$ 都来自同一个序列，所以叫 **self-attention**。

数据流可以写成：

```text
token embeddings X
-> linear projections: Q, K, V
-> scores = QK^T / sqrt(d_k)
-> softmax scores to attention weights
-> weighted sum over V
-> contextualized token representations
```

它的关键不是公式复杂，而是关系路径变了。RNN 中第 1 个 token 的信息要影响第 20 个 token，需要沿时间状态传递很多步；self-attention 中第 20 个 token 可以直接对第 1 个 token 分配权重。

简化代码如下：

```python
import math
import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, v)
```

这里的 `scores` 形状通常是 `[B, T, T]`。每一行表示一个 query token 对所有 key token 的关注权重。

---

## 三、Multi-Head Attention：为什么不只做一套注意力

单头 attention 只能在一个表示空间里计算关系。实际语言中，token 之间的关系有很多种：局部搭配、主谓一致、指代关系、长距离语义关联、源端和目标端的对齐关系，都不一定适合压进同一套权重里。

Multi-head attention 的做法是把表示拆成多个子空间，并行做多套 attention：

$$
\text{head}_i=\text{Attention}(XW_Q^i,XW_K^i,XW_V^i)
$$

然后拼接并投影：

$$
\text{MHA}(X)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O
$$

数据流是：

```text
X
-> project to Q/K/V
-> split into heads
-> attention per head
-> concatenate heads
-> output projection
```

对应代码：

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)

        context = context.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.out(context)
```

注意这里 `scores` 的形状变成 `[B, num_heads, T, T]`，每个 head 都有自己的一张关系矩阵。

---

## 四、Transformer Encoder：用 Self-Attention 构建源序列表示

Transformer 仍然有 Encoder。只是 Encoder 不再是 RNN/LSTM/GRU，而是一层层 Encoder block。

一个 Encoder block 的数据流是：

```text
source token embeddings + positional encoding
-> multi-head self-attention
-> residual + layernorm
-> feed-forward network
-> residual + layernorm
```

其中：

- self-attention 负责让源序列内部 token 互相读取；
- FFN 负责对每个 token 的表示做非线性加工；
- residual 负责保留原路径；
- LayerNorm 负责稳定特征尺度；
- positional encoding 负责补回顺序信息。

因为 self-attention 本身不带顺序。如果没有位置编码，`dog bites man` 和 `man bites dog` 的 token 集合很接近，但语义完全不同。

简化 Encoder block：

```python
class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), src_mask)
        x = x + self.ffn(self.norm2(x))
        return x
```

这是一种常见的 Pre-LN 写法。它和原始 Post-LN 位置略有不同，但结构含义一致：attention 负责跨位置混合，FFN 负责单位置加工，残差让深层堆叠更稳定。

---

## 五、Transformer Decoder：Masked Self-Attention + Cross-Attention

Decoder 要解决两个问题。

第一，它要看目标端已经生成的前缀，不能偷看未来 token。  
第二，它要读取 Encoder 输出的源端条件信息。

所以 Transformer Decoder block 通常包含三段：

```text
target embeddings + positional encoding
-> masked multi-head self-attention
-> residual + layernorm
-> cross-attention over encoder outputs
-> residual + layernorm
-> feed-forward network
-> residual + layernorm
```

### 1. Masked Self-Attention

训练时，目标序列可以整体并行输入 Decoder，但每个位置只能看到自己左侧的 token。于是需要 causal mask：

```text
y1 can see: y1
y2 can see: y1, y2
y3 can see: y1, y2, y3
...
```

如果没有 mask，模型训练时会直接看到未来答案，任务就被泄漏了。

### 2. Cross-Attention

Cross-attention 是 Seq2Seq Attention 在 Transformer 中的对应物：

- Query 来自 Decoder 当前表示；
- Key 和 Value 来自 Encoder 输出。

公式可以写成：

$$
\text{CrossAttn}(Y,H)=\text{softmax}\left(\frac{(YW_Q)(HW_K)^\top}{\sqrt{d_k}}\right)(HW_V)
$$

其中 $Y$ 是 Decoder 表示，$H$ 是 Encoder 输出。

简化 Decoder block：

```python
class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        y_norm = self.norm1(y)
        self_out, _ = self.self_attn(y_norm, y_norm, y_norm, attn_mask=causal_mask)
        y = y + self_out

        cross_out, _ = self.cross_attn(self.norm2(y), memory, memory)
        y = y + cross_out

        y = y + self.ffn(self.norm3(y))
        return y
```

这里的 `memory` 就是 Encoder 输出。Decoder 先通过 masked self-attention 建模目标前缀，再通过 cross-attention 读取源序列。

![Seq2Seq 与 Transformer 对比图](./images/seq2seq_vs_transformer_comparison.svg)

---

## 六、训练和推理时的输入一致性

Transformer 训练 Seq2Seq 时，通常仍然使用 teacher forcing。目标端输入是右移后的真实目标序列：

```text
decoder input:  <bos> y1 y2 ... y_{M-1}
prediction:      y1  y2 y3 ... y_M
```

但和 RNN Decoder 不同，Transformer 训练时可以把整段 `decoder input` 一次性送入 Decoder。causal mask 会保证第 $t$ 个位置只能看到 $y_{\le t}$，看不到未来 token。

训练数据流是：

```text
source tokens
-> encoder
-> encoder memory

shifted target tokens
-> masked decoder self-attention
-> cross-attention over encoder memory
-> logits for every target position
-> cross entropy loss
```

推理时没有真实目标前缀，只能自回归生成：

```text
<bos>
-> predict y1
<bos> y1
-> predict y2
<bos> y1 y2
-> predict y3
...
```

所以训练和推理在“每个位置只能依赖左侧目标 token”这一点上是一致的，靠 causal mask 保证；但训练时使用真实前缀，推理时使用模型自己生成的前缀，这一点仍然和经典 Seq2Seq 一样存在差异。

---

## 七、完整数据流和最小模型代码

完整 Transformer Seq2Seq 数据流可以概括为：

```text
source tokens
-> source embedding + position
-> encoder self-attention blocks
-> encoder memory

target tokens shifted right
-> target embedding + position
-> decoder masked self-attention
-> decoder cross-attention over encoder memory
-> decoder FFN blocks
-> vocabulary logits
-> target-side cross entropy
```

简化代码：

```python
class MiniTransformerSeq2Seq(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.src_embed = nn.Embedding(vocab_size, d_model)
        self.tgt_embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, 512, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_len = src.size(1)
        tgt_len = tgt_in.size(1)

        src_x = self.src_embed(src) + self.pos[:, :src_len]
        tgt_x = self.tgt_embed(tgt_in) + self.pos[:, :tgt_len]

        memory = self.encoder(src_x)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(tgt_in.device)
        out = self.decoder(tgt_x, memory, tgt_mask=causal_mask)
        return self.head(out)


model = MiniTransformerSeq2Seq(vocab_size=32000, d_model=512, num_heads=8, num_layers=6)
criterion = nn.CrossEntropyLoss()

logits = model(src_tokens, tgt_tokens[:, :-1])
loss = criterion(logits.reshape(-1, 32000), tgt_tokens[:, 1:].reshape(-1))
```

这段代码里，`tgt_tokens[:, :-1]` 是 Decoder 输入，`tgt_tokens[:, 1:]` 是预测目标。它对应的正是右移训练。

---

## 八、KV Cache：推理时为什么要缓存 Key 和 Value

训练时，Transformer 可以一次性处理完整目标序列；推理时却必须一个 token 一个 token 生成。

如果每生成一个新 token，都重新计算前面所有 token 的 $K,V$，会非常浪费。KV Cache 的做法是：已经生成过的 token，它们在每一层 self-attention 中对应的 Key 和 Value 缓存下来，下一步只计算新 token 的 $Q,K,V$，再让新 token 的 Query 去查询历史缓存。

推理数据流可以简化成：

```text
step t:
new token -> compute q_t, k_t, v_t
append k_t, v_t to cache
q_t attends to cached K,V
predict next token
```

这样能显著减少重复计算，但会增加显存占用。因为每一层、每个 head、每个已生成 token 的 Key 和 Value 都要保存。

KV Cache 的规模大致随下面几个量线性增长：

```text
batch_size x num_layers x num_heads x sequence_length x head_dim x 2
```

最后的 `2` 对应 Key 和 Value 两份缓存。序列越长、层数越多、batch 越大，显存压力越明显。这也是长上下文模型推理时显存占用很高的重要原因之一。

---

## 九、Transformer 的优势和局限

结合架构看，Transformer 的优势非常清楚。

第一，它保留了 Encoder-Decoder 的任务分工。源端仍然编码，目标端仍然解码，Seq2Seq 任务接口没有被破坏。

第二，它用 self-attention 替代循环主干。源端内部、目标端内部的 token 可以直接建立关系，不必沿时间链逐步传递。

第三，它用 cross-attention 保留了 Seq2Seq 中“目标端读取源端”的核心能力，而且这种读取被放进了每一层 Decoder block。

第四，多头注意力让模型能并行学习不同关系视角，FFN、残差和 LayerNorm 则让主干可以稳定堆深。

第五，训练阶段的序列并行能力强，非常适合大规模数据和大模型训练。

它的局限也同样来自架构本身：

- self-attention 的注意力矩阵随序列长度平方增长；
- 推理仍然自回归，生成长文本时不能完全并行；
- KV Cache 能省计算，但会带来随上下文长度线性增长的显存占用；
- 没有位置编码时，模型本身不具备顺序感。

---

## 十、把 Transformer 放回主线上看

RNN 建立了时间状态，LSTM/GRU 让状态更新更可控，Seq2Seq + Attention 让 Decoder 能动态访问源序列。

Transformer 则完成了一次更彻底的重写：它保留 Encoder-Decoder 的整体任务框架，但把 RNN/LSTM/GRU 主干替换为 self-attention 和 cross-attention。上下文不再主要靠递推状态传递，而是通过注意力矩阵直接构造。

这就是 Transformer 的历史位置。它不是“Seq2Seq 上又加了一个模块”，而是把 Attention 从辅助读取机制提升成了主干网络本身。后面的 BERT、GPT、ViT 和多模态模型，几乎都建立在这个结构语言之上。
