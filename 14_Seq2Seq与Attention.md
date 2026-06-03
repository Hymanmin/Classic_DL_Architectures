# 序列到序列为什么会卡在固定向量上：把 Seq2Seq 与 Attention 的转折讲透
> 深度学习经典网络系列 14  
> 公众号发布版 v5

前面讲 RNN、LSTM 和 GRU 时，我们关心的是：一个序列进入模型以后，模型怎样沿着时间一步步更新状态。

但很多任务并不是“读入一个序列，给出一个分类结果”这么简单。机器翻译、摘要生成、对话回复、语音识别都更接近另一类问题：

> **输入是一段序列，输出也是另一段序列。**

这就是 Seq2Seq 要解决的基本问题。

Seq2Seq 先把“序列到序列”的任务统一成了 Encoder-Decoder 框架；Attention 则进一步解决了一个关键矛盾：解码器生成每个输出 token 时，不应该只依赖同一个固定摘要，而应该能够按需回看输入序列的不同位置。

![Seq2Seq 与 Attention 结构图](./images/seq2seq_attention_architecture.svg)

---

## 一、从 RNN 到 Seq2Seq：这里要解决的新问题是什么

前面两篇已经建立了序列建模的基本主线：RNN 让模型能沿时间读写序列，LSTM 和 GRU 让这个递推状态更稳定。到这里，模型已经具备两个基础能力：

- 用一个递推网络读完整段输入序列；
- 用一个递推网络按时间步生成输出序列。

Seq2Seq 的 Encoder-Decoder 架构，就是在这个基础上被正式组织起来的。它是在 RNN/LSTM/GRU 这类递推主干成熟之后，为了解决“输入一段序列，输出另一段序列”的任务而形成的结构。

2014 年前后，神经机器翻译中的两类代表性工作把这个框架系统化：Cho 等人的 **RNN Encoder-Decoder** 用编码器和解码器处理短语表示，Sutskever 等人的 **Sequence to Sequence Learning with Neural Networks** 用多层 LSTM 做端到端翻译。它们共同确立了一个非常清晰的结构分工：

- Encoder 负责读完整段输入序列；
- Decoder 负责在输入条件约束下逐步生成输出序列。

机器翻译是最典型的例子。输入是一段源语言序列：

$$
x=(x_1,\dots,x_N)
$$

输出是一段目标语言序列：

$$
y=(y_1,\dots,y_M)
$$

输入长度 $N$ 和输出长度 $M$ 通常不一样，输出还必须一步一步生成。模型学习的条件概率通常写成：

$$
p(y\mid x)=\prod_{t=1}^{M} p(y_t \mid y_{<t}, x)
$$

这句话翻译成人话就是：

> 在给定源序列 $x$，以及已经生成的目标前缀 $y_{<t}$ 之后，预测下一个目标 token $y_t$。

所以训练时的 loss 也自然落在目标端每一个时间步上：

$$
\mathcal{L} = - \sum_{t=1}^{M}\log p(y_t \mid y_{<t}, x)
$$

这和普通语言模型很像，都是预测下一个 token；但区别在于，Seq2Seq 的预测还要额外依赖另一条输入序列 $x$。也就是说，Seq2Seq 内部天然有两条链：源序列负责提供条件信息，目标序列负责逐步展开输出。

这也解释了 Encoder-Decoder 架构的合理性。输入端需要一个结构把源序列读成条件表示，输出端需要另一个结构在这个条件下自回归生成目标序列。RNN/LSTM/GRU 正好提供了“沿时间读”和“沿时间写”的能力，所以它们自然成为早期 Seq2Seq 的主干。

接下来真正的问题是：既然 Encoder-Decoder 可以用 RNN/LSTM/GRU 搭起来，为什么原始 Seq2Seq 仍然会在长序列上卡住？

---

## 二、没有 Attention 之前，Seq2Seq 是怎么做的

最经典的 Seq2Seq 使用 Encoder-Decoder 结构。

Encoder 负责读取输入序列。它可以是 RNN、LSTM 或 GRU。给定源序列：

```text
x1 -> x2 -> x3 -> ... -> xN
```

Encoder 沿时间步依次更新隐藏状态：

```text
h1 -> h2 -> h3 -> ... -> hN
```

最早的做法通常把最后一个隐藏状态 $h_N$ 当作整段输入的摘要，也就是 context vector。

Decoder 再根据这个摘要逐步生成目标序列：

```text
context -> y1 -> y2 -> y3 -> ... -> yM
```

如果用一条简化数据流表示，原始 Seq2Seq 大致是：

```text
source sequence
-> encoder
-> final hidden state as fixed context
-> decoder
-> target sequence
```

训练时通常会用 `teacher forcing`。这句话需要稍微展开一下。

Seq2Seq 的 Decoder 是自回归生成的。也就是说，生成第 $t$ 个目标 token 时，它需要知道前面已经生成了什么：

```text
<bos> -> y1 -> y2 -> ... -> y_{t-1} -> predict y_t
```

如果在训练初期直接把模型自己上一步预测的 token 喂回 Decoder，问题会很严重。因为模型一开始预测很不准，第 1 步错了，第 2 步拿到的输入就已经偏了；第 2 步再错，第 3 步会更偏。这样误差会沿着目标序列不断累积，模型很难稳定学会对齐关系和生成规律。

Teacher forcing 的做法是：训练第 $t$ 步时，不使用模型上一步自己猜出来的 token，而是使用真实目标序列里的前一个 token。比如真实翻译是：

```text
<bos> 委员会 最终 批准 了 该 提案 <eos>
```

训练时 Decoder 看到的输入会是：

```text
<bos> 委员会 最终 批准 了 该 提案
```

它要预测的目标则是右移一位后的序列：

```text
委员会 最终 批准 了 该 提案 <eos>
```

也就是说，模型在预测“批准”时，前面喂进去的是标准答案里的“委员会 最终”，而不是模型自己前两步可能生成出来的错误词。这样做的好处是，每个时间步都能在正确目标前缀下学习“下一步应该输出什么”，训练信号更干净，收敛也更稳定。

但 teacher forcing 也有代价。训练时 Decoder 总是看到真实前缀，推理时却只能看到自己已经生成的前缀，这会带来训练和推理不完全一致的问题，常被称为 exposure bias。实际系统里可以用 scheduled sampling、beam search 等方法缓解，但在理解经典 Seq2Seq 时，先掌握 teacher forcing 的基本作用就够了：**它让目标端逐步生成这个任务在训练时变得可控。**

这个框架的贡献很大。它第一次把翻译、摘要、对话这类“输入输出长度都可变”的任务，用一个统一神经网络结构描述了出来。

但它也很快暴露了一个瓶颈。

---

## 三、固定向量为什么会成为瓶颈

原始 Seq2Seq 的关键假设是：整段输入序列可以被压缩进一个固定长度向量里。

短句子时，这个假设还能工作。比如：

> “I love you.”

这类句子结构简单，信息量有限，一个最终隐藏状态大致能承载主要语义。

但句子一长，问题就明显了：

> “The committee, after months of debate and several revisions, finally approved the proposal.”

这句话里有主体、插入成分、时间过程和最终动作。生成中文“委员会”“最终”“批准”“提案”时，模型真正需要关注的英文位置并不相同。

如果 Decoder 只能反复读取同一个固定向量，就会出现两个问题。

第一，信息被过度压缩。源句越长，所有细节越难完整塞进一个固定长度状态里。

第二，对齐关系没有显式建模。生成不同目标词时，模型应该看源句不同位置，但固定向量不给它“回头查”的机会。

上一篇文章已经讲过，LSTM 和 GRU 通过门控机制缓解了长程依赖问题。它们确实比普通 RNN 更强，但这里的问题不只是“记忆单元够不够强”，而是结构上把所有信息都压到一个点，访问方式太单一。

所以 Seq2Seq 接下来真正需要的不是更大的隐藏层，而是一种新的访问机制：

> 生成当前词时，能不能动态查看输入序列的不同位置？

这就是 Attention 要解决的问题。

---

## 四、Attention 是什么：不是玄学关注，而是可微的信息检索

Attention 的核心思想很直接：

> **当前需要什么信息，就用当前状态去输入序列里做一次相关性查询，再按相关性把信息取回来。**

它通常包含四步。

第一步，准备一组可被查询的信息。  
在 Seq2Seq 中，这就是 Encoder 在每个源位置输出的隐藏状态：

$$
h_1,\dots,h_N
$$

第二步，用当前状态发起查询。  
解码第 $t$ 步时，Decoder 当前状态记为：

$$
s_t
$$

“发起查询”不是一个额外的离散操作，而是一次可学习的向量变换。最简单时，可以直接把 $s_t$ 当作 query：

$$
q_t = s_t
$$

更常见的写法是先用一个线性层把 Decoder 状态投影到查询空间：

$$
q_t = W_q s_t
$$

同时，Encoder 每个位置的隐藏状态也可以被投影成 key 和 value：

$$
k_i = W_k h_i,\qquad v_i = W_v h_i
$$

这样，“当前状态发起查询”的含义就很具体了：Decoder 用 $q_t$ 去和每个源位置的 $k_i$ 做匹配，得到当前这一步应该读取哪些源端信息。

第三步，计算相关性分数。  
模型会计算 $q_t$ 和每个 $k_i$ 的匹配程度：

$$
e_{t,i} = \text{score}(q_t, k_i)
$$

这里的 `score` 可以有不同写法，后面会讲。

第四步，用 softmax 把分数变成权重：

$$
\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_j \exp(e_{t,j})}
$$

最后，用这些权重对 value 做加权求和：

$$
c_t = \sum_{i=1}^{N}\alpha_{t,i} v_i
$$

这个 $c_t$ 就是当前解码步拿到的上下文向量。

如果用代码表示，query 的产生和打分大致是这样：

```python
query = self.q_proj(decoder_state)      # [B, H]
keys = self.k_proj(encoder_outputs)     # [B, N, H]
values = self.v_proj(encoder_outputs)   # [B, N, H]

scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)  # [B, N]
weights = torch.softmax(scores, dim=-1)                    # [B, N]
context = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
```

这里的 `query` 就是“当前状态发起查询”的具体实现。它不是去数据库里查一条记录，而是和所有 `keys` 计算相似度，再用相似度权重从 `values` 中聚合当前需要的信息。

注意，这里的上下文不再是“整句唯一固定摘要”，而是“为当前解码步动态生成的摘要”。生成“委员会”时，权重可能更多落在 `committee` 附近；生成“批准”时，权重可能更多落在 `approved` 附近。

所以 Attention 不是为了画一张好看的热力图，而是把“当前输出应该依赖输入的哪个部分”写成了模型内部的可学习计算。

---

## 五、用 Query、Key、Value 重新理解 Attention

后来的 Transformer 把 Attention 统一整理成了 `Query / Key / Value` 的语言。用这套语言回看 Seq2Seq，也非常清楚。

- `Query`：当前要查询什么；
- `Key`：被查询对象用什么来匹配；
- `Value`：真正被取回并加权聚合的信息。

在 Seq2Seq + Attention 中：

- `Query` 来自当前 Decoder 状态 $s_t$；
- `Key` 来自 Encoder 各位置隐藏状态 $h_i$；
- `Value` 通常也来自 Encoder 各位置隐藏状态 $h_i$。

也就是说，Decoder 在每个时间步都拿自己的当前状态去问：

> 我现在要生成下一个词，源句里哪些位置最有用？

Transformer 中常见的注意力公式是：

$$
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

这条公式最标准地出现在 Transformer 里，但它表达的思想和 Seq2Seq Attention 一脉相承：先用 `Q` 和 `K` 算相关性，再用权重聚合 `V`。

需要注意的是，早期 Seq2Seq Attention 不一定都写成这个标准公式。它可以用加性打分，也可以用点积打分。但无论打分函数怎么变，基本流程都是：

```text
query -> compare with keys -> softmax weights -> weighted sum of values
```

---

## 六、Attention 如何接入 Seq2Seq

把 Attention 放回 Seq2Seq，完整流程会变成下面这样：

```text
source sequence
-> encoder hidden states h1...hN

target prefix
-> decoder state st
-> attention over h1...hN
-> context vector ct
-> combine st and ct
-> next-token distribution
```

以前的 Seq2Seq 是：

```text
source -> single summary vector -> decoder
```

加入 Attention 以后变成：

```text
source -> full encoder history -> decoder queries source history each step
```

Decoder 生成第 $t$ 个目标 token 时，不再只依赖一个固定摘要，而是同时使用两类信息：

- $s_t$：当前目标端已经生成到哪里；
- $c_t$：当前这一步从源端动态取回了什么。

通常会把它们拼接或融合，再送入输出层：

$$
p(y_t \mid y_{<t}, x)=\text{softmax}(W[s_t;c_t]+b)
$$

这就把 Attention 和 Seq2Seq 的训练目标连起来了。loss 仍然是目标端逐时间步的交叉熵，但为了预测好每个目标 token，模型内部已经学会了在每一步动态读取源序列。

下面是一段极简 PyTorch 结构，用来对应这个过程：

```python
import torch
import torch.nn as nn


class DotAttention(nn.Module):
    def forward(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        return context, weights


class SimpleSeq2SeqAttention(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.encoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.decoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.attn = DotAttention()
        self.head = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_embed = self.embed(src)
        enc_out, h = self.encoder(src_embed)

        tgt_embed = self.embed(tgt)
        dec_out, _ = self.decoder(tgt_embed, h)

        contexts = []
        for t in range(dec_out.size(1)):
            context, _ = self.attn(dec_out[:, t, :], enc_out, enc_out)
            contexts.append(context)

        context = torch.stack(contexts, dim=1)
        logits = self.head(torch.cat([dec_out, context], dim=-1))
        return logits
```

最关键的是这一行：

```python
context, _ = self.attn(dec_out[:, t, :], enc_out, enc_out)
```

它表示：第 $t$ 个解码状态会对整段 Encoder 输出做一次查询，拿回当前最需要的源端上下文。

---

## 七、Seq2Seq Attention 的几种基础变体

Attention 不是只有一种写法。早期 Seq2Seq 中常见的基础变体，主要差在相关性分数 `score` 怎么算。

### 1. Additive Attention

Additive Attention 也常称为 Bahdanau Attention。它用一个小型前馈网络计算匹配分数：

$$
e_{t,i}=v^\top \tanh(W_s s_t + W_h h_i)
$$

它的优点是表达能力较强，即使 $s_t$ 和 $h_i$ 的表示空间不完全一致，也可以通过参数矩阵学习匹配方式。

### 2. Dot-Product Attention

Dot-Product Attention 直接用点积计算相关性：

$$
e_{t,i}=s_t^\top h_i
$$

它结构简单、计算快，但通常要求 query 和 key 的维度一致。

### 3. General Attention

General Attention 在点积中间加一个可学习矩阵：

$$
e_{t,i}=s_t^\top W h_i
$$

它比纯点积多了一层可学习变换，是 Luong Attention 中常见的一种写法。

### 4. Global Attention 与 Local Attention

Global Attention 会在每个解码步查看所有源位置。它更完整，但源序列很长时计算成本更高。

Local Attention 则只在某个局部窗口内计算注意力。它更省计算，也更符合很多翻译场景中的局部对齐规律，但如果依赖很远的位置，可能会漏掉信息。

这些变体的共同点没有变：每个解码步都根据当前状态，动态决定该从源序列哪里取信息。

---

## 八、这个 Attention 和 Transformer 的 Self-Attention 是不是同一个东西

严格说，它们不是完全同一个结构，但它们属于同一类思想。

Seq2Seq Attention 更接近后来的 **cross-attention**：Query 来自 Decoder，Key 和 Value 来自 Encoder。它解决的是“目标端生成时如何读取源端信息”。

Transformer 的 **self-attention** 则不同。Self-Attention 的 Query、Key、Value 都来自同一段序列。每个 token 都会和同一序列中的其他 token 计算关系，用来建模序列内部的依赖。

可以这样对比：

| 机制 | Query 来自哪里 | Key/Value 来自哪里 | 主要作用 |
| --- | --- | --- | --- |
| Seq2Seq Attention | 当前 decoder 状态 | encoder 全部隐藏状态 | 解码时动态访问源序列 |
| Transformer Self-Attention | 同一序列的 token 表示 | 同一序列的 token 表示 | 序列内部 token 两两建模 |
| Transformer Cross-Attention | decoder token 表示 | encoder token 表示 | 目标端读取源端信息 |

所以，Seq2Seq 里的 Attention 不是 Transformer Self-Attention 本身，但它是 Transformer 注意力机制的重要前身。

Transformer 真正激进的地方在于：它不再把 Attention 当成 RNN 主干旁边的辅助读取模块，而是直接把 Self-Attention 提升为序列建模主干。

---

## 九、视觉里的 CBAM 和其他注意力又是什么

注意力这个词后来被用到很多领域，不同模型里的 Attention 不一定是同一个具体模块，但它们共享一个大方向：

> **用可学习权重突出更重要的信息。**

你提到的应当是 **CBAM**，全称是 `Convolutional Block Attention Module`。它常用于 CNN 特征图，包含两个部分。

第一是 **Channel Attention**。它判断哪些通道更重要。CNN 的不同通道往往响应不同类型的视觉模式，比如边缘、纹理、部件或语义区域。通道注意力会给每个通道一个权重，让重要通道增强，不重要通道减弱。

第二是 **Spatial Attention**。它判断特征图上哪些空间位置更重要。比如目标区域、边界区域、关键局部区域应该获得更高权重。

CBAM 和 Seq2Seq/Transformer Attention 的共同点是“通过权重选择重要信息”；区别在于操作对象不同：

- Seq2Seq Attention 多在源端时间步之间分配权重；
- Transformer Attention 多在 token 之间建模关系；
- CBAM 多在 CNN 特征图的通道维度和空间维度上做重标定。

CBAM 的数据流可以简化成下面这样：

```text
input feature map X: [B, C, H, W]
-> channel attention Mc: [B, C, 1, 1]
-> channel-refined feature Xc = Mc * X
-> spatial attention Ms: [B, 1, H, W]
-> output feature Xs = Ms * Xc
```

也就是说，它先回答“哪些通道重要”，再回答“哪些空间位置重要”。前者是在 `C` 维度上做选择，后者是在 `H x W` 平面上做选择。

下面是一段简化版 PyTorch 代码，能看出 CBAM 的两个分支如何串起来：

```python
import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=(2, 3), keepdim=True)
        maxv = torch.amax(x, dim=(2, 3), keepdim=True)
        weight = self.sigmoid(self.mlp(avg) + self.mlp(maxv))
        return weight * x


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        maxv = torch.amax(x, dim=1, keepdim=True)
        weight = self.sigmoid(self.conv(torch.cat([avg, maxv], dim=1)))
        return weight * x


class CBAM(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x
```

这里的关键不是代码细节，而是两个权重张量的形状不同。`ChannelAttention` 生成的是 `[B, C, 1, 1]`，它对每个通道重新加权；`SpatialAttention` 生成的是 `[B, 1, H, W]`，它对每个空间位置重新加权。这和 Seq2Seq Attention 在时间步上分配权重、Transformer 在 token 之间分配权重，是同一种“选择重要信息”的思想，但落在了视觉特征图的不同维度上。

除了这些，还有一些常见注意力形式：

- **SE Attention**：典型通道注意力，用全局池化和门控权重重标定通道；
- **Non-local Attention**：在视觉特征图上建模远距离区域关系；
- **Multi-Head Attention**：把注意力拆成多个头，让不同头学习不同关系视角；
- **Window Attention**：只在局部窗口内做 self-attention，常见于 Swin Transformer，用来降低高分辨率图像上的计算成本；
- **Cross-Attention**：一个模态或序列查询另一个模态或序列，在图文模型、扩散模型、机器翻译中都很常见。

因此，Attention 不是一个单一固定结构，而是一类机制。理解它时，最重要的是先问清楚三件事：

- 权重是在哪些对象之间算的；
- 权重控制的是哪些信息；
- 加权后的结果服务于什么任务。

---

## 十、Seq2Seq + Attention 仍然有什么问题

Attention 解决了固定向量瓶颈，但它没有解决所有问题。

第一，Encoder 和 Decoder 的主干通常仍然是 RNN/LSTM/GRU。也就是说，序列内部状态仍然要沿时间步递推，训练和推理的并行性有限。

第二，Attention 虽然允许 Decoder 回看所有源位置，但 Decoder 自己生成目标序列时仍然是一格一格往前走。目标端的长期依赖仍然部分依赖递推状态。

第三，随着序列变长，逐步解码和逐步查询的成本仍然明显。模型已经能“回看历史”，但还没有摆脱“按时间链一步步推进”的整体框架。

所以 Seq2Seq + Attention 的历史意义不是它终结了序列建模问题，而是它把一个新判断确立了下来：

> **序列建模不一定只能靠隐藏状态递推，显式的信息访问同样重要。**

一旦这个判断成立，下一步问题就变得非常自然：

> 如果 Attention 已经能建模序列中不同位置的关系，能不能直接用 Attention 作为主干，拿掉循环结构？

这就是 Transformer 要回答的问题。

![Seq2Seq 与 Transformer 对比图](./images/seq2seq_vs_transformer_comparison.svg)

---

## 十一、把 Seq2Seq 与 Attention 放回主线上看

RNN 让模型能沿时间处理序列，LSTM 和 GRU 让状态更新更稳定，Seq2Seq 把“输入序列到输出序列”统一成 Encoder-Decoder 框架。

Attention 的关键转折在于，它不再要求 Decoder 只依赖一个固定摘要，而是让 Decoder 在每个生成步骤都能动态访问源序列。

这一步非常重要。它把序列建模从“把所有信息压进状态里”，推进到“按需访问整段历史”。

但在 Seq2Seq + Attention 中，循环主干仍然存在。Attention 只是增强了信息访问方式，还没有彻底改变序列计算框架。

下一篇 Transformer 会继续沿着这个问题往前走：

> **如果动态访问已经成立，序列建模是否还必须依赖循环？**
