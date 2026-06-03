# 如果图像也能切成 token：把 ViT 如何适配视觉任务讲清楚
> 深度学习经典网络系列 16  

Transformer 原本是为序列任务建立的。它的输入是一串 token，主干通过 self-attention 建模 token 之间的关系。

图像却不是天然 token 序列。它是二维网格信号，形状通常是：

```text
[C, H, W]
```

ViT 要解决的核心问题，不是“把 Transformer 生搬硬套到图像上”，而是重新设计视觉任务的输入输出接口：怎样把二维图像变成 Transformer 能处理的 token 序列，怎样再把 token 输出变回视觉任务需要的预测。

![ViT 结构图](./images/vit_architecture.svg)

---

## 一、从 Transformer 到 ViT：视觉任务要先解决输入适配

Transformer 接收的是序列：

```text
token1, token2, token3, ...
```

每个 token 都有一个向量表示。Self-attention 在这些 token 之间计算关系。

图像输入则是像素网格：

```text
image: [B, C, H, W]
```

如果直接把每个像素当成 token，`224 x 224` 的图像就有 50176 个 token，自注意力矩阵会变成 `50176 x 50176`，计算和显存都无法接受。

ViT 的关键选择是：不把像素当 token，而是把固定大小的图像块，也就是 patch，当作 token。

比如输入图像是 `224 x 224`，patch 大小是 `16 x 16`，那么 patch 数量是：

$$
N=\frac{224}{16}\times\frac{224}{16}=14\times14=196
$$

这样，图像就从二维像素网格变成了长度为 196 的 patch 序列。

---

## 二、Patch Embedding：图像如何变成 token

每个 patch 的原始形状是：

```text
[C, P, P]
```

如果把它拉平，就是一个长度为：

$$
C\times P\times P
$$

的向量。ViT 再用一个线性层把它投影到 Transformer 的隐藏维度 $d_{model}$：

$$
z_i = x_i W_E + b_E
$$

其中 $x_i$ 是第 $i$ 个 patch 拉平后的向量，$z_i$ 是 patch embedding。

实际代码里，patchify + linear projection 常常可以用一个卷积实现：

```python
self.patch_embed = nn.Conv2d(
    in_channels=3,
    out_channels=d_model,
    kernel_size=patch_size,
    stride=patch_size,
)
```

这层卷积的含义很特别：

- `kernel_size=patch_size`：每次看一个 patch；
- `stride=patch_size`：patch 之间不重叠；
- `out_channels=d_model`：把每个 patch 映射成一个 token 向量。

数据流是：

```text
image: [B, 3, H, W]
-> conv patch embedding
-> [B, d_model, H/P, W/P]
-> flatten spatial dimensions
-> [B, N, d_model]
```

代码：

```python
patches = self.patch_embed(images)          # [B, D, H/P, W/P]
tokens = patches.flatten(2).transpose(1, 2) # [B, N, D]
```

到这里，图像才真正变成 Transformer 可以处理的 token 序列。

---

## 三、位置编码：图像被序列化后，空间位置不能丢

Patch token 序列本身只是一串向量。如果不加入位置信息，Transformer 不知道某个 patch 原来在左上角、右下角，还是图像中心。

因此 ViT 会加入 position embedding：

$$
Z_0=[z_{cls};z_1;z_2;\dots;z_N]+E_{pos}
$$

这里有两个东西：

- `CLS token`：一个可学习的全局 token，用于分类任务汇集整图信息；
- `position embedding`：每个 patch 位置对应的可学习位置向量。

数据流是：

```text
patch tokens: [B, N, D]
-> prepend CLS token: [B, N+1, D]
-> add position embeddings: [B, N+1, D]
-> Transformer encoder
```

代码：

```python
cls = self.cls_token.expand(tokens.size(0), -1, -1)
tokens = torch.cat([cls, tokens], dim=1)
tokens = tokens + self.pos_embed
```

这一步解决的是视觉适配的第二个关键问题：图像虽然被拉成序列，但它原本的二维空间结构不能完全丢掉。

![CNN 与 ViT 对比图](./images/cnn_vs_vit_comparison.svg)

---

## 四、ViT 主干：Transformer Encoder 如何处理图像 token

ViT 使用的是 Transformer Encoder，而不是完整的 Encoder-Decoder。原因很简单：最初的 ViT 主要做图像分类，输入是一张图，输出是一个类别，不需要像翻译那样自回归生成目标序列。

Transformer Encoder block 的数据流和第 17 篇一致：

```text
patch tokens + position embeddings
-> multi-head self-attention
-> residual + layernorm
-> feed-forward network
-> residual + layernorm
```

在图像中，self-attention 的意义是：每个 patch 可以直接和其他 patch 建立关系。

比如一张鸟类图像中，鸟喙、翅膀、尾部可能分散在不同空间位置。CNN 需要通过多层卷积逐步扩大感受野，ViT 则让这些 patch 从第一层开始就有机会互相通信。

但这也带来一个代价。ViT 少了 CNN 的强局部归纳偏置。卷积天然假设邻近像素更相关、局部模式可以共享；ViT 则更多依赖数据来学出这些规律。这也是为什么 ViT 最初非常依赖大规模预训练。

---

## 五、输出适配：分类、检测、分割分别怎么接 Transformer

把图像送进 Transformer 只是前半步。视觉任务还要考虑输出形式。

### 1. 图像分类

分类任务只需要整图类别。ViT 最常见做法是读取 `CLS token` 的最终表示：

```text
final CLS token
-> linear head
-> class logits
```

公式上可以写成：

$$
\hat{y}=\text{softmax}(W h_{cls}+b)
$$

loss 仍然是标准分类交叉熵：

$$
\mathcal{L}_{cls}=-\log p_y
$$

### 2. 目标检测

检测任务需要输出多个目标的位置和类别。只靠一个 `CLS token` 不够，需要让 patch token 或专门的 object queries 参与预测。

典型思路是：

```text
image patch tokens
-> Transformer backbone
-> detection head / object queries
-> boxes + class logits
```

DETR 就是一个代表：它用 CNN 或 Transformer 提取图像特征，再用 Transformer decoder 和 object queries 输出一组目标预测。

### 3. 语义分割

分割任务需要像素级或区域级输出，因此不能只取 `CLS token`。模型需要把 patch token 重新还原为空间网格：

```text
patch tokens: [B, N, D]
-> reshape to [B, D, H/P, W/P]
-> upsample / decoder
-> pixel-level logits
```

这说明 Transformer 进入 CV 后，主干可以统一，但输出头必须按任务改造。分类读全局 token，检测输出目标集合，分割则要把 token 重新映射回二维空间。

---

## 六、最小 ViT 代码：输入输出如何适配

下面是一个简化版 ViT 分类模型：

```python
import torch
import torch.nn as nn


class MiniViT(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(
            3,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        num_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(images)          # [B, D, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)      # [B, N, D]

        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)        # [B, N+1, D]
        x = x + self.pos_embed

        x = self.encoder(x)
        logits = self.head(x[:, 0])
        return logits
```

训练闭环：

```python
model = MiniViT(num_classes=1000)
criterion = nn.CrossEntropyLoss()

logits = model(images)
loss = criterion(logits, labels)
```

这段代码把 ViT 的核心适配都串起来了：

- `Conv2d` 负责 patch embedding；
- `flatten + transpose` 负责把二维网格变成 token 序列；
- `cls_token` 负责整图分类聚合；
- `pos_embed` 负责补回空间位置；
- `TransformerEncoder` 负责 patch 之间的全局关系建模；
- `head(x[:, 0])` 负责把全局 token 转成类别 logits。

---

## 七、ViT 和 CNN 的差别：不是任务变了，而是主干偏置变了

CNN 的结构偏置很强：

- 局部连接；
- 权值共享；
- 平移等变；
- 多层堆叠逐步扩大感受野。

这些偏置非常适合中小规模视觉数据，也让 CNN 在很长时间里成为视觉主干。

ViT 的偏置更弱，但全局建模更直接：

- patch 之间可以通过 self-attention 全局交互；
- 主干结构和 NLP Transformer 更统一；
- 更容易和文本、多模态模型共享结构语言；
- 在大规模预训练条件下扩展性很强。

所以 ViT 不是证明 CNN 错了，而是证明视觉主干可以从另一套假设出发：先把图像 token 化，再用全局关系建模组织信息。

---

## 八、ViT 的局限和后续改造

ViT 的局限也来自它的设计。

第一，patch 粒度会影响细节保留。patch 太大，局部细节容易丢；patch 太小，token 数量上升，attention 成本快速增加。

第二，高分辨率图像的计算成本明显。Self-attention 的复杂度和 token 数量平方相关，而 token 数量又和图像面积相关。

第三，它缺少 CNN 的强局部先验，因此更依赖大规模数据、增强和预训练。

后续很多视觉 Transformer 都是在补这些问题：

- DeiT 通过蒸馏和训练策略降低数据依赖；
- Swin Transformer 用 window attention 降低高分辨率计算成本，并引入层级结构；
- 混合 CNN-Transformer 模型尝试同时利用局部卷积偏置和全局注意力。

这些改造都说明一件事：Transformer 可以进入视觉，但视觉任务仍然需要尊重图像自己的空间结构。

---

## 九、把 ViT 放回主线上看

Transformer 证明了 token 序列可以用 self-attention 建模。ViT 的关键贡献，是把图像也改写成 token 序列，让视觉任务接入 Transformer 主干。

从输入看，ViT 用 patch embedding 把 `[B,C,H,W]` 的图像变成 `[B,N,D]` 的 token 序列。

从主干看，ViT 复用 Transformer Encoder，让 patch 之间直接建立全局关系。

从输出看，分类任务读取 `CLS token`，检测和分割任务则需要把 token 输出进一步改造成目标集合或空间预测图。

所以 ViT 的意义不只是“图像也用了 Transformer”，而是它给出了一套视觉适配方法：只要输入输出接口设计得当，Transformer 主干就可以从语言扩展到视觉，并进一步走向多模态统一。
