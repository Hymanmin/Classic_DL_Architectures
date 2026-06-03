# 多分支卷积为什么成立：把 GoogLeNet 与 Inception 的设计逻辑讲清楚
> 深度学习经典网络系列 05  
> 公众号发布版 v4

VGG 把深层卷积网络整理成了非常规整的单路径结构，但它也把另一个问题暴露得很彻底：如果继续沿着“更深、更宽、更规整”的方式扩展，计算量和参数量会迅速上升。也就是说，VGG 解决了卷积网络怎样写得更统一的问题，却没有解决怎样写得更经济。

GoogLeNet 要回答的，正是这件事：

> **如果图像中的有效模式本来就有不同尺度，那么卷积网络是否一定要只走一条顺序堆叠的路径，还是可以在同一层级上并行处理多种尺度信息，同时把计算代价压下来？**

这就是 Inception 设计出现的背景。

![GoogLeNet / Inception 结构图](./images/googlenet_inception_architecture.svg)

---

## 一、任务定义：GoogLeNet 仍然服务于 ImageNet 分类

GoogLeNet 的主任务仍然是大规模单标签图像分类。它的接口与 AlexNet、VGG 一致：

- 输入通常是预处理后的自然图像，如 `224 x 224 x 3`；
- 输出是 `1000` 维类别分数；
- 每张图像对应一个类别标签；
- 训练目标仍然是单标签多分类。

因此，损失函数依然是交叉熵：

$$
\mathcal{L}_{cls} = -\log p_y
$$

或者写成更一般的形式：

$$
\mathcal{L}_{cls} = - \sum_{k=1}^{1000} t_k \log p_k
$$

不过，GoogLeNet 的关键并不在任务接口变化，而在于：**当任务接口不变时，卷积主干是否一定要按单一路径越堆越重。**

---

## 二、VGG 之后的核心瓶颈：表达能力上去了，计算代价也一起失控

VGG 已经说明，连续小卷积堆叠能够形成强大的深层表示。但这条路线继续推进时，会遇到两个非常现实的问题。

首先，单一路径堆叠的成本越来越高。随着层数和通道数上升，卷积操作会变得越来越重，尤其是在中高分辨率阶段，大量特征图上的密集卷积计算会迅速吞掉算力预算。

其次，不同尺度的信息并不一定适合用同一种局部窗口处理。图像中的边缘、纹理、小部件和较大语义区域，本来就处在不同尺度上。如果整个网络在同一层级只使用一种卷积感受野，它其实是在用一种固定尺度去处理本来更丰富的空间结构。

再进一步说，VGG 的单路径设计默认了一种很强的先验：这一层应该先做什么、下一层应该再做什么，几乎都沿着一条线推进。可真实图像中的信息组织未必这么单一。网络是否能在同一层级上并行提取多种尺度特征，再把它们整合起来，成为一个自然的问题。

所以 GoogLeNet 要解决的，不只是“把网络做轻一点”，而是：

> **怎样在保持甚至提升表达能力的同时，让网络在同一层级上处理不同尺度模式，并把额外计算控制住。**

---

## 三、Inception 的设计命题：把多尺度处理写进同一个模块

GoogLeNet 给出的答案，是 Inception 模块。它的思想并不复杂，但非常重要：在同一层级上并行放置多个分支，让网络同时看 `1 x 1`、`3 x 3`、`5 x 5` 卷积以及池化路径，然后再把这些分支的输出沿通道维拼接起来。

如果用结构草图表示，就是：

```text
input
-> branch1: 1x1 conv
-> branch2: 1x1 conv -> 3x3 conv
-> branch3: 1x1 conv -> 5x5 conv
-> branch4: 3x3 pool -> 1x1 conv
-> concatenate
```

这件事背后的判断是：图像中的有效模式并不只存在于一种尺度上，因此一个层级内部也不应该只保留一种卷积路径。

但是，如果直接把这么多分支并行堆上去，计算量会更大。于是 Inception 里的另一个关键设计也就自然出现了：**在较重的 `3 x 3` 和 `5 x 5` 卷积前，先用 `1 x 1` 卷积做通道压缩。**

这个 `1 x 1` 卷积的作用，不是为了单独提取某种空间结构，而是先在通道维上做一次线性投影，把后面昂贵卷积要处理的通道数降下来。也就是说，多分支并不是“无代价地更丰富”，它之所以成立，是因为 `1 x 1` 卷积把这件事的计算成本压到了可接受范围内。

---

## 四、网络结构与数据流：多分支不是装饰，而是主干的基本组织方式

GoogLeNet 的整体结构仍然是从前到后逐步提取高层语义，但它不再依赖单一路径堆叠。一个简化后的主干可以写成：

```text
Input
-> stem conv/pool
-> Inception block
-> Inception block
-> downsample
-> Inception block x N
-> global average pooling
-> linear classifier
```

这里有两个地方尤其重要。

第一，Inception 模块本身就承担了“在一个层级上并行处理不同尺度模式”的职责。`1 x 1` 分支更偏向通道重组与轻量局部映射，`3 x 3` 和 `5 x 5` 分支对应不同范围的空间感受野，池化分支则提供另一种局部不变性路径。

第二，GoogLeNet 在尾部采用了 global average pooling，而不是像 AlexNet、VGG 那样保留很重的全连接头。这等于把“整图分类”这件事更直接地绑定到高层卷积特征的全局汇聚上，从而显著减轻参数负担。

如果把逻辑串起来看，GoogLeNet 的结构不是“分支更多了”，而是：

- 用并行分支替代单一路径，提升同层级的多尺度表达；
- 用 `1 x 1` 投影控制多分支的计算成本；
- 用全局平均池化替代重分类头，减少参数量。

---

## 五、从结构到代码：Inception 模块究竟是怎样实现的

下面用一个简化版 PyTorch 实现来把这件事写清楚。

```python
import torch
import torch.nn as nn


class InceptionBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        c1: int,
        c3red: int,
        c3: int,
        c5red: int,
        c5: int,
        pool_proj: int,
    ) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, c3red, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3red, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, c5red, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c5red, c5, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim=1)


class MiniGoogLeNet(nn.Module):
    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.inception = InceptionBlock(64, 32, 32, 64, 16, 16, 16)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32 + 64 + 16 + 16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.inception(x)
        x = self.head(x)
        return x


model = MiniGoogLeNet(num_classes=1000)
criterion = nn.CrossEntropyLoss()

images = torch.randn(8, 3, 224, 224)
labels = torch.randint(0, 1000, (8,))
logits = model(images)
loss = criterion(logits, labels)
```

这段代码里，`self.branch1` 到 `self.branch4` 就是“同一层级多尺度并行处理”这个设计的直接实现；`Conv2d(..., kernel_size=1)` 放在 `3 x 3` 和 `5 x 5` 卷积前面，对应的是“先做通道压缩，再做重卷积”；`AdaptiveAvgPool2d((1, 1))` 则对应“把高层空间特征直接汇聚为整图分类表示”。

也就是说，GoogLeNet 的关键设计不是一些分散的小技巧，而是完整写进了模块定义、主干组织和分类头选择里。

---

## 六、辅助分类器与训练：为什么 GoogLeNet 不只是一张结构图

GoogLeNet 的原始论文里还引入了 auxiliary classifiers。它们通常挂在中间层上，在训练阶段额外提供分类监督，推理时则可以丢弃。

如果记主分类损失为 `\mathcal{L}_{main}`，两个辅助头损失为 `\mathcal{L}_{aux1}` 和 `\mathcal{L}_{aux2}`，那么训练目标可以写成：

$$
\mathcal{L} = \mathcal{L}_{main} + \alpha \mathcal{L}_{aux1} + \beta \mathcal{L}_{aux2}
$$

它的作用主要有两个。一个是给中间层更直接的梯度信号，缓解深层网络训练中的优化压力；另一个是迫使中间特征也具有一定判别性，而不只是把所有任务信息都压到网络末端。

这件事说明，GoogLeNet 的设计并不只发生在“主干怎么画”这一步。它同样在训练层面回答了一个问题：**当网络更深、更复杂以后，怎样让优化过程更容易推进。**

---

## 七、GoogLeNet 真正解决了什么，又留下了什么问题

GoogLeNet 真正解决的是 VGG 之后两个最突出的矛盾。

第一，它解决了**表达能力继续上升时，单路径卷积结构过重**的问题。多分支让网络在一个层级内部就拥有多尺度表达，而 `1 x 1` 压缩和全局平均池化又把参数量、计算量控制在更合理的范围内。

第二，它解决了**卷积主干是否必须只沿一条顺序路径前进**的问题。Inception 给出的答案是：不一定。层级内部也可以有结构分化，然后再重新汇聚。

但 GoogLeNet 也留下了新的问题。它的模块设计更复杂，人工结构工程的成分更强；分支、通道数、压缩比例都需要精细设计；而且它依然没有从根本上解决“网络进一步加深以后，优化为什么会越来越难”。

这也就是为什么 ResNet 紧接着会成为下一个关键节点。GoogLeNet 处理的是“怎样更经济地表达”，ResNet 则会继续追问：**如果网络已经足够深、足够复杂，训练障碍究竟出在哪里，能否直接重写梯度传播路径本身。**
