# 如果特征可以被反复使用：从信息复用重新理解 DenseNet
> 深度学习经典网络系列 07  
> 公众号发布版 v5

ResNet 通过残差连接解决了一个极其重要的问题：网络可以继续加深，而且不会像 plain deep net 那样在训练阶段就明显退化。但当研究者真正开始观察 ResNet 的信息流时，又会自然地继续追问：

> **如果前面层提取到的特征本来就还有价值，为什么后面层只能通过“加法残留”的方式间接继承它们？能不能把特征复用本身写成主干结构的基本原则？**

DenseNet 正是在这个问题上往前再迈了一步。

它不是在否定 ResNet，而是在 ResNet 之后继续追问：  
“旧表示不该轻易被破坏”这件事，如果理解得更彻底，会不会导向一种更激进的连接方式？

![DenseNet 结构图](./images/densenet_architecture.svg)

---

## 一、任务定义：DenseNet 面对的任务没有变，变的是主干内部对“旧特征”的态度

DenseNet 最早同样主要在图像分类任务上验证，包括 CIFAR 和 ImageNet。它的任务接口与 ResNet 并没有本质不同：

- 输入是一张自然图像；
- 输出是类别 logits；
- 标签是单一类别；
- 优化目标仍然是交叉熵。

训练闭环依然是：

```text
image
-> deep feature extractor
-> classifier
-> logits
-> cross-entropy loss
```

公式上仍然可以写成：

$$
\mathcal{L}_{cls} = - \log p_y
$$

所以 DenseNet 的问题并不是“分类任务该怎么改”，而是：

> **为了把这个分类 loss 优化得更好，深层网络内部的特征传递到底应该怎样组织。**

这一点说明，DenseNet 的创新并不靠新任务定义，而是靠更激进的信息组织方式。

---

## 二、ResNet 之后还剩下什么问题：旧特征留下来了，但还不够“显式”

ResNet 的核心公式是：

$$
y = F(x) + x
$$

这种做法当然有效，因为它保证了已有表示不会轻易被完全破坏。  
但如果你继续盯着这个加法看，会发现它也带来一个限制：

> 旧特征和新特征被压进了同一个张量里。

这意味着，后面的层拿到的是混合结果，而不是一份显式的“历史特征清单”。

举一个具体例子。

假设较早的层已经检测到了：

- 斜边缘；
- 圆形纹理；
- 某种毛发方向；
- 鸟喙轮廓。

较后层则开始学习：

- 鸟头部件组合；
- 翅膀与身体的相对布局；
- 更高层的类别语义。

在 ResNet 里，这两类信息会通过加法混在一起。  
这样当然能工作，但后续层并不能明确区分：

- “这一部分是早期边缘信息”；
- “这一部分是刚刚新增的高级部件特征”。

旧特征被保留下来了，但保留方式仍然比较压缩。

DenseNet 的出发点就是：  
如果这些旧特征本来就还很有用，为什么不让后面的层直接访问它们？

---

## 三、DenseNet 的核心设计：不是“保留输入”，而是“保留全部历史”

DenseNet 的基本形式是：

$$
x_l = H_l([x_0, x_1, \dots, x_{l-1}])
$$

其中 $[\,]$ 表示按通道维拼接。

这条公式背后的含义非常强：

- 第 `l` 层的输入，不只是第 `l-1` 层输出；
- 它会看到从第 `0` 层到第 `l-1` 层的全部历史特征；
- 新层不负责重写已有表示，而是只负责在历史表示之后追加新的信息。

如果把它和 ResNet 对比，可以更清楚地理解两者差别：

- ResNet：旧表示和新表示做加法；
- DenseNet：旧表示和新表示做拼接。

加法更接近“融合”；  
拼接更接近“归档保留”。

DenseNet 的激进之处就在这里。它不是说“旧表示不要丢”，而是说“旧表示最好原样留着，后面层想用时就直接拿来用”。

![ResNet 与 DenseNet 连接方式对比](./images/resnet_vs_densenet_comparison.svg)

上面这张图把 ResNet 和 DenseNet 的差异压缩到了同一个视角里。左侧的 ResNet 采取的是残差加法，shortcut 分支把旧表示直接送到输出端，再和当前层学到的残差项相加。这种写法的重点是让网络在原有表示的基础上做修正，因此它最先解决的是“深层网络难优化”这个问题。只要残差项学不动，网络至少还能退回接近恒等映射的状态，不至于随着深度增加而迅速退化。

右侧的 DenseNet 则没有把旧特征和新特征混成一个张量，而是把它们按通道维直接拼接起来。这样做的含义更强：早期层提取到的边缘、纹理和局部形状不会在后续层里被覆盖掉，而是以显式形式一直保留下来。后续层面对的输入，不是“上一层刚算出来的结果”，而是“到当前为止全部历史特征的集合”。

这张图也解释了为什么 DenseNet 会被看作对 ResNet 的进一步追问。ResNet 证明了旧表示不该被轻易破坏；DenseNet 则继续往前推进，直接把“旧表示应当被反复访问”写进主干结构本身。两者并不是谁替代谁的关系，而是在回答两个层次不同的问题：ResNet 优先解决优化路径，DenseNet 优先强化特征复用。

---

## 四、一个具体例子：为什么“直接复用”可能比“重新生成”更自然

假设我们在做鸟类分类。

早期层已经学到：

- 边缘方向；
- 羽毛纹理；
- 鸟喙尖锐轮廓；
- 眼睛周围的亮暗对比。

中间层开始学到：

- 鸟头和身体的连接关系；
- 翅膀的展开姿态；
- 背景与主体的区分。

后期层如果要判断“这是苍鹭还是鹤”，它可能同时需要：

- 早期层的细长嘴部边缘；
- 中层的颈部弯曲形状；
- 高层的整体姿态语义。

在普通深层网络里，这些信息往往要在后面层里重新编码一遍；  
在 ResNet 里，早期信息虽然还能残留，但通常已经和很多后续特征混合；  
在 DenseNet 里，后面层可以直接看到这些早期特征，不必要求中间层每次都重新发明它们。

这就是 DenseNet 最有说服力的直觉：  
**既然很多视觉任务最终需要的是多层级信息共同参与判断，那么让后面层直接访问前面层，往往比层层重写更自然。**

---

## 五、Dense Block 为什么会越来越宽：因为新层是在“追加”，不是“覆盖”

DenseNet 的主干通常由多个 dense block 和 transition layer 组成。

在 dense block 内部，每一层都会把自己的新特征追加到已有特征后面，因此通道数会随着层数持续增加。

假设：

- block 起始通道数是 `64`；
- growth rate 是 `32`。

那么：

- 第 1 层后，通道变成 `96`；
- 第 2 层后，通道变成 `128`；
- 第 3 层后，通道变成 `160`。

这意味着每一层都只新增一小部分特征，而不是把整个表示空间全部重写。

这就是 growth rate 的含义：

> **每层不需要“重建全部表示”，只需要提供少量但有价值的新信息。**

这个设计非常关键，因为它把 DenseNet 的“密连接”控制在一个还能落地的范围内。  
否则如果每一层都像传统卷积那样一下子输出大量通道，拼接带来的宽度增长会立刻失控。

---

## 六、Transition Layer 为什么必须存在：充分复用不等于无限膨胀

DenseNet 当然也要处理一个现实问题：历史特征全部保留下来会让通道数越来越大。  
因此，在 dense block 之间，它引入了 transition layer，通常形式是：

```text
BN -> ReLU -> 1x1 Conv -> Pooling
```

这里的作用有两层：

- `1 x 1` 卷积负责压缩通道数；
- pooling 负责降低空间分辨率。

DenseNet 的信息复用不是无节制囤积，而是：

> 在 block 内部尽量充分复用，在 block 之间再做一次整理与压缩。

可以把它理解成写作时的“草稿归档”：

- dense block 内部像不断把有价值的笔记接在后面；
- transition layer 像定期把笔记整理成更紧凑的版本，再继续往后写。

这也是 DenseNet 能兼顾强复用和可训练性的关键。

---

## 七、代码里最关键的一行，是这句 `torch.cat`

下面给出一个简化版 DenseNet 实现：

```python
import torch
import torch.nn as nn


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 4 * growth_rate, kernel_size=1, bias=False),
            nn.BatchNorm2d(4 * growth_rate),
            nn.ReLU(inplace=True),
            nn.Conv2d(4 * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new_features = self.layer(x)
        return torch.cat([x, new_features], dim=1)


class Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)
```

这里最关键的地方不是卷积，而是：

```python
return torch.cat([x, new_features], dim=1)
```

这行代码直接把 DenseNet 的结构哲学写出来了：

- `x` 是全部历史表示；
- `new_features` 是本层新增信息；
- `cat` 表示“保留历史，再追加新内容”。

如果把它换成 `x + new_features`，语义就完全变了，那会更接近 ResNet，而不是 DenseNet。

---

## 八、为什么 DenseLayer 里还要用 `1 x 1 -> 3 x 3`

DenseNet 里常见的 DenseLayer 不是直接一个 `3 x 3` 卷积，而是：

```text
BN -> ReLU -> 1x1 Conv -> BN -> ReLU -> 3x3 Conv
```

这是一种 bottleneck 设计。

原因很现实：  
当输入已经拼接了大量历史特征后，直接在高通道张量上做 `3 x 3` 卷积会很重。  
先用 `1 x 1` 卷积做通道重组和压缩，再用 `3 x 3` 提取新的局部特征，计算代价会合理很多。

这和 GoogLeNet 用 `1 x 1` 控制多分支成本、ResNet 的 bottleneck block 用 `1 x 1` 控制深层成本，属于同一类工程判断：

> 当表示空间足够大时，不应该直接在最宽张量上做最重空间卷积。

---

## 九、DenseNet 解决了什么问题

DenseNet 解决的问题，不能只概括成“连接更密”。更准确地说，它回答了三个连续问题。

### 1. 它解决了跨层特征复用不够直接的问题

ResNet 虽然保留了旧表示，但它们被混合在加法结果里。  
DenseNet 则让旧特征以显式形式保留下来，后续层可以直接访问。

### 2. 它缓解了重复学习相似特征的问题

如果边缘、纹理、部件轮廓这些早期特征在后面仍然有用，就不需要后层每次再学一遍。  
这也是 DenseNet 参数效率高的重要原因之一。

### 3. 它把“深层主干如何组织信息”这个问题推进得更远

ResNet 的核心问题是优化路径；  
DenseNet 的核心问题是特征组织方式。  
DenseNet 不是简单替代 ResNet，而是在它之后继续追问“旧特征到底应该怎么留”。

---

## 十、DenseNet 的代价：参数更省，不代表工程一定更轻

DenseNet 常常给人一种“参数很省”的印象，这没有错。  
但参数省，不等于工程代价一定低。

原因在于：

- 历史特征全部保留，显存占用会更敏感；
- `cat` 操作让张量通道不断增长，内存访问压力上升；
- 实现和推理中的数据搬运复杂度，也可能高于更简单的残差加法。

所以 DenseNet 的代价和 ResNet 不一样。

- ResNet 更接近“用结构换优化稳定性”；
- DenseNet 更接近“用结构换特征复用效率”。

这也是为什么 DenseNet 虽然在理论和实验上都很漂亮，但在很多大规模工业系统中，ResNet 及其变体仍然更常见。后者通常更均衡、更通用，也更容易扩展。

---

## 十一、把 ResNet 和 DenseNet 放在一起看，差异会更清楚

最需要抓住的，不是“一个有 shortcut，一个更密”，而是它们的问题意识不同。

### ResNet 在问：

> 网络更深以后为什么学不动？  
> 能不能给主干增加更直接的信息流与梯度流路径？

### DenseNet 在问：

> 如果旧表示仍然有用，为什么不让后续层直接使用？  
> 能不能把特征复用从隐式效果变成显式结构原则？

这两个问题都很重要，但它们不是同一个问题。

ResNet 让“更深”成为可能；  
DenseNet 则让“跨层复用”变得更彻底。

也正因为如此，DenseNet 在整个经典网络系列里的位置非常清楚：  
它是在 ResNet 之后，对“信息到底该怎样沿深层主干传播”做出的更激进回答。
