# 为什么 U-Net 在分割里长期有效：把跳连真正讲透
> 深度学习经典网络系列 09  
> 公众号发布版 v5

FCN 已经证明，分类主干可以改造成像素级预测器，卷积网络不必停在“整图输出一个类别”。但 FCN 也留下了一个非常具体的问题：最深层特征语义很强，却很难把边界和细节还原得足够好。

这个问题在医学图像里尤其明显。病灶、血管、细胞边界往往很细，样本数量还很有限。如果输出轮廓只差几圈像素，就可能直接影响后续测量和诊断。换句话说，这里要的不只是“这块区域大概是什么”，而是“边界到底落在哪儿”。

U-Net 的价值，就在于它没有停留在“高层特征上采样回来”这一步，而是把编码阶段丢失掉的高分辨率信息系统地接回了解码路径。

![U-Net 结构图](./images/unet_architecture.svg)

---

## 一、任务定义：U-Net 面对的仍然是像素级分割，但数据条件更苛刻

U-Net 最早主要用于生物医学图像分割。输入可以是显微图像、CT 切片或 MRI 切片，输出仍然是一张与输入空间对齐的分割图。

如果是二分类分割，模型常常输出一个 `1 x H x W` 的 logits 图，再通过 sigmoid 得到前景概率；如果是多分类分割，则输出 `K x H x W` 的 logits，再做 softmax。

常见损失包括：

- 像素级交叉熵；
- 二分类场景下的 BCE；
- 针对类别不平衡问题常用的 Dice loss 或 BCE + Dice 组合。

Dice 系数常写成：

$$
\text{Dice}(P, G) = \frac{2|P \cap G|}{|P| + |G|}
$$

对应的 Dice loss 则是：

$$
\mathcal{L}_{dice} = 1 - \text{Dice}(P, G)
$$

如果写成二分类分割里更常见的逐像素形式，`BCEWithLogitsLoss` 对应的目标可以理解为：

$$
\mathcal{L}_{bce}
= - \sum_{i,j}
\left[
y_{ij}\log \sigma(z_{ij}) + (1-y_{ij})\log(1-\sigma(z_{ij}))
\right]
$$

这里 $z_{ij}$ 是第 $(i,j)$ 个像素位置的 logits，$\sigma(z_{ij})$ 是该像素属于前景的概率。这个公式的含义很明确：每个像素都单独接受一次二分类监督，前景像素希望概率更接近 $1$，背景像素希望概率更接近 $0$。

这种 loss 的优点，是监督信号细、训练通常比较稳定，模型会很快学会局部上“哪里更像前景、哪里更像背景”。但它的弱点也很清楚：当背景像素远多于前景像素时，大量背景项会主导总损失。结果就是，模型即使把小病灶漏掉一部分，只要大面积背景分得差不多，总 loss 也未必显得特别大。

Dice loss 的关注点则不同。它不是逐像素独立计分，而是直接从预测区域和真实区域的重叠程度出发：

$$
\text{Dice}(P, G) = \frac{2|P \cap G|}{|P| + |G|}
$$

$$
\mathcal{L}_{dice} = 1 - \text{Dice}(P, G)
$$

这里的含义是，如果预测区域和真实区域越重合，Dice 越接近 `1`，对应的 loss 就越接近 `0`。因此，它更像是在约束“整块区域有没有扣准”，而不只是单个像素对没对。对于前景很小、边界又关键的任务，这种区域级约束往往比纯 BCE 更贴近实际目标。

但 Dice 也不是没有代价。它的优化信号通常没有逐像素 BCE 那么直接，训练初期如果模型还没学会基本前景位置，Dice 单独使用时有时会不够稳定。

因此，很多 U-Net 实践里会把两者组合起来：

$$
\mathcal{L} = \lambda_1 \mathcal{L}_{bce} + \lambda_2 \mathcal{L}_{dice}
$$

这种写法的含义非常直接：`BCE` 负责提供稳定的逐像素分类信号，`Dice` 负责提醒模型不要只顾大面积背景，而忽略前景区域的整体覆盖情况。前者更像在管“每个点分得对不对”，后者更像在管“整块区域扣得准不准”。组合起来的优势，是训练更稳，同时又更在意小前景和整体轮廓；代价则是需要额外调节两个损失项的权重，不同数据集上最合适的比例并不完全一样。

如果任务进一步强调边界，例如血管分割、神经纤维分割、器官轮廓勾画，后续还常会出现 boundary loss、Tversky loss、Focal Tversky loss 这类写法。它们本质上都在延续同一个问题意识：U-Net 这类分割网络的输出不是一个整图标签，而是一张和空间结构高度绑定的预测图，因此损失函数也应尽可能反映区域重叠、类别失衡和边界偏差。

---

## 二、FCN 之后还剩下什么问题：语义有了，边界却经常丢

FCN 之后，问题已经不再是“能不能做整图分割”，而是“怎样把分割做得足够细”。最深层特征的确能判断目标类别，但它们是在连续下采样后形成的，分辨率已经很低。

举一个细胞分割的例子。最深层特征也许能可靠地区分“这里是细胞、那里是背景”，但两个相邻细胞之间只有几像素宽的缝隙，很容易在上采样时被抹平；血管分割里，细小分支也常常在下采样和上采样的往返过程中被冲掉。

也就是说，高层语义负责“知道是什么”，高分辨率浅层特征负责“知道边界在哪里”。如果没有一条稳定的路径把后者送回输出端，分割图就会呈现出很常见的现象：大区域类别对了，边缘却糊，细结构却断。

U-Net 解决的，正是这个矛盾。

![FCN 与 U-Net 对比图](./images/fcn_vs_unet_comparison.svg)

这张对比图很能说明问题。FCN 的主思路是从高层语义往回上采样；U-Net 则进一步强调，解码阶段每上升一级，都应该把编码阶段同分辨率的特征接回来。这样做不是为了“结构更复杂”，而是因为分割任务天然需要把语义信息和定位信息反复对齐。

---

## 三、U-Net 的设计命题：编码器负责压缩语义，解码器负责逐级恢复空间细节

U-Net 的名字来自它非常直观的对称结构。左边是编码器，连续卷积和下采样，不断扩大感受野、提炼语义；右边是解码器，逐级上采样，把语义重新送回高分辨率空间。

但真正让它成立的，不只是左右对称，而是中间那一条条跳连。

如果把 U-Net 的设计命题写成一句话，就是：

> **高层特征负责判断“这是什么”，浅层特征负责保留“它在哪里、边界怎样”，分割网络必须让这两类信息在解码过程中反复汇合。**

这也是为什么 U-Net 的 skip connection 和 ResNet 的 shortcut 不是一回事。ResNet 的 shortcut 主要服务于优化路径，让梯度和信息更容易穿过深层主干；U-Net 的跳连主要服务于空间细节恢复，让编码阶段还保留着高分辨率定位信息的特征重新进入输出路径。

---

## 四、网络结构与数据流：为什么 U-Net 的跳连通常用拼接而不是相加

一个典型的 U-Net 可以概括成：

```text
Input
-> encoder block 1
-> downsample
-> encoder block 2
-> downsample
-> bottleneck
-> upsample + concat(skip from encoder 2)
-> decoder block 2
-> upsample + concat(skip from encoder 1)
-> decoder block 1
-> 1x1 conv
-> segmentation logits
```

这里最关键的结构点，是：

```text
upsample feature + encoder feature -> concat
```

为什么常常用拼接，而不是相加？

因为这两路特征承担的角色不同。解码器上来的特征偏高层语义，编码器跳过来的特征偏高分辨率细节。如果直接相加，会把两种信息强行压进同一个通道空间里；拼接则允许后续卷积自己决定该怎样使用它们。这个选择和 DenseNet 的思想很接近：先把信息保留下来，再让后续层决定如何组织。

以医学图像为例，解码器一路带上来的特征可能告诉网络“这片区域大概率属于病灶”，而跳连送回来的浅层特征则保留了边缘对比、纹理突变和局部轮廓。拼接后再卷积，网络更容易学到“病灶语义应当沿着哪条边界收缩或扩张”。

归一化在 U-Net 里通常不是特别突出的设计点，所以简单说明即可。很多基础实现会直接在卷积块里加入常规的 `BatchNorm`；如果训练时 batch 很小，尤其是医学分割常见的高分辨率、3D 体数据场景，也常改成 `InstanceNorm` 或 `GroupNorm` 来提高稳定性。这里没有像 Transformer 的 `LayerNorm` 那样强烈的结构绑定关系，更多是随训练条件做工程取舍。

---

## 五、从结构到代码：上采样、拼接和分割 loss 如何对应起来

```python
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MiniUNet(nn.Module):
    def __init__(self, num_classes: int = 1) -> None:
        super().__init__()
        self.enc1 = DoubleConv(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


model = MiniUNet(num_classes=1)
criterion = nn.BCEWithLogitsLoss()

images = torch.randn(2, 3, 256, 256)
masks = torch.randint(0, 2, (2, 1, 256, 256)).float()

logits = model(images)
loss = criterion(logits, masks)
```

这段代码最能代表 U-Net 结构思想的，不是卷积层本身，而是：

```python
d2 = self.dec2(torch.cat([d2, e2], dim=1))
```

这里 `d2` 是解码器当前层的上采样语义特征，`e2` 是编码器同尺度特征。两者拼接之后再卷积，对应的正是“把高层语义与高分辨率细节重新汇合”。

最后的：

```python
loss = criterion(logits, masks)
```

则把这条结构路径重新扣回任务目标。输出 logits 与分割掩码逐像素对齐，说明 U-Net 的所有结构设计，最终都服务于一个非常具体的问题：怎样让像素级预测在类别正确的同时，边界也尽量准确。

如果把 loss 再和输出形式对应起来，会更清楚。

当前这段代码里：

- `num_classes=1`，说明这里把任务写成了二分类分割；
- `self.head` 输出的是单通道 logits；
- `BCEWithLogitsLoss()` 对应的是“每个像素属于前景的二分类判断”。

也就是说，这个版本的 U-Net 在每个像素位置都只回答一个问题：它是不是前景。

如果任务换成多器官分割、多组织分割或道路场景的多类别分割，那么输出头通常会改成 `K` 通道，loss 也会改成多类交叉熵：

```python
self.head = nn.Conv2d(64, num_classes, kernel_size=1)
criterion = nn.CrossEntropyLoss()
```

这时网络在每个像素位置不再是做一个二分类判断，而是输出一个 `K` 维类别分数向量，再和像素标签图对齐。

而在医学分割里，更常见的实践往往是：

```python
bce = nn.BCEWithLogitsLoss()
loss = bce(logits, masks) + dice_loss(logits, masks)
```

这一步很有代表性。它说明 U-Net 的跳连、解码器和上采样负责的是“怎样把细节送回输出端”，而 `loss` 负责的是“怎样让这些细节最终朝着正确的区域覆盖和边界收缩方向被优化”。结构决定信息怎么流，loss 决定这些信息最后被朝什么目标推。

---

## 六、U-Net 为什么长期有效

U-Net 有很长的生命力，不是因为它最复杂，而是因为它把分割任务里最核心的矛盾组织得很清楚。

第一，它承认高层语义和高分辨率细节分布在网络不同层里，因此解码路径必须和编码路径建立显式联系。

第二，它对小样本场景很友好。医学图像任务里，数据不像 ImageNet 那样丰富，很多时候真正起作用的是结构偏置是否对任务足够贴切。U-Net 的对称结构和跳连，对这类任务非常合适。

第三，它很容易扩展。后续的大量变体，无论是 3D U-Net、Attention U-Net、UNet++ 还是各种与 Transformer 的混合版本，本质上都还在围绕这条主线做文章：怎样更好地把语义和空间细节重新对齐。

它的局限也同样明确。普通 U-Net 对大尺度上下文、多目标场景和极复杂语义关系的建模能力有限；如果任务不只是边界精细，还要求非常强的全局推理，单靠经典 U-Net 往往不够。这也是 DeepLab、FPN、Mask R-CNN 以及后来的 Transformer 分割模型继续向前走的原因。

---

## 七、把 U-Net 放回主线上看

FCN 先把“分类网络改造成分割器”讲清楚，U-Net 则把“怎样把分割做细”讲清楚。两者的关系不是重复，而是递进。

FCN 立住了全卷积密集预测的基本接口；U-Net 进一步把跳连和对称解码器变成分割网络的经典范式。走到这里，卷积网络已经不再只会给出一个整图标签，而是学会了围绕像素级任务重新组织整条信息流。
