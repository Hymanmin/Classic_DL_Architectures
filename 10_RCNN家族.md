# 目标检测为什么比分类更难：把 R-CNN 家族的改写路径讲透
> 深度学习经典网络系列 10  
> 公众号发布版 v5

分类只需要回答“图里是什么”，分割需要回答“每个像素是什么”，目标检测则要求同时回答另一组更棘手的问题：

- 图里有什么目标；
- 这些目标各自在哪里；
- 每个目标对应哪一个类别。

这意味着，网络不仅要输出类别，还要输出位置，而且一张图里往往有多个目标、多个尺度、多个长宽比。分类任务里那个“整图一个 logits 向量”的输出接口，到这里已经彻底不够用了。

R-CNN 家族的重要性，不只是因为它在检测精度上取得过突破，而是因为它把检测任务的输入、输出、匹配规则和损失函数一点点整理成了现代检测框架的基本语言。

![R-CNN 家族结构图](./images/rcnn_family_architecture.svg)

---

## 一、任务定义：检测的输出不是一个类别，而是一组框和类别

以目标检测为例，输入仍然是一张图像，但输出变成了一组预测：

$$
\{(b_n, c_n, s_n)\}_{n=1}^{N}
$$

其中 $b_n$ 是边界框，$c_n$ 是类别，$s_n$ 是置信度。

为了让框回归更稳定，检测任务通常不会直接预测左上右下坐标，而是预测相对 proposal 或 anchor 的偏移量。例如，对某个候选框 $(x_a, y_a, w_a, h_a)$，模型预测：

$$
t_x = \frac{x - x_a}{w_a}, \quad
t_y = \frac{y - y_a}{h_a}, \quad
t_w = \log \frac{w}{w_a}, \quad
t_h = \log \frac{h}{h_a}
$$

损失通常由两部分组成：

- 分类损失，例如 softmax 交叉熵；
- 框回归损失，例如 Smooth L1。

写成简化形式就是：

$$
\mathcal{L} = \mathcal{L}_{cls} + \lambda \mathcal{L}_{reg}
$$

这里最关键的地方在于，`loss` 不再只和类别标签对齐，而是要和“哪个框对应哪个目标”一起对齐。检测任务的复杂性，很多时候就藏在这种匹配关系里。

这也是为什么检测任务里常常还要引入 IoU、正负样本划分和 NMS。分类任务面对的是“整张图一个标签”；检测任务面对的是“一组可能重叠、尺度不同、数量不定的候选”。一旦目标数量和位置都不固定，监督本身就不再是简单的标签对齐，而是一套“哪些预测该负责哪些目标”的分配机制。

---

## 二、为什么检测比分类更难：多目标、多尺度和未知位置同时出现

如果把分类网络直接拿来做检测，最直接的想法是滑动窗口。对图像上每个窗口做一次分类，分类为“猫”的窗口就输出一个猫框。

这个思路概念上成立，但问题也立刻暴露出来。

第一，窗口数量巨大。不同位置、不同尺度、不同长宽比都要枚举，计算量很快失控。

第二，窗口和目标往往对不齐。窗口稍大一点，背景太多；稍小一点，目标又被截断。分类器看到的输入不稳定，位置回归也很粗糙。

第三，多目标之间会互相干扰。街景图里同时出现行人、车辆、交通灯时，窗口方案很容易产生大量重叠候选和重复预测。

所以，检测问题真正困难的地方，不是“给一个框分个类”，而是“怎样在整张图里高效地提出候选、提取特征、完成分类和位置回归”。R-CNN 家族就是围绕这条主线不断收敛出来的。

如果把这个问题再落得更细一点，可以想象一张有 3 个行人和 5 辆车的街景图。窗口方案不仅要扫遍整张图，还要在每个位置尝试多种尺度。结果会出现大量彼此高度重叠的窗口，它们都可能对同一个目标给出“有车”的判断。此时模型面对的已经不是单纯分类，而是“从很多相似候选中找出最合理的一组框”。检测比分类更难，很大一部分就难在这种组合与筛选。

---

## 三、R-CNN 的出发点：先找到可能有目标的区域，再做分类

最早的 R-CNN 采取的是非常符合直觉的分治策略：

```text
image
-> selective search proposals
-> crop / warp each region
-> CNN feature extractor
-> classifier + box regressor
```

它的核心判断是，整张图里真正可能有目标的区域只占一小部分。如果能先用 selective search 这类启发式方法提出候选区域，再把这些候选送进 CNN 分类，就能把检测问题拆成“候选区域分类 + 位置修正”。

这一步为什么有意义，可以拿街景中的“行人检测”来理解。分类网络如果直接看整张图，输出只能是“有行人”或“没有行人”；R-CNN 则先切出可能包含人的候选区域，再问“这个框里是不是行人”。任务被拆得更明确了。

但 R-CNN 很快遇到严重的工程瓶颈：每个 proposal 都要单独跑一遍 CNN，重复计算极多，训练也被拆成多阶段流程。它证明了“深度特征用于检测”这条路可行，却还远没有写成一个高效框架。

这一步的工程代价可以用一个很直观的数字感受。selective search 往往会给一张图提出上千个 proposal。如果每个 proposal 都单独裁剪、缩放、跑一遍 CNN，那么同一张图里的背景区域、共享纹理和重复边缘会被反复计算很多次。R-CNN 之所以重要，是因为它先把问题讲清楚；R-CNN 之所以不够，是因为它把同一张图拆得太碎了。

---

## 四、Fast R-CNN 和 Faster R-CNN 到底改写了什么

Fast R-CNN 先解决的是特征重复计算问题。它改成先对整张图提取一次卷积特征，再把 proposal 映射到特征图上做 RoI Pooling。这样，大部分卷积计算只做一次。

这一步结构上的变化非常关键：

```text
image
-> shared conv feature map
-> RoI pooling for each proposal
-> fc head
-> class + box outputs
```

这意味着 proposal 不再在原图空间逐个裁剪后再单独跑 CNN，而是在共享特征图上取对应区域。分类和回归也第一次被更紧密地放到同一个训练闭环里。

Faster R-CNN 再往前走一步，把 proposal 的来源也卷进了网络内部。它不再依赖 selective search，而是引入 Region Proposal Network（RPN）直接在共享特征图上预测候选框。

这一步的意义，不只是“更快”，而是候选区域生成也开始接受端到端训练。网络不仅学习“哪个 proposal 是什么类”，还学习“什么位置本来就值得提 proposal”。检测框架第一次有了更完整的统一性。

RPN 的设计非常值得多说一句。它通常会在特征图的每个空间位置上放置多组 anchor，例如不同尺度、不同长宽比的参考框。随后网络同时预测两件事：这个 anchor 附近是否有目标，以及如果有，框该如何偏移修正。这样一来，proposal 不再来自图像外部的启发式搜索，而是来自网络内部、围绕任务目标学出来的候选生成器。

这个变化和 FCN 把分类头改写成卷积头有相似味道。两者都不是简单“再加一层”，而是把原本在网络外部或末端完成的关键步骤，重新写回网络主体结构中。Faster R-CNN 的 proposal 不再是固定前处理，而是可学习的中间表示。

![R-CNN 家族与 YOLO 对比图](./images/rcnn_vs_yolo_comparison.svg)

从这张对比图也能看出 R-CNN 家族的核心特征：它始终保留了“先提出候选、再精分类回归”的两阶段思路。YOLO 后面会把这件事写得更激进，但两阶段检测器在精细定位和高质量候选筛选上长期保持优势。

---

## 五、从结构到代码：proposal、分类和框回归如何组成检测 loss

下面给一个简化版 Faster R-CNN 风格检测头：

```python
import torch
import torch.nn as nn
import torchvision.models as models


class SimpleDetector(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.cls_head = nn.Linear(512, num_classes)
        self.box_head = nn.Linear(512, 4)

    def forward(self, roi_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(roi_feats)
        feat = self.avgpool(feat).flatten(1)
        cls_logits = self.cls_head(feat)
        box_deltas = self.box_head(feat)
        return cls_logits, box_deltas


model = SimpleDetector(num_classes=21)
cls_loss_fn = nn.CrossEntropyLoss()
reg_loss_fn = nn.SmoothL1Loss()

roi_images = torch.randn(8, 3, 224, 224)
labels = torch.randint(0, 21, (8,))
target_deltas = torch.randn(8, 4)

cls_logits, box_deltas = model(roi_images)
loss_cls = cls_loss_fn(cls_logits, labels)
loss_reg = reg_loss_fn(box_deltas, target_deltas)
loss = loss_cls + loss_reg
```

这段代码虽然简化了 proposal 生成和 RoI 提取，但最关键的检测闭环已经清楚了：

- `cls_logits` 对应“这个候选框里是什么”；
- `box_deltas` 对应“这个候选框该往哪儿修”；
- `loss_cls + loss_reg` 对应分类与定位的联合优化。

检测和分类最根本的区别，也正体现在这里。分类只要让整图标签正确；检测则要求类别正确的同时，框的位置也要对。后者天然更依赖匹配规则、回归参数化和候选质量。

如果再往训练细节里走一步，检测 loss 通常不会对所有 proposal 一视同仁。只有那些和真实框 IoU 足够高的 proposal，才会被当成正样本承担框回归责任；明显偏离真实目标的 proposal 会被当成负样本，主要承担分类里的背景监督。也就是说，“这个框该往哪儿修”并不是对每个 proposal 都有意义，而只对那些已经足够接近真实目标的位置有意义。

这件事非常像人工筛简历。先从很多候选里筛出可能合适的一批，再在这批上做更细的打分和排序。R-CNN 家族的很多设计细节，本质上都在回答这个问题：怎样让第一轮筛选尽量不漏掉真正的目标，同时又别把后续 head 压垮。

---

## 六、R-CNN 家族真正留下了什么

R-CNN 家族先后解决了三类问题。

第一，它证明了深度卷积特征可以系统地替代手工特征，检测从此不再主要依赖 HOG + SVM 这样的旧路线。

第二，它把检测分解成候选生成、特征提取、分类和框回归几个明确模块，并逐步把这些模块卷进统一训练框架。

第三，它把很多今天看来理所当然的检测基础设施写清楚了：proposal、IoU 匹配、RoI 特征抽取、分类头、回归头、多任务 loss。这些概念后来几乎成了所有检测框架的公共语言。

它的局限也很明显。两阶段检测器通常更复杂、更重，proposal 机制也增加了额外开销。对实时性要求很高的场景，例如车载低时延检测、视频流边缘部署，R-CNN 家族往往不够轻快。这正是 YOLO 这类单阶段检测器兴起的背景。

但也正因为它把检测流程拆得清楚，两阶段方法长期在高精度场景里很有生命力。实例分割、医学检测、遥感检测这类任务里，目标尺度变化大、定位要求高、误检代价高，proposal 机制带来的额外筛选常常仍然值得。也就是说，R-CNN 家族不是被简单淘汰了，而是把检测任务的一种高精度语法写得非常成熟。

---

## 七、把 R-CNN 家族放回主线上看

FCN、U-Net 把卷积网络改写成分割器；R-CNN 家族则把卷积网络改写成检测器。它们共同说明了一件事：经典网络的发展并不只是 backbone 越写越深，还包括围绕不同任务重新设计输出接口、标签对齐方式和 loss。

R-CNN 家族给检测任务建立了第一套清晰的深度学习结构语法。后面的 YOLO、RetinaNet、DETR，无论路线多么不同，基本都在继续回答这里已经提出的问题：怎样在整张图里同时完成目标定位和类别判断，而且把这件事写得更快、更稳、更统一。
