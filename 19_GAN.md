# 生成模型为什么会走向对抗学习：把 GAN 的任务、结构和训练讲清楚
> 深度学习经典网络系列 19  

前面的 Autoencoder 和 VAE 已经说明，生成模型可以通过“编码到潜空间，再从潜变量解码”的方式学习可采样空间。但 VAE 主要依赖重建损失和 KL 约束，生成结果往往比较平滑，高频细节和真实感不一定足够强。

这里的 KL 约束指 VAE 中的 KL 散度项。KL 散度用于衡量两个分布的差异：

$$
D_{KL}(P\|Q)=\mathbb{E}_{x\sim P}\left[\log\frac{P(x)}{Q(x)}\right]
$$

在 VAE 中，它用来约束近似后验 $q_\phi(z|x)$ 接近先验 $p(z)$，让潜空间可采样。引入它是合理的，因为 VAE 想要一个明确的概率潜空间；但它也会带来限制：如果约束过强，潜变量携带的细节会减少，生成结果容易偏平滑。GAN 正是在这个背景下转向另一种监督方式。

GAN 接下来换了一个思路：既然像不像真实数据很难用固定像素公式完全定义，那就训练一个判别器，让它动态学习真实感标准。

分类、检测、分割任务，本质上都在回答“输入是什么”。生成模型要回答的是另一类问题：能不能学习数据分布，并从这个分布里产生新样本。

这类任务的困难在于，很多时候输出并没有唯一标准答案。同样一句文本描述，可以对应很多张合理图片；同一张低清图，可以有多种合理高清细节；同一个物体轮廓，也可能对应不同纹理和光照。

GAN 的出现，就是为了给这类“多解”的生成问题提供一种新的监督方式：不再只要求生成结果逐像素对齐某个答案，而是让一个判别器动态判断它像不像真实数据。

![GAN 结构图](./images/gan_architecture.svg)

---

## 一、生成模型面对哪些任务

生成模型不是只做“随机生图”。它覆盖很多视觉任务，输入输出和 loss 都不一样。

### 1. 无条件图像生成

输入是随机噪声：

```text
z -> generated image
```

目标是生成整体上服从真实数据分布的样本，比如随机生成人脸、数字、动物图像。这里没有一张固定真值图和某个噪声 $z$ 一一对应，模型要学的是分布。

GAN 的 adversarial loss 很适合这类问题，因为判别器直接监督“生成分布像不像真实分布”。

### 2. 条件图像生成

输入除了噪声，还可以包含类别、文本、语义图、边缘图等条件：

```text
condition c + noise z -> generated image
```

这里的 condition 指生成过程必须遵守的外部约束。比如类别条件要求生成“猫”而不是“狗”，语义图条件要求道路、天空、建筑出现在指定位置。引入条件是必要的，因为很多实际任务不是“随便生成一张图”，而是“按要求生成一张图”。

比如“类别到图像”“文本到图像”“语义分割图到真实街景”。这时 loss 往往包含两部分：一部分约束生成结果符合条件，一部分约束结果真实。

### 3. 图像恢复

输入是一张退化图像，输出是恢复后的图像：

```text
low-quality image -> high-quality image
```

典型任务包括超分辨率、去噪、去模糊、修复。这里通常有 paired data，也就是退化图和清晰图成对出现，因此可以使用 $L_1/L_2$、感知损失、对抗损失等组合。

paired data 的意思是每个输入都有明确目标输出，比如同一张图的低清版本和高清版本。感知损失通常不是直接比较像素，而是比较预训练网络提取的特征；引入它是因为两张图像像素不完全一致时，也可能在语义和纹理上非常接近。

### 4. 域迁移

输入是一张来自源域的图像，输出是目标域风格图像：

```text
horse -> zebra
summer -> winter
photo -> painting
```

如果有成对数据，可以直接监督；如果没有成对数据，就需要 CycleGAN 这类方法，用循环一致性规避“成对监督难获取”的问题。这个话题会在下一篇 WGAN 与改进方法中展开。

### 5. GAN、VAE、Diffusion 的任务视角差异

三类生成模型都能做生成，但监督方式不同。

| 模型 | 典型输入 | 典型输出 | 核心 loss | 适合强调 |
| --- | --- | --- | --- | --- |
| GAN | 噪声或条件 | 一步生成样本 | 对抗损失 | 锐利真实感 |
| VAE | 样本编码到潜变量再解码 | 重建/采样样本 | 重建损失 + KL 散度 | 可解释潜空间、概率建模 |
| Diffusion | 带噪样本 + 时间步 | 噪声/干净样本估计 | 去噪 MSE/变体目标 | 稳定训练、复杂条件生成 |

这张表先建立整体地图。GAN 的核心不是“生成器结构特殊”，而是它用对抗损失替代了固定像素监督。

---

## 二、为什么像素级重建常常不够

如果生成任务只有一个唯一答案，$L_1/L_2$ 这类重建损失很自然。比如输入一张加噪图，目标是恢复同一张干净图，像素误差可以提供明确监督。

但很多生成任务是多模态的。给定同一句描述“一个人在街上”，合理图像可能有不同人脸、姿态、背景和光照。如果用像素均方误差逼近某个固定答案，模型容易学到平均结果，细节发糊。

因此，生成任务常常需要两类监督：

- 内容或条件是否对；
- 结果是否像真实数据。

GAN 解决的是第二个问题。它让判别器学习真实数据的统计规律，再用判别器给生成器提供动态反馈。

从理论表达上看，GAN 不是像 VAE 那样显式写出 $p_\theta(x|z)$ 并计算似然。它更接近一种隐式生成模型：

```text
z ~ p(z)
x_hat = G_theta(z)
```

生成器把简单噪声分布 $p(z)$ 映射成样本分布 $p_g(x)$。我们通常不能直接写出 $p_g(x)$ 的密度值，但可以从里面采样。这就是 GAN 的关键取舍：放弃显式似然，换取更灵活、更锐利的样本生成。

这里的“隐式”指模型能产生样本，但不直接给出样本概率密度。比如我们可以从 $z\sim\mathcal{N}(0,I)$ 采样并得到一张图，却不能像 VAE 那样明确计算 $\log p_\theta(x)$ 的下界。

---

## 三、GAN 的结构：生成器和判别器各自做什么

GAN 包含两张网络。

生成器：

$$
\hat{x}=G(z)
$$

它把简单噪声 $z$ 映射成生成样本。

判别器：

$$
D(x)\in(0,1)
$$

它判断输入样本来自真实数据还是生成器。

经典 GAN 目标是：

$$
\min_G \max_D
\mathbb{E}_{x\sim p_{data}}[\log D(x)] +
\mathbb{E}_{z\sim p(z)}[\log(1-D(G(z)))]
$$

含义很直接：

- 判别器希望真实样本得高分，生成样本得低分；
- 生成器希望生成样本能骗过判别器。

这背后也有一个分布匹配解释。当生成器固定时，最优判别器可以写成：

$$
D^*(x)=\frac{p_{data}(x)}{p_{data}(x)+p_g(x)}
$$

也就是说，判别器本质上在估计“这个样本更像真实分布还是生成分布”。把最优判别器代回原始目标，可以得到与 JS divergence 相关的分布距离。JS divergence 可以看作 KL 散度的对称化变体，常写成：

$$
JS(P\|Q)=\frac{1}{2}D_{KL}(P\|M)+\frac{1}{2}D_{KL}(Q\|M),\qquad M=\frac{1}{2}(P+Q)
$$

因此，GAN 的定性逻辑是“训练一个真实感评价器”，数学上则可以理解为“通过判别器间接缩小 $p_g$ 和 $p_{data}$ 的差异”。

不过这也说明 GAN 的理论假设和 VAE 不同。VAE 有明确的似然下界，GAN 没有显式计算 $p_\theta(x)$；它只要求生成样本在判别器看来和真实样本不可区分。

数据流是：

```text
noise z
-> generator G
-> fake image
-> discriminator D
-> fake score

real image
-> discriminator D
-> real score
```

GAN 的监督不是固定写死的，而是判别器随着训练不断变化。生成器必须追着一个越来越强的评价器改进。

---

## 四、GAN 如何训练：先优化判别器，再优化生成器

GAN 训练时不能把两张网无差别一起更新。常见做法是交替优化。

第一步，优化判别器。此时生成器只负责提供假样本，生成器参数不应该被更新，所以要对假样本 `detach`：

```python
fake = G(z)

loss_d = bce(D(real), torch.ones(batch, 1)) + \
         bce(D(fake.detach()), torch.zeros(batch, 1))

opt_d.zero_grad()
loss_d.backward()
opt_d.step()
```

这里 `fake.detach()` 的含义是：判别器训练时，梯度只更新 `D`，不沿着 `fake` 回传到 `G`。

第二步，优化生成器。此时判别器只提供评分，判别器参数不应该被更新。常见做法是临时关闭判别器参数梯度：

```python
for p in D.parameters():
    p.requires_grad_(False)

fake = G(z)
loss_g = bce(D(fake), torch.ones(batch, 1))

opt_g.zero_grad()
loss_g.backward()
opt_g.step()

for p in D.parameters():
    p.requires_grad_(True)
```

这一步的梯度会穿过 `D(fake)` 回到 `G`，但不会更新 `D` 的参数。判别器在这里相当于一个可微评分函数。

完整极简代码：

```python
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, z_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 784),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


G = Generator()
D = Discriminator()
bce = nn.BCEWithLogitsLoss()
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4)
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4)

batch = 16
z = torch.randn(batch, 128)
real = torch.randn(batch, 784)

fake = G(z)
loss_d = bce(D(real), torch.ones(batch, 1)) + bce(D(fake.detach()), torch.zeros(batch, 1))
opt_d.zero_grad()
loss_d.backward()
opt_d.step()

for p in D.parameters():
    p.requires_grad_(False)

fake = G(torch.randn(batch, 128))
loss_g = bce(D(fake), torch.ones(batch, 1))
opt_g.zero_grad()
loss_g.backward()
opt_g.step()

for p in D.parameters():
    p.requires_grad_(True)
```

这段代码里，`detach` 和 `requires_grad_(False)` 是理解 GAN 训练的关键。前者避免更新生成器，后者避免更新判别器。

---

## 五、条件 GAN：把输入条件纳入生成过程

真实应用里，很多任务不是无条件生成，而是条件生成。比如给定类别生成图片，或给定边缘图生成真实图。

条件 GAN 可以写成：

$$
\hat{x}=G(z,c)
$$

$$
D(x,c)
$$

其中 $c$ 是条件。判别器不仅判断图像真假，还要判断图像是否符合条件。

数据流是：

```text
condition c + noise z
-> generator
-> fake image
-> discriminator(fake image, c)

real image + condition c
-> discriminator(real image, c)
```

在图像恢复或图像翻译任务里，常见 loss 会变成组合形式：

$$
\mathcal{L}=\mathcal{L}_{adv}+\lambda\mathcal{L}_{recon}
$$

其中对抗损失负责真实感，重建损失负责内容对齐。

---

## 六、GAN 的优势和问题

GAN 的优势很明显。

第一，生成结果通常锐利。判别器会对纹理、高频细节和真实感敏感，这能缓解单纯像素损失带来的模糊。

第二，推理速度快。训练完成后，生成器通常一步前向就能出图。

第三，适合很多视觉生成任务，包括图像生成、超分辨率、图像修复、风格迁移、域迁移和条件生成。

但它的问题也同样明显。

- 训练不稳定；
- 判别器和生成器需要保持微妙平衡；
- 容易 mode collapse，也就是生成器只覆盖真实分布中的少数模式；
- loss 数值不一定直接反映生成质量。
- 没有显式似然，难以直接评估某个样本的概率；
- 当真实分布和生成分布支撑区域几乎不重叠时，判别器可能过强，生成器梯度变弱；
- 对条件是否被正确使用缺少天然保证，条件任务里常需要额外的重建、分类或一致性损失。

这些问题不是实现小细节，而是对抗训练自身带来的结构难点。下一篇 WGAN 会继续追问：如果问题出在“真假二分类”这个训练信号上，能不能换一种更合理的分布距离？

---

## 七、把 GAN 放回生成模型主线上看

VAE 用重建损失和 KL 散度学习潜变量概率模型，GAN 用判别器学习真实感，Diffusion 后来会把生成改写成多步去噪。

GAN 的历史意义在于，它证明高质量生成可以不依赖逐像素平均答案，而是通过一个可学习评价器逼近真实数据分布。

但 GAN 的训练信号来自博弈，博弈就会带来不稳定。它的强项是锐利、快速、真实感强；局限是缺少显式密度和稳定训练保证。因此实际任务中，如果更看重实时生成和视觉锐利度，GAN 很合适；如果更看重模式覆盖、概率解释和复杂条件控制，往往需要 VAE、WGAN 或 Diffusion 的思路继续补足。

WGAN 接下来要做的，就是把“骗过判别器”推进为“缩短真实分布和生成分布之间的距离”。
