# 为什么 GAN 常常不稳定：从 WGAN 到 CycleGAN 的改进逻辑
> 深度学习经典网络系列 20  

GAN 的核心思想很强：用判别器给生成器提供真实感监督。但它也很难训练。判别器太强时，生成器可能拿不到有效梯度；生成器太弱时，训练会停滞；生成器太偏时，还容易出现 mode collapse，也就是只生成少数几类样本、没有覆盖真实分布的多样性。

WGAN 和 CycleGAN 分别从两个方向推进了 GAN 路线。WGAN 追问的是：对抗训练的“距离信号”能不能更稳定？CycleGAN 追问的是：如果图像到图像任务很难拿到成对监督，能不能不用 paired data 也学会域迁移？

paired data 指输入和目标一一对应的数据，比如同一场景的白天图和夜晚图。unpaired data 则只有两个域的样本集合，没有一一对应关系。CycleGAN 的必要性正来自这里：很多域迁移任务很容易收集两个域的数据，却很难收集严格配对的数据。

![WGAN 结构图](./images/wgan_architecture.svg)

---

## 一、GAN 不稳定的根源：真假分类不等于稳定距离

经典 GAN 让判别器做真假二分类：

```text
real image -> D -> real
fake image -> D -> fake
```

这个目标在生成器很差时会出问题。训练早期，生成图像可能和真实图像差得很远，判别器很快就能把真假分开。表面看判别器很成功，但生成器拿到的梯度可能很弱或很不稳定。

也就是说，GAN 真正需要的是“生成分布距离真实分布还有多远”的连续信号，而不只是“当前样本真还是假”的二分类结果。

WGAN 的出发点就是这里：把判别器从真假概率分类器，改成估计分布距离的 critic。

---

## 二、WGAN：把真假判别改成 Wasserstein 距离

Wasserstein 距离也常被直观称为“推土机距离”。它衡量的是：如果要把一个分布的概率质量搬运成另一个分布，最小搬运成本是多少。和 KL、JS 这类散度相比，Wasserstein 的优势是：即使两个分布几乎没有重叠，它仍然能给出连续的“远近”信号。

这正好对应 GAN 的痛点。训练早期生成分布和真实分布可能相距很远，真假分类很容易饱和；Wasserstein 距离则更像是在告诉生成器“应该往哪个方向搬近一点”。

WGAN 的目标可以写成：

$$
\min_G \max_{D\in \mathcal{D}}
\mathbb{E}_{x\sim p_{data}}[D(x)]
-\mathbb{E}_{z\sim p(z)}[D(G(z))]
$$

这里的 $D$ 通常叫 critic，而不是 discriminator。它不输出真假概率，而输出一个实数分数。

之所以改叫 critic，是为了强调它不再做二分类。discriminator 回答“真还是假”，critic 回答“这个样本在分布距离估计中应该得多少分”。

含义是：

- critic 希望真实样本得分高，生成样本得分低；
- 生成器希望生成样本得分变高；
- 两者的分数差近似反映真实分布和生成分布之间的距离。

和普通 GAN 相比，WGAN 的训练信号更接近“还差多远”，而不是“这张图被判成假”。这使得生成器在早期离真实分布很远时，也更可能拿到有意义的优化方向。

---

## 三、WGAN 的训练流程和代码

WGAN 仍然交替训练 critic 和 generator，但 loss 语义不同。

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


class Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


G = Generator()
D = Critic()

z = torch.randn(16, 128)
real = torch.randn(16, 784)
fake = G(z)

loss_d = -(D(real).mean() - D(fake.detach()).mean())
loss_g = -D(G(torch.randn(16, 128))).mean()
```

这里：

```python
loss_d = -(D(real).mean() - D(fake.detach()).mean())
```

表示 critic 要扩大真实样本和生成样本的分数差。`fake.detach()` 仍然重要，因为训练 critic 时不更新生成器。

```python
loss_g = -D(G(z)).mean()
```

表示生成器要让生成样本获得更高 critic 分数。

WGAN 常常会让 critic 多更新几步，再更新一次 generator，因为 critic 的距离估计质量直接影响生成器梯度。

---

## 四、Lipschitz 约束：为什么 WGAN 还需要约束 critic

Wasserstein 目标成立需要 critic 满足 1-Lipschitz 约束。直观理解就是：critic 的打分变化不能无限陡峭，否则分数差就不再是可靠距离。

1-Lipschitz 的意思是：输入变化一点，输出最多也只能按比例变化一点。写成公式就是：

$$
|D(x_1)-D(x_2)|\le \|x_1-x_2\|
$$

引入这个约束不是工程装饰，而是 Wasserstein 距离的对偶形式要求 critic 必须属于这类函数。没有这个限制，critic 可以把分数拉得任意大，loss 就失去距离意义。

最早的 WGAN 用 weight clipping：

```python
for p in D.parameters():
    p.data.clamp_(-0.01, 0.01)
```

它简单但粗暴，容易限制 critic 表达能力。

WGAN-GP 改用 gradient penalty，直接约束 critic 对输入的梯度范数：

$$
\lambda\mathbb{E}_{\hat{x}}\left(\|\nabla_{\hat{x}}D(\hat{x})\|_2-1\right)^2
$$

其中 $\hat{x}$ 是真实样本和生成样本之间的插值点。

代码示意：

```python
def gradient_penalty(D: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    eps = torch.rand(real.size(0), 1, device=real.device)
    while eps.dim() < real.dim():
        eps = eps.unsqueeze(-1)
    interp = eps * real + (1 - eps) * fake
    interp.requires_grad_(True)

    score = D(interp)
    grad = torch.autograd.grad(
        outputs=score.sum(),
        inputs=interp,
        create_graph=True,
    )[0]
    grad = grad.view(grad.size(0), -1)
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


fake = G(z)
loss_d = -(D(real).mean() - D(fake.detach()).mean())
gp = gradient_penalty(D, real, fake.detach())
loss_d = loss_d + 10.0 * gp
```

WGAN-GP 的核心不是多加一个经验项，而是让 critic 的距离估计更可信。

---

## 五、CycleGAN：没有成对数据时如何做域迁移

WGAN 解决的是训练稳定性。CycleGAN 解决的是另一类实际问题：图像到图像任务常常拿不到 paired data。

比如我们想做：

```text
horse -> zebra
summer -> winter
photo -> painting
```

理想情况下，我们希望有成对样本：

```text
同一匹马的 horse 图 + 对应 zebra 图
同一场景的 summer 图 + 对应 winter 图
```

但这类数据很难收集。CycleGAN 的思路是使用 unpaired data：只需要一批 horse 图和一批 zebra 图，不要求一一对应。

它使用两个生成器：

```text
G_AB: domain A -> domain B
G_BA: domain B -> domain A
```

两个判别器：

```text
D_A: 判断 A 域真假
D_B: 判断 B 域真假
```

关键是循环一致性：

$$
x_A \rightarrow G_{AB}(x_A) \rightarrow G_{BA}(G_{AB}(x_A)) \approx x_A
$$

$$
x_B \rightarrow G_{BA}(x_B) \rightarrow G_{AB}(G_{BA}(x_B)) \approx x_B
$$

循环一致性的含义是：从 A 域变到 B 域以后，再变回 A 域，应该还能恢复原图的主体内容。引入它是必要的，因为无配对数据没有逐像素真值；如果只有对抗损失，模型只需要生成“像 B 域”的图，不一定保留原图语义。

CycleGAN 的 loss 通常包括：

$$
\mathcal{L}=\mathcal{L}_{GAN}^{A}+\mathcal{L}_{GAN}^{B}
+\lambda \mathcal{L}_{cycle}
$$

其中：

$$
\mathcal{L}_{cycle}=
\|G_{BA}(G_{AB}(x_A))-x_A\|_1+
\|G_{AB}(G_{BA}(x_B))-x_B\|_1
$$

数据流：

```text
A image
-> G_AB
-> fake B
-> D_B checks if it looks like B
-> G_BA
-> reconstructed A
-> cycle loss with original A
```

CycleGAN 的意义在于，它用循环一致性约束替代了难以获得的成对监督。它不能凭空保证语义完全正确，但它给了无配对域迁移一个可训练的结构。

---

## 六、GAN 系列任务的输入、输出和 loss 差异

把 GAN、WGAN、CycleGAN 放在一起看，它们面对的生成任务不同。

| 任务 | 输入 | 输出 | 数据要求 | 主要 loss |
| --- | --- | --- | --- | --- |
| 无条件生成 | 噪声 $z$ | 新图像 | 真实图像集合 | adversarial loss |
| 条件生成 | 条件 $c$ + 噪声 | 符合条件的图像 | 条件-图像数据 | adversarial + condition loss |
| 图像恢复 | 退化图像 | 清晰图像 | 常需成对数据 | $L_1/L_2$ + perceptual + adversarial |
| paired 图像翻译 | 源域图像 | 目标域图像 | 成对数据 | reconstruction + adversarial |
| unpaired 域迁移 | A 域图像/B 域图像 | 风格转换图像 | 不需要一一配对 | adversarial + cycle consistency |

这张表说明一个关键点：生成模型不是一种任务，GAN 也不是一种 loss 打天下。不同任务的输入输出不同，监督形式也必须调整。

---

## 七、WGAN 和 CycleGAN 各自解决了什么

WGAN 解决的是“训练信号是否稳定”。它把真假分类改成 Wasserstein 距离估计，让生成器更容易获得连续梯度。

CycleGAN 解决的是“监督数据是否可得”。它用两个方向的生成器和循环一致性，让没有成对样本的域迁移变得可训练。

它们都没有推翻 GAN 的基本思想：生成器负责产生样本，判别器或 critic 负责提供真实分布反馈。区别在于，WGAN 改的是分布距离信号，CycleGAN 改的是任务监督结构。

---

## 八、把 WGAN 放回生成主线上看

GAN 让生成模型进入对抗学习，WGAN 让对抗学习更接近稳定的分布距离优化，CycleGAN 则把 GAN 推进到无配对图像翻译任务。

但这条路线仍然有共同代价：训练依赖博弈。只要有生成器和判别器的动态对抗，就会存在平衡、稳定性和模式覆盖问题。

下一篇 Diffusion 会换一条路：不再靠判别器博弈，而是把生成过程拆成多步去噪，用明确的监督目标训练一个去噪模型。
