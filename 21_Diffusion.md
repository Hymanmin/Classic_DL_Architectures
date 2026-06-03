# 为什么 Diffusion 会成为现代生成模型主线：把逐步去噪和任务适配讲清楚
> 深度学习经典网络系列 21  

Autoencoder 先建立“编码到潜空间再解码”的结构，VAE 进一步把潜空间变成可采样的概率分布；GAN 和 WGAN 又证明了对抗学习可以生成高质量图像，也暴露了训练不稳定、模式崩塌、博弈平衡难这些问题。CycleGAN 进一步说明，生成模型还能处理无配对域迁移。

Diffusion 走了另一条路。它不再训练一个生成器去骗过判别器，而是把生成问题拆成许多小的去噪任务：先把真实图像逐步加噪，再训练网络学习如何把噪声一步步去掉。

这条路线的核心优势是训练目标更稳定。它的代价也很明确：推理通常需要多步采样，速度和计算成本更高。

Diffusion 的设计不是单纯的工程直觉，而是有明确概率过程：前向过程 $q$ 固定地把数据变成噪声，反向过程 $p_\theta$ 学习把噪声还原成数据。网络训练的噪声预测 loss，是这个概率建模目标在常见 DDPM 设定下的简化形式。

![Diffusion 结构图](./images/diffusion_architecture.svg)

---

## 一、先把 VAE、GAN、Diffusion 放在同一张图里

生成模型可以面对很多任务，但核心问题都是：如何学习数据分布，并根据输入条件生成合理样本。

前面几篇已经分别讲过 Autoencoder、VAE、GAN 和 WGAN/CycleGAN。这里先用一张表把它们和 Diffusion 的位置重新对齐，后面再重点展开 Diffusion。

| 模型 | 输入 | 输出 | 核心训练目标 | 典型特点 |
| --- | --- | --- | --- | --- |
| GAN | 噪声/条件 | 一步生成样本 | 对抗损失 | 图像锐利，但训练不稳定 |
| VAE | 样本 $x$ 编码到潜变量 $z$ | 重建样本/采样样本 | 重建损失 + KL 散度 | 潜空间规整，但结果可能偏平滑 |
| Diffusion | 带噪样本 $x_t$ + 时间步 $t$ | 噪声或干净样本估计 | 去噪 MSE/变体目标 | 训练稳定，采样较慢 |

GAN 的闭环是：

```text
z -> generator -> fake x
real/fake x -> discriminator -> adversarial loss
```

Diffusion 的闭环是：

```text
x0 + noise -> xt
xt, t -> denoiser -> predicted noise
MSE(predicted noise, true noise)
```

也就是说，Diffusion 把生成训练变成了大量带监督的去噪回归问题。

---

## 二、生成任务之间到底有什么区别

Diffusion 可以用于很多任务，但这些任务的输入、输出和 loss 不一样。

### 1. 无条件图像生成

输入是随机噪声，输出是一张新图：

```text
noise -> generated image
```

训练时模型只学习真实图像分布，不依赖类别、文本或参考图。loss 通常是噪声预测 MSE。

### 2. 条件图像生成

输入包含条件，比如类别、文本、布局、语义图：

```text
noise + condition -> generated image
```

文生图就是典型条件生成。文本条件通常通过 cross-attention 注入 U-Net 或 Transformer 去噪器。

cross-attention 的作用是让图像特征主动查询文本 token，从而决定当前去噪过程应该遵守哪些语义。引入它是因为文本和图像不是同一种数据形态，不能简单拼接；注意力机制可以在每个空间位置动态选择相关文本信息。

### 3. 图像恢复

输入是一张退化图像，输出是恢复图像：

```text
low-res / noisy / masked image -> restored image
```

超分辨率、去噪、去模糊、图像修复都属于这一类。loss 可以包含 diffusion 去噪目标，也可以额外加入 $L_1/L_2$、感知损失或条件一致性约束。

### 4. 图像编辑和域迁移

输入是一张原图和编辑条件，输出是修改后的图：

```text
source image + edit condition -> edited image
```

比如把白天变夜晚、改变风格、替换局部物体。和 CycleGAN 相比，Diffusion 通常通过条件控制、反演、mask、文本引导等方式完成编辑，不一定依赖两个判别器和循环一致性。

这里的反演指把一张已有图像映射回 Diffusion 的噪声轨迹或潜变量表示，使模型能够在保留原图主体的基础上继续编辑。mask 则指定只修改局部区域。它们被引入，是因为编辑任务通常不是从零生成，而是在已有图像上做受控修改。

这说明生成模型不是一个单一任务。必须先看清输入是什么、输出是什么、监督来自哪里，再决定 loss 和结构。

---

## 三、Diffusion 的前向加噪：把真实图像变成噪声

Diffusion 的前向过程从真实样本 $x_0$ 出发，逐步加入高斯噪声：

$$
q(x_t|x_{t-1})=\mathcal{N}(\sqrt{1-\beta_t}x_{t-1},\beta_t I)
$$

经过足够多步后，$x_T$ 会接近标准高斯噪声。

每一步加多少噪声由噪声日程决定。噪声日程就是一组 $\beta_t$ 或 $\bar{\alpha}_t$ 的取值安排，它控制图像从清晰到纯噪声的速度。引入它的必要性在于：如果加噪太快，反向去噪太难；如果加噪太慢，训练和采样成本又会变高。

工程上更常用闭式采样：

$$
x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon
$$

其中：

- $x_0$ 是干净图像；
- $\epsilon\sim\mathcal{N}(0,I)$ 是真实加入的噪声；
- $t$ 是随机采样的时间步；
- $\bar{\alpha}_t$ 由噪声日程决定。

这意味着训练时不需要真的一步步加噪。随机抽一个 $t$，就能直接构造对应噪声强度的 $x_t$。

从完整概率过程看，前向加噪是一个固定 Markov chain：

$$
q(x_{1:T}|x_0)=\prod_{t=1}^{T}q(x_t|x_{t-1})
$$

Markov chain 的意思是：当前状态只依赖上一步状态，不需要依赖更早的历史。这里 $x_t$ 只由 $x_{t-1}$ 加噪得到。$q$ 没有可学习参数，它的作用是人为设计一条从真实数据到标准高斯噪声的路径。这个假设的合理性在于：直接从噪声一步生成图像很难，但如果每一步只改变一点点，那么反向学习就可以被拆成许多局部去噪问题。

数据流：

```text
clean image x0
-> sample timestep t
-> sample noise epsilon
-> construct noisy image xt
```

---

## 四、Diffusion 的反向去噪：训练时间条件去噪器

反向过程要学习的是：

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}|x_t)
$$

其中 $p(x_T)$ 通常是标准高斯，$p_\theta(x_{t-1}|x_t)$ 由神经网络参数化。常见 DDPM 会把反向条件分布也设成高斯：

$$
p_\theta(x_{t-1}|x_t)=\mathcal{N}(\mu_\theta(x_t,t),\Sigma_\theta(x_t,t))
$$

因此，去噪网络不是随便预测一个图像，而是在学习反向高斯分布的均值或等价参数。

模型训练目标通常是预测噪声：

$$
\epsilon_\theta(x_t,t)
$$

loss 是：

$$
\mathcal{L}_{simple}
=\mathbb{E}_{x_0,\epsilon,t}
\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2
$$

含义是：给模型一张第 $t$ 步的带噪图 $x_t$，再告诉它当前时间步 $t$，让它预测这一步里面的噪声 $\epsilon$。

为什么这个 loss 合理？因为监督对象非常明确。GAN 的判别信号来自博弈，可能不稳定；Diffusion 的每个训练样本都有真实噪声作为回归目标。

从理论上看，DDPM 的训练目标来自最大化数据似然的变分下界。完整 ELBO 包含多个 KL 项，用来约束每一步反向分布接近真实后验：

$$
q(x_{t-1}|x_t,x_0)
$$

在固定方差和特定参数化下，很多项可以化简成预测噪声的 MSE。于是网络输出 $\epsilon_\theta(x_t,t)$，再通过闭式关系间接得到反向过程需要的均值 $\mu_\theta(x_t,t)$。这就是“预测噪声”与“学习反向概率过程”之间的对应关系。

这里再次出现的 KL 项，和 VAE 中的作用类似：衡量两个条件分布的差异。VAE 用 KL 约束 $q_\phi(z|x)$ 接近 $p(z)$；DDPM 用一系列 KL 项约束模型学到的反向转移 $p_\theta(x_{t-1}|x_t)$ 接近真实可计算的后验 $q(x_{t-1}|x_t,x_0)$。

训练数据流：

```text
x0
-> add noise to get xt
-> denoiser(xt, t)
-> predicted epsilon
-> MSE with true epsilon
```

推理数据流：

```text
xT ~ Gaussian noise
-> denoise step T
-> denoise step T-1
-> ...
-> x0 generated image
```

也就是说，训练时学局部去噪，推理时把局部去噪串成完整生成过程。

---

## 五、网络结构：为什么常用 U-Net、时间嵌入和条件注意力

很多图像 Diffusion 使用 U-Net 作为去噪器。原因很直接：去噪既需要局部纹理，也需要全局结构。U-Net 的多尺度编码、解码和跳连很适合这类任务。

基本输入是：

```text
noisy image xt
timestep embedding t
optional condition c
```

输出是：

```text
predicted noise epsilon
```

时间步嵌入很关键。同样一张图，在早期大噪声阶段和后期小噪声阶段，需要做的事情完全不同。模型必须知道当前处于哪个噪声级别。

条件生成时，条件可以这样注入：

- 类别条件：通过 embedding 加到时间嵌入或特征中；
- 文本条件：通过 cross-attention 让图像特征查询文本 token；
- 图像条件：把低清图、mask、边缘图、深度图等作为额外输入通道或条件特征。

数据流可以写成：

```text
xt
-> U-Net down blocks
-> middle blocks with timestep / condition
-> U-Net up blocks with skip connections
-> predicted noise
```

![GAN 与 Diffusion 对比图](./images/gan_vs_diffusion_comparison.svg)

---

## 六、主流 Diffusion 路线：DDPM、DDIM、Latent Diffusion 和 DiT

讲完基础加噪和去噪以后，还需要把几个主流名字放清楚。

### 1. DDPM：现代扩散模型的基础形式

DDPM 全称是 Denoising Diffusion Probabilistic Models。它把前向加噪和反向去噪写成明确的概率过程，是很多图像 Diffusion 的基础框架。

DDPM 的典型特点是：

- 前向过程固定，不需要学习；
- 反向过程由神经网络学习；
- 常用 U-Net 预测噪声 $\epsilon$；
- 训练目标通常是噪声预测 MSE；
- 采样时从高斯噪声开始，多步迭代去噪。

DDPM 的关键假设可以概括为三点。

第一，加噪过程用高斯 Markov chain 表示。  
这让 $q(x_t|x_0)$ 可以闭式采样，也让训练数据构造非常稳定。

第二，反向每一步也近似为高斯条件分布。  
当步长足够小、噪声日程设计合理时，这个近似更容易成立；如果采样步数大幅减少，就需要 DDIM、蒸馏或更强采样器来补偿。

第三，神经网络预测噪声、干净样本或 score，本质上都是在给反向分布提供参数。  
这解释了为什么 U-Net、DiT 等不同主干都可以用于 Diffusion：主干可以变，但它们承担的概率角色都是时间条件去噪器。

数据流可以写成：

```text
training:
x0 -> sample t -> add noise -> xt
xt, t -> U-Net -> predicted epsilon
MSE(predicted epsilon, true epsilon)

sampling:
xT ~ N(0, I)
-> reverse step T
-> reverse step T-1
-> ...
-> generated x0
```

DDPM 的优点是训练稳定、生成质量高；缺点是采样步数多，推理慢。

### 2. DDIM：减少采样步数

DDIM 可以理解为一种更快的采样路线。它不改变基础训练目标，重点改采样过程，让模型可以用更少步数从噪声走到图像。

DDPM 更像随机逐步去噪，DDIM 则提供了确定性或半确定性的采样路径。工程上，它的重要性在于：不必训练一个全新模型，就可以显著减少采样步数。

也就是说，DDIM 引入的必要性主要来自推理效率。DDPM 质量高但采样慢，DDIM 试图在尽量保持质量的同时减少反向步数。

### 3. Score-based / SDE 路线：从分数函数理解去噪

另一条相关路线是 score-based generative modeling。它学习的是数据分布对输入的梯度，也就是 score：

$$
\nabla_x \log p_t(x)
$$

score 的定义就是对数概率密度关于输入的梯度。直观上，score 告诉模型“当前带噪样本应该往哪个方向移动，才更像真实数据”。引入它的必要性在于：有时我们不直接建模概率密度 $p(x)$，但可以学习它的梯度方向，再沿着这个方向把噪声样本推回高概率区域。

SDE 是 stochastic differential equation，随机微分方程。它可以把离散的多步加噪、去噪过程推广到连续时间。对初学者来说，可以先把它理解成 Diffusion 的连续时间数学表达；核心思想仍然是学习如何从噪声分布回到数据分布。

### 4. Latent Diffusion / Stable Diffusion：在潜空间里扩散

像素空间 Diffusion 成本很高。Latent Diffusion 的思路是先训练一个自编码器，把图像压缩到潜空间：

```text
image x
-> encoder
-> latent z
```

然后在潜空间里做扩散：

```text
latent z_t + condition
-> denoising U-Net
-> predicted noise
```

最后再用 decoder 把潜变量还原成图像：

```text
denoised latent z0
-> decoder
-> image
```

Stable Diffusion 就是 Latent Diffusion 的代表。它的关键优势是显著降低计算成本，并且可以通过文本 encoder 和 cross-attention 注入文本条件。

### 5. DiT：用 Transformer 替代 U-Net 去噪器

传统图像 Diffusion 常用 U-Net 作为 denoiser。DiT，也就是 Diffusion Transformer，则尝试用 Transformer 作为去噪主干。

它通常把图像或潜变量切成 patch token，再让 Transformer 根据时间步和条件信息预测噪声。这个方向和前面的 ViT、Transformer 主线自然连上：当输入可以 token 化以后，去噪器也不一定必须是卷积 U-Net。

DiT 被引入的合理性在于：大规模视觉模型越来越多地使用 token 表示和 Transformer 主干。如果图像潜变量可以切成 token，那么去噪任务也可以交给 Transformer 处理，从而更好利用大模型扩展规律。

### 6. ControlNet 等条件控制网络

实际应用中，生成不只是“给一句话出图”，还常常需要精确控制姿态、边缘、深度、布局和局部区域。ControlNet 的思路是给预训练 Diffusion 增加额外条件分支，让模型在保持原有生成能力的同时接受更强结构控制。

这类方法说明 Diffusion 的强项不只是高质量生成，更在于它很容易接入各种条件，形成可控生成系统。

ControlNet 的必要性来自“文本条件不够精确”。一句话可以描述语义，但很难精确指定人物姿态、线稿边缘或深度布局。额外条件分支可以把这些结构信息稳定注入去噪网络。

---

## 七、从结构到代码：噪声预测 loss 如何实现

下面是一个简化版噪声预测流程：

```python
import torch
import torch.nn as nn


class TinyDenoiser(nn.Module):
    def __init__(self, channels: int = 3, hidden: int = 64) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.net = nn.Sequential(
            nn.Conv2d(channels + hidden, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 3, padding=1),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_embed = self.time_mlp(t[:, None].float() / 1000.0)
        t_map = t_embed[:, :, None, None].expand(-1, -1, x_t.size(2), x_t.size(3))
        x = torch.cat([x_t, t_map], dim=1)
        return self.net(x)


def add_noise(x0: torch.Tensor, alpha_bar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    noise = torch.randn_like(x0)
    x_t = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise
    return x_t, noise


model = TinyDenoiser()
mse = nn.MSELoss()

x0 = torch.randn(4, 3, 64, 64)
t = torch.randint(0, 1000, (4,))
alpha_bar = torch.rand(4, 1, 1, 1)

x_t, noise = add_noise(x0, alpha_bar)
pred_noise = model(x_t, t)
loss = mse(pred_noise, noise)
```

这里：

- `add_noise` 对应闭式加噪；
- `model(x_t, t)` 对应时间条件去噪器；
- `loss = mse(pred_noise, noise)` 对应噪声预测目标；
- `GroupNorm` 适合小 batch、高分辨率、多噪声级别的训练设置。

真实 Diffusion 模型会使用更复杂的 U-Net、噪声日程、采样器和条件模块，但训练闭环就是这几步。

---

## 八、Diffusion 和 GAN/VAE 在任务上的取舍

如果任务强调锐利图像且推理速度非常重要，GAN 仍然有优势。比如一些实时图像增强、特定域图像生成，GAN 的一步生成很有吸引力。

如果任务强调规整潜空间、可解释采样和概率建模，VAE 更自然。它适合学习连续潜变量表示，但图像细节可能不如 GAN 或 Diffusion 锐利。

如果任务强调复杂条件控制、模式覆盖和训练稳定性，Diffusion 往往更强。文生图、图像编辑、修复、超分辨率都能自然写成条件去噪。

这些取舍来自各自的理论假设。

VAE 显式建模 $p(z)$、$q_\phi(z|x)$ 和 $p_\theta(x|z)$，所以潜空间规整、训练稳定，但简单先验和重建似然会限制细节真实感。

GAN 用隐式生成器和判别器匹配分布，不需要写出似然，视觉结果可以很锐利，但博弈训练导致不稳定和 mode collapse 风险。

Diffusion 用固定前向噪声链和可学习反向链建模分布，把生成拆成许多有监督去噪问题，所以模式覆盖和训练稳定性更好；局限是采样链长、计算成本高，并且质量强依赖噪声日程、采样器和条件注入方式。

差异可以再次概括为：

| 任务需求 | 更常见路线 | 原因 |
| --- | --- | --- |
| 高速一步生成 | GAN | 推理只需一次前向 |
| 潜空间规整 | VAE | encoder-decoder + KL 约束 |
| 文本条件高质量生成 | Diffusion | 条件去噪稳定，易接 cross-attention |
| 无配对域迁移 | CycleGAN | cycle consistency 规避 paired data |
| 图像恢复 | Diffusion/GAN | Diffusion 稳定，GAN 增强真实感 |

---

## 九、Diffusion 的优势和代价

Diffusion 的优势很明确。

第一，训练目标稳定。每一步都有明确噪声监督，不依赖判别器博弈。

第二，分布覆盖通常更好。它不容易像 GAN 那样只学少数模式。

第三，条件控制自然。文本、类别、图像、mask、深度图都可以作为条件进入去噪器。

第四，生成质量上限高。多步去噪给了模型逐步修正全局布局和局部细节的机会。

它的代价也很明显。

- 采样通常较慢，需要多步迭代；
- 训练和推理计算成本高；
- 高质量模型依赖强主干、大数据和复杂采样策略；
- 条件控制越复杂，显存和算力需求越高。

DDIM、蒸馏、少步采样、一致性模型等后续工作，本质上都在解决 Diffusion 最大的工程代价：采样慢。蒸馏是用一个更快的学生模型去模仿多步教师模型；一致性模型则希望模型在不同噪声级别上的预测保持一致，从而减少采样步数。Latent Diffusion 则从另一个方向降低成本：不在高维像素空间里直接扩散，而是在压缩后的潜空间中扩散。

---

## 十、把 Diffusion 放回生成主线上看

GAN 把生成任务从像素重建推进到对抗学习，WGAN 让对抗信号更接近分布距离，CycleGAN 让无配对域迁移成为可能。

Diffusion 则换了一种问题表达：不再问“怎么骗过判别器”，而是问“能不能把生成拆成一串稳定的去噪监督”。

这就是它成为现代生成模型主线的重要原因。它在训练稳定性、条件控制和复杂分布覆盖之间取得了很好的平衡。代价是采样过程更长、计算成本更高。

到这里，生成模型主线也就形成了一条清晰路径：

```text
VAE: 重建 + 潜变量概率建模
GAN: 对抗学习逼近真实分布
WGAN/CycleGAN: 稳定训练与无配对迁移
Diffusion: 多步去噪重写生成过程
```

这些模型不是互相完全替代，而是在不同任务、不同监督条件和不同工程约束下，给出了不同的生成建模答案。
