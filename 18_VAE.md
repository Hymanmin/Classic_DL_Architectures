# 为什么潜空间需要概率约束：从 Autoencoder 走向 VAE
> 深度学习经典网络系列 18  

上一篇 Autoencoder 已经建立了生成模型的第一层结构语言：

```text
encoder -> latent space -> decoder
```

它说明高维样本可以被压缩成 latent code，再由 decoder 复原。但普通 Autoencoder 仍然有一个关键问题：它只保证训练样本能重建，不保证潜空间规整、连续、可采样。

VAE，也就是 Variational Autoencoder，变分自编码器，正是为了解决这个问题而出现的。它把 Autoencoder 中确定的 latent code 改成带概率意义的 latent distribution，并用 KL 散度把潜空间拉向一个可采样的先验分布。

和 Autoencoder 不同，VAE 的设计不只是“看起来合理”的结构改造，而是来自潜变量概率模型。它先假设样本由一个不可见的潜变量 $z$ 生成，再用神经网络去近似这个概率过程。

---

## 一、普通 Autoencoder 的问题在哪里

普通 Autoencoder 的数据流是：

```text
x -> encoder -> z -> decoder -> x_hat
```

它学习的是：

$$
z=f_\phi(x),\qquad \hat{x}=g_\theta(z)
$$

训练目标通常只有重建损失：

$$
\mathcal{L}_{recon}=\|x-\hat{x}\|_1
$$

或者：

$$
\mathcal{L}_{recon}=\|x-\hat{x}\|_2^2
$$

这个目标能让模型学会压缩和复原，但没有约束 $z$ 应该如何分布。

这意味着 latent space 可能是不规整的。训练样本对应的 latent code 可能散落在一些孤立区域，中间有很多空洞。decoder 对训练样本附近的 $z$ 很熟悉，但对随机采样出来的 $z$ 未必知道该生成什么。

所以普通 Autoencoder 的问题可以概括为：

> **会重建，不等于会采样。**

VAE 的目标，就是让 Autoencoder 的潜空间获得概率结构。

---

## 二、VAE 的核心改造：编码的不是点，而是分布

普通 Autoencoder 的 encoder 输出一个确定向量：

$$
z=f_\phi(x)
$$

VAE 的 encoder 输出一个分布：

$$
q_\phi(z|x)
$$

这里的 $q_\phi(z|x)$ 叫近似后验。后验的意思是：已经看到样本 $x$ 之后，反推它可能来自哪些潜变量 $z$。因为真实后验 $p_\theta(z|x)$ 通常难以直接计算，所以用一个神经网络参数化的 $q_\phi(z|x)$ 去近似它。

最常见的设定是高斯分布：

$$
q_\phi(z|x)=\mathcal{N}(\mu(x),\sigma^2(x)I)
$$

也就是说，encoder 不再输出一个 `z`，而是输出：

```text
mu, logvar
```

其中 `mu` 表示均值，`logvar` 表示方差的对数。

数据流变成：

```text
x
-> encoder
-> mu, logvar
-> sample z
-> decoder
-> x_hat
```

这样，每个样本不再对应潜空间里的一个孤立点，而是对应一个局部概率区域。

---

## 三、为什么要让潜空间接近标准高斯

VAE 假设生成过程是：

```text
z ~ p(z)
x ~ p_theta(x | z)
```

其中先验通常取标准高斯：

$$
p(z)=\mathcal{N}(0,I)
$$

先验的意思是：在还没有看到具体样本 $x$ 之前，先规定潜变量 $z$ 应该来自哪个分布。选择标准高斯不是因为真实世界一定高斯，而是因为它容易采样、容易计算，并且能给潜空间一个连续、规整的坐标系统。

这个假设对应一个完整的生成模型：

$$
p_\theta(x)=\int p_\theta(x|z)p(z)\,dz
$$

这句话很重要。它表示：一个样本 $x$ 的概率，不是由某一个固定 latent code 决定，而是把所有可能的 $z$ 都考虑进来。$p(z)$ 负责规定“从哪里采样”，$p_\theta(x|z)$ 负责规定“给定潜变量后，样本如何生成”。在网络结构上，decoder 就是在参数化 $p_\theta(x|z)$。

这个设定非常关键。因为如果训练后潜空间整体接近标准高斯，那么生成时就可以直接采样：

```text
z ~ N(0, I)
-> decoder
-> generated sample
```

训练时我们看到的是 $x$，但不知道它背后的真实 $z$。所以 VAE 用 encoder 学一个近似后验：

$$
q_\phi(z|x)\approx p_\theta(z|x)
$$

这就是 Variational 的含义：真实后验难算，用一个可学习的分布去近似它。

这一步也解释了 encoder 的概率意义。普通 Autoencoder 的 encoder 是确定映射 $z=f_\phi(x)$；VAE 的 encoder 则是在学习近似后验 $q_\phi(z|x)$，也就是“看到样本 $x$ 后，它可能来自哪些潜变量”。所以 encoder 输出 `mu, logvar` 不是实现技巧，而是概率模型在网络结构上的落点。

因此，VAE 的目标不只是重建，还要让每个样本编码出来的分布不要乱跑，而是整体靠近 $p(z)=\mathcal{N}(0,I)$。

---

## 四、VAE 的 loss：重建项 + KL 散度

VAE 的训练目标通常写成：

$$
\mathcal{L}_{VAE}
=\mathcal{L}_{recon}
+\beta D_{KL}(q_\phi(z|x)\|p(z))
$$

KL 散度用于衡量两个概率分布的差异。对两个离散分布 $P$ 和 $Q$，它的定义是：

$$
D_{KL}(P\|Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}
$$

连续分布时把求和换成积分。它不是对称距离，$D_{KL}(P\|Q)$ 和 $D_{KL}(Q\|P)$ 通常不一样。VAE 里引入 KL 的必要性在于：只靠重建项，encoder 可以把不同样本编码到任意孤立区域；加入 $D_{KL}(q_\phi(z|x)\|p(z))$ 后，每个样本的编码分布都会被拉向统一先验 $p(z)$，潜空间才更容易采样和插值。

它可以理解成最大化 ELBO 的负号形式。粗略推导思路如下。

我们真正想最大化的是样本似然：

$$
\log p_\theta(x)
$$

但 $p_\theta(x)=\int p_\theta(x|z)p(z)\,dz$ 通常难以直接计算，于是引入近似后验 $q_\phi(z|x)$，得到一个可优化的下界：

$$
\log p_\theta(x)
\ge
\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]
-D_{KL}(q_\phi(z|x)\|p(z))
$$

右边就是 ELBO，也就是 Evidence Lower Bound，证据下界。“证据”可以理解为观测样本 $x$ 的概率 $p_\theta(x)$；“下界”表示它不超过真实 $\log p_\theta(x)$，但更容易优化。把“最大化 ELBO”改写成“最小化负 ELBO”，就得到 VAE loss：

```text
negative reconstruction likelihood + KL regularization
```

如果把 $p_\theta(x|z)$ 设成高斯分布，负对数似然常常对应 MSE；如果把像素看成 Bernoulli 分布，负对数似然常常对应 BCE。也就是说，重建 loss 不是随便加的，它来自对 decoder 输出分布形式的假设。

直观上，这个目标包含两个力。

第一，重建项：

$$
\mathcal{L}_{recon}
$$

它要求 decoder 从 $z$ 还原出的 $\hat{x}$ 接近输入 $x$。

第二，KL 项：

$$
D_{KL}(q_\phi(z|x)\|p(z))
$$

它要求 encoder 输出的潜变量分布接近标准高斯先验。

如果：

$$
q_\phi(z|x)=\mathcal{N}(\mu,\sigma^2I),\qquad p(z)=\mathcal{N}(0,I)
$$

KL 有闭式形式：

$$
D_{KL}
=-\frac{1}{2}\sum_i(1+\log\sigma_i^2-\mu_i^2-\sigma_i^2)
$$

这个 loss 的权衡很重要：

- 重建项希望 $z$ 尽量保留样本细节；
- KL 项希望潜空间规整、连续、可采样。

如果 KL 太弱，模型更像普通 Autoencoder，潜空间仍然不规整；如果 KL 太强，潜变量携带的信息不足，重建质量会下降。

所以 VAE 的理论假设和网络结构可以一一对应：

```text
p(z)              -> 标准高斯先验，提供采样入口
q_phi(z | x)      -> encoder 输出 mu/logvar，近似后验
p_theta(x | z)    -> decoder，定义给定 z 后如何生成 x
ELBO              -> 重建项 + KL 项
reparameterization -> 让从 q_phi(z|x) 采样仍可反向传播
```

---

## 五、重参数化技巧：采样为什么还能反向传播

VAE 需要从 $q_\phi(z|x)$ 采样，但直接采样会让梯度很难回传到 encoder。

重参数化技巧把采样改写成：

$$
z=\mu+\sigma\odot\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I)
$$

随机性来自 $\epsilon$，而 $\mu$ 和 $\sigma$ 仍然在可微路径上。

数据流是：

```text
x
-> encoder
-> mu, logvar
-> std = exp(0.5 * logvar)
-> eps ~ N(0, I)
-> z = mu + std * eps
-> decoder
-> x_hat
```

这一步让 VAE 可以端到端训练。

---

## 六、VAE 的网络结构和代码

下面是一个极简 VAE：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, input_dim: int = 784, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, input_dim),
            nn.Sigmoid(),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar


def vae_loss(x_hat: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor):
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon + kl, recon, kl
```

这里：

- `encoder` 提取中间特征；
- `mu` 和 `logvar` 定义 $q_\phi(z|x)$；
- `reparameterize` 实现可微采样；
- `decoder` 从 $z$ 重建样本；
- `vae_loss` 同时包含重建项和 KL 项。

生成时不再需要输入真实样本：

```python
z = torch.randn(16, latent_dim)
samples = vae.decoder(z)
```

这一步能成立，是因为训练时 KL 项把潜空间拉向了标准高斯。

---

## 七、VAE 解决了什么，又留下了什么问题

VAE 解决了普通 Autoencoder 的核心短板：潜空间不再只是训练样本的压缩坐标，而是被约束成接近先验分布的可采样空间。

它的合理性来自三个概率假设。

第一，真实样本可以看作由低维潜变量生成。  
这延续了 Autoencoder 的低维结构假设，但 VAE 把它写成了 $p_\theta(x|z)p(z)$，因此模型不再只是学习“压缩再复原”，而是在学习一个可采样的潜变量生成过程。

第二，先验 $p(z)$ 可以选成简单分布。  
标准高斯方便采样和计算 KL，但也意味着潜空间被强行拉向一个比较简单的形状。真实数据如果需要更复杂的潜空间结构，简单高斯先验可能会限制表达能力。

第三，后验可以用一个简单族近似。  
常见 VAE 使用对角高斯 $q_\phi(z|x)=\mathcal{N}(\mu,\sigma^2I)$。这让训练稳定、计算方便，但也限制了后验形状，难以表达复杂相关性和多峰结构。

它的优势包括：

- 训练稳定，不依赖对抗博弈；
- 有清晰概率解释；
- 支持潜空间插值、采样和表示学习；
- 可以用于异常检测、缺失补全、表示压缩等任务。

但它也留下明显问题：

- 重建损失容易鼓励平均化输出；
- KL 约束会限制潜变量携带的信息；
- 简单高斯先验和对角高斯后验会限制分布表达能力；
- decoder 太强时，可能出现 posterior collapse，也就是模型忽略 $z$；
- 图像生成结果往往不如 GAN 锐利；
- 高质量复杂图像生成能力有限。

这就自然引出下一篇 GAN。VAE 让生成模型有了规整潜空间，但真实感监督仍然偏弱；GAN 要解决的，就是如何用一个可学习判别器提供更强的真实感反馈。

---

## 八、把 VAE 放回生成主线上看

Autoencoder 建立了：

```text
encoder -> latent space -> decoder
```

VAE 在这个结构上增加了概率约束：

```text
encoder -> latent distribution -> sampling -> decoder
```

它把确定的 latent code 改成 latent distribution，并用 KL 散度让潜空间接近标准高斯。这样，生成模型就有了一个可采样的潜变量入口。

沿着这条主线往后看：

```text
Autoencoder: 压缩与重建
VAE: 潜变量概率建模与可采样生成
GAN: 用判别器补足真实感监督
Diffusion: 用多步去噪获得稳定高质量生成
```

所以，VAE 是生成模型主线里承上启下的一步。它解决了“从哪里采样”的问题；GAN 和 Diffusion 则会继续追问“如何让生成结果更真实、更稳定、更可控”。
