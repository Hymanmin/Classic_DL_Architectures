# 为什么生成模型会先走向自编码：把 Autoencoder 与潜空间讲清楚
> 深度学习经典网络系列 17  

进入生成模型主线以后，问题从“给输入判一个类别”变成了“学习数据本身是如何分布的”。

分类、检测、分割都属于判别式任务。模型学习的是：

$$
p(y|x)
$$

也就是给定输入 $x$，预测标签、位置或像素类别。

生成式任务关心的是另一件事：

$$
p(x)
$$

也就是样本 $x$ 本身来自什么分布。学会这个分布以后，模型才有可能生成新的样本、补全缺失内容、恢复退化图像，或者在样本之间做连续插值。

Autoencoder 是进入生成模型主线时非常自然的第一步。它不直接解决所有生成问题，但它提出了一个关键结构思想：

> **高维数据也许可以先压缩到一个低维潜空间，再从这个潜空间复原。**

注意，这一步更多来自定性的结构推理，而不是一个完备的概率生成理论。Autoencoder 相信“真实数据集中在低维结构附近”，所以先学习一个压缩表示；但它还没有明确写出 $p(z)$、$p(x|z)$ 或 $p(x)$。这也是它和后面 VAE、Diffusion 的重要区别。

---

## 一、生成式任务为什么会引出潜空间

图像数据非常高维。比如一张 `256 x 256 x 3` 的图像，像素维度接近二十万。

但真实图像并不会填满这个高维空间。随机生成二十万个像素值，几乎不可能得到一张合理人脸、街景或动物图像。真实样本只占高维像素空间里非常小的一部分区域。

这背后有一个重要假设：真实数据虽然在高维空间中表示，但它的有效变化因素可能低得多。

以人脸为例，像素很多，但真正控制图像变化的因素可能包括：

- 身份；
- 姿态；
- 表情；
- 光照；
- 发型；
- 年龄；
- 背景。

这些因素远少于像素数量。于是，一个合理想法是：如果能学到一个低维表示 $z$，让它保留样本的主要变化因素，再用一个网络从 $z$ 还原出图像，那么我们就找到了一个比像素空间更紧凑、更可操作的中间空间。

这个中间空间就叫 **latent space**，也就是潜空间。里面的向量 $z$ 通常叫 **latent code** 或潜变量表示。

从数学上看，可以把这个想法写成：

$$
z=f_\phi(x)
$$

$$
\hat{x}=g_\theta(z)
$$

其中 $f_\phi$ 是 encoder，$g_\theta$ 是 decoder。

---

## 二、为什么“先压缩再复原”是合理的

Autoencoder 的设计并不是随便把网络做成中间窄、两头宽。它的合理性来自几个具体判断。

第一，压缩会形成信息瓶颈。  
如果 $z$ 的维度明显小于输入 $x$，模型不能简单复制全部像素，只能保留对复原最有用的信息。这会迫使 encoder 学习样本的关键结构。

第二，复原提供了天然监督。  
很多数据没有人工标签，但每个样本都可以自己监督自己：输入是 $x$，目标仍然是 $x$。这使得 Autoencoder 可以在无标签数据上训练。

第三，潜空间便于操作。  
如果 $z$ 学得好，我们就可以在潜空间里做插值、聚类、压缩、异常检测，甚至尝试采样生成。

第四，生成任务需要一个入口。  
直接从像素空间采样太难，而从一个低维空间出发，再由 decoder 映射回图像空间，会更接近“从语义因素生成样本”的直觉。

数据流可以概括为：

```text
high-dimensional sample x
-> encoder compresses information
-> low-dimensional latent code z
-> decoder reconstructs sample
-> reconstructed sample x_hat
```

---

## 三、Autoencoder 的网络架构

Autoencoder 由两部分组成。

Encoder：

```text
x -> z
```

它负责把输入压缩成 latent code。

Decoder：

```text
z -> x_hat
```

它负责从 latent code 复原样本。

完整流程：

```text
x
-> encoder f_phi
-> latent code z
-> decoder g_theta
-> reconstructed x_hat
```

公式是：

$$
z=f_\phi(x)
$$

$$
\hat{x}=g_\theta(z)
$$

训练目标是让 $\hat{x}$ 接近 $x$：

$$
\mathcal{L}_{recon}=\|x-\hat{x}\|_2^2
$$

或者：

$$
\mathcal{L}_{recon}=\|x-\hat{x}\|_1
$$

如果输入是归一化到 `[0,1]` 的图像，也可以使用 BCE 形式的重建损失。

---

## 四、不同任务中的输入、输出和 loss

Autoencoder 可以用于很多任务，但不能只说“都用重建”。真正要看的是：输入是什么，目标输出是什么，loss 约束了模型学什么。

### 1. 表示学习

表示学习的训练输入和目标输出都是同一个样本：

```text
x -> z -> x_hat
```

对应公式是：

$$
z=f_\phi(x),\qquad \hat{x}=g_\theta(z),\qquad \mathcal{L}=\|x-\hat{x}\|
$$

这里真正想要的不是 $\hat{x}$，而是中间的 $z$。重建损失相当于一个约束：如果 $z$ 太差，decoder 就无法恢复 $x$，所以 $z$ 至少要保留样本的主要结构信息。

训练好以后，$z$ 可以用于：

- 图像检索：相似图像的 $z$ 距离应该更近；
- 聚类：同类样本可能在潜空间中聚到一起；
- 异常检测：异常样本可能重建误差更大，或者 latent code 落在稀疏区域。

这类任务通常不要求生成新样本，而是把 Autoencoder 当作无监督特征学习器。

### 2. 图像压缩

图像压缩的输入是原图 $x$，输出是重建图 $\hat{x}$，中间的 $z$ 就是学习出来的压缩码：

```text
image x
-> encoder
-> compact code z
-> decoder
-> reconstructed image x_hat
```

loss 通常是失真度量：

$$
\mathcal{L}_{distortion}=\|x-\hat{x}\|_1
$$

或：

$$
\mathcal{L}_{distortion}=\|x-\hat{x}\|_2^2
$$

如果希望压缩更强，可以减小 `latent_dim`，或者对 $z$ 加量化、稀疏约束、码率约束。此时任务目标不是“复原越好越好”这么简单，而是在压缩率和重建质量之间做权衡：

这里有三个常见概念。量化是把连续的 $z$ 映射成有限个离散码，方便存储和传输；稀疏约束是鼓励 $z$ 中只有少量维度被激活，让表示更紧凑；码率约束是限制编码结果需要多少 bit。它们被引入，是因为压缩任务不仅关心重建质量，还关心表示本身是否足够小、足够可存储。

```text
smaller z -> stronger compression -> higher reconstruction error
larger z  -> weaker compression  -> better reconstruction
```

### 3. 图像去噪

图像去噪的输入不是干净样本，而是退化样本。假设干净图是 $x$，噪声图是：

$$
\tilde{x}=x+\epsilon
$$

模型输入 $\tilde{x}$，目标输出 $x$：

```text
noisy image x_tilde
-> encoder-decoder
-> clean image x_hat
```

loss 写成：

$$
\mathcal{L}_{denoise}=\|x-\hat{x}\|
$$

这里的关键是监督目标变了：如果输入和目标都是噪声图，模型可以学会复制噪声；但目标是干净图时，模型必须从上下文中判断哪些结构是真实内容，哪些是噪声扰动。

这叫 Denoising Autoencoder。它不只是复制输入，而是学习从退化样本恢复真实样本。后面 Diffusion 的“逐步去噪”可以看作把这个思想推进成更完整的概率生成过程。

### 4. 缺失补全

缺失补全的输入通常是被 mask 的图像和 mask 本身。设 mask 为 $m$，可见区域为 $m\odot x$，模型要预测完整图像：

```text
masked image, mask
-> encoder-decoder
-> completed image x_hat
```

loss 可以只算缺失区域：

$$
\mathcal{L}_{hole}=\|(1-m)\odot(x-\hat{x})\|
$$

也可以同时约束可见区域和缺失区域：

$$
\mathcal{L}=\lambda_{hole}\mathcal{L}_{hole}+\lambda_{valid}\|m\odot(x-\hat{x})\|
$$

这已经接近后来的图像修复任务。需要注意的是，补全天然是多解问题。同一块缺失区域可能有很多合理答案，单纯的 $L_1/L_2$ 重建会鼓励模型输出平均答案，所以后来的 GAN 和 Diffusion 会更适合高真实感修复。

这说明 Autoencoder 不只是一个压缩模型，也是一种通用的“编码-解码”结构范式。

---

## 五、从结构到代码：一个最小 Autoencoder

下面是一个处理扁平图像向量的极简 Autoencoder：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int = 784, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


model = Autoencoder(input_dim=784, latent_dim=32)
x = torch.rand(16, 784)
x_hat, z = model(x)
loss = F.mse_loss(x_hat, x)
```

这段代码里：

- `encoder` 对应 $z=f_\phi(x)$；
- `latent_dim=32` 制造信息瓶颈；
- `decoder` 对应 $\hat{x}=g_\theta(z)$；
- `loss = F.mse_loss(x_hat, x)` 对应重建监督。

如果是图像任务，encoder/decoder 也常用卷积结构：

```text
image
-> Conv downsampling encoder
-> latent feature
-> ConvTranspose / upsampling decoder
-> reconstructed image
```

卷积版本更能利用图像的空间结构。

---

## 六、Autoencoder 的实现细节和常见选择

第一，latent 维度不能随便设。  
如果太大，模型可能只是近似复制输入，学不到紧凑表示；如果太小，重建质量会明显下降。表示学习通常希望 $z$ 足够紧凑，压缩任务会更关心码率，去噪和补全任务则不能把瓶颈压得过小，否则细节恢复会明显受损。

第二，decoder 输出激活要和数据范围匹配。  
如果图像归一化到 `[0,1]`，最后常用 `Sigmoid`；如果图像归一化到 `[-1,1]`，可以用 `Tanh`。

第三，重建损失会影响结果风格。  
$L_2$ 更偏向平均，可能更平滑；$L_1$ 往往比 $L_2$ 更能保留边缘。压缩任务可以接受一定平滑，但图像修复、超分辨率这类任务更重视纹理和边缘，常常会加入感知损失：

$$
\mathcal{L}_{perc}=\|\Phi(x)-\Phi(\hat{x})\|
$$

其中 $\Phi$ 是预训练网络提取的特征。它不只比较像素，还比较高层语义和纹理结构。

第四，结构要和数据类型匹配。  
扁平向量可以用 MLP，但图像更适合卷积 encoder-decoder，因为卷积能保留局部空间结构。补全任务通常还会把 mask 作为额外通道输入；去噪任务会在训练时主动构造噪声输入；压缩任务可能要在 $z$ 上加入量化模块。

第五，要避免模型只学恒等映射。  
如果 latent 维度太大、decoder 太强、训练目标又只是复制输入，Autoencoder 可能绕过真正的结构学习。常见做法包括减小瓶颈、加入噪声、随机 mask、稀疏约束，或者使用卷积下采样强制模型提取主要结构。

第六，不能只看重建效果。  
一个 Autoencoder 即使重建很好，latent space 也未必适合随机采样。因为训练目标没有要求潜空间服从某个已知分布。

这最后一点非常关键，也正是 VAE 出现的原因。

---

## 七、Autoencoder 为什么还不是完整生成模型

Autoencoder 已经有 encoder、latent、decoder，看起来离生成模型很近。但它仍然缺一个关键条件：潜空间必须可采样。

普通 Autoencoder 只保证训练样本：

```text
x -> z -> x_hat
```

能重建回来。它不保证任意采样的 $z$ 都能解码成合理样本。

比如训练集中两张人脸被编码到 $z_a$ 和 $z_b$。普通 Autoencoder 不关心 $z_a$ 和 $z_b$ 中间的区域是否合理，也不关心整个潜空间是否接近标准高斯。

所以随机采样：

```text
z ~ N(0, I)
-> decoder
```

未必能生成好图。

这就是 Autoencoder 和生成模型之间的关键差距：它学会了压缩和复原，但没有规定 latent code 应该如何分布。

从概率建模角度看，普通 Autoencoder 缺少三件事。

第一，它没有显式先验 $p(z)$。  
训练只告诉模型“这个 $x$ 应该被编码到某个 $z$”，没有告诉模型所有 $z$ 应该整体服从什么分布。因此训练完成后，我们并不知道应该从哪里采样 $z$。

第二，它没有显式条件分布 $p_\theta(x|z)$。  
decoder 通常只是一个确定映射：

$$
\hat{x}=g_\theta(z)
$$

它输出的是一个点估计，而不是“给定 $z$ 后，哪些 $x$ 都可能出现，以及概率各是多少”。所以它不能自然表达多种合理答案。

第三，它没有近似后验 $q_\phi(z|x)$。  
普通 encoder 输出的是：

$$
z=f_\phi(x)
$$

这只是一个点，不是一个分布区域。两个样本的 latent code 之间是否连续、附近是否可解码、随机扰动后是否仍然合理，都没有被 loss 约束。

因此，Autoencoder 的训练目标更像是：

```text
learn a reconstruction mapping
```

而不是：

```text
learn a probability distribution over data
```

它能学到有用表示，但还没有把 $p(x)$ 这个生成式目标完整写出来。

---

## 八、从 Autoencoder 到 VAE 的自然问题

如果想让 Autoencoder 变成真正可采样的生成模型，就需要解决两个问题。

第一，encoder 不能只输出孤立的 latent code，而应该输出一个分布区域。

第二，这些分布区域不能乱放，最好整体接近一个简单先验。这里的“先验”指的是在看到具体样本之前，预先规定潜变量 $z$ 应该来自什么分布。最常见的选择是标准高斯：

$$
p(z)=\mathcal{N}(0,I)
$$

这样训练完成后，我们就可以从这个先验中采样，再用 decoder 生成样本。

VAE 正是沿着这个问题出现的。它把 Autoencoder 的确定编码：

$$
z=f_\phi(x)
$$

改成概率编码：

$$
q_\phi(z|x)
$$

并用 KL 散度约束这个编码分布接近标准高斯。下一篇 VAE 要讲的，就是这一步如何把“压缩重建模型”推进成“潜变量概率生成模型”。

---

## 九、把 Autoencoder 放回生成主线上看

Autoencoder 的历史意义，不只是能重建图像，而是它建立了一套后来反复出现的结构语言：

```text
encoder -> latent space -> decoder
```

它让我们第一次非常直观地看到：高维样本可以被压缩成一个中间表示，再从这个中间表示还原。

但它也暴露了生成模型的核心难点：会重建，不等于会采样；有 latent space，不等于这个 latent space 规整、连续、可生成。

VAE 接下来要解决的，就是让 latent space 具备概率意义。它会把确定的 latent code 改成 latent distribution，并把潜空间拉向一个可采样的先验分布。
