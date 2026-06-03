# 普通 RNN 为什么记不住太久：把 LSTM 与 GRU 的门控机制讲透
> 深度学习经典网络系列 13  
> 公众号发布版 v5

RNN 的核心是 hidden state。每读入一个新时间步，模型都会把当前输入 $x_t$ 和上一步状态 $h_{t-1}$ 混合，得到新的状态 $h_t$。

这个设计让神经网络第一次具备了“沿时间带着历史往前走”的能力。但它也带来一个明显问题：普通 RNN 的状态更新太粗糙。每一步都整体改写 hidden state，旧信息到底保留多少、新信息到底写入多少，并没有专门的结构去控制。

LSTM 和 GRU 的意义，就在这里。它们不是推翻 RNN，而是在 RNN 的 hidden state 基础上引入 **gate**，让模型学会选择性保留、选择性遗忘、选择性写入。

![LSTM 与 GRU 结构图](./images/lstm_gru_architecture.svg)

---

## 一、从 RNN 的 hidden state 说起：问题到底出在哪里

普通 RNN 的状态更新可以写成：

$$
h_t = \phi(W_xx_t + W_hh_{t-1} + b)
$$

这里的 $h_t$ 同时承担了两件事：

- 它要作为当前时间步的输出表示；
- 它还要作为长期历史，继续传给后面的时间步。

这两个角色混在一起，会导致一个问题：每来一个新输入，整个 hidden state 都会被重新计算一次。模型没有显式机制去回答：

- 哪些旧信息应该继续保留；
- 哪些旧信息应该忘掉；
- 哪些新信息值得写入；
- 当前时刻应该暴露多少内部记忆给输出。

比如下面这句话：

> “The food at the restaurant, although the service was slow, was excellent.”

模型读到 `excellent` 时，真正要保留的是前面的主语 `food`，而不是被中间插入成分完全带偏。普通 RNN 只能依赖同一个状态反复混合，时间一长，早期关键信息很容易被冲淡。

因此，LSTM/GRU 要解决的问题不是“序列任务变了”，而是“状态更新方式不够可控”。

---

## 二、什么是门控：用 0 到 1 的权重控制信息流

门控可以理解成一组可学习的开关。它通常由 sigmoid 产生：

$$
g_t = \sigma(W[x_t,h_{t-1}] + b)
$$

因为 sigmoid 的输出在 0 到 1 之间，所以它很适合当作“通过比例”：

- 接近 0：这部分信息基本不通过；
- 接近 1：这部分信息大量通过；
- 介于中间：部分保留、部分抑制。

门控不是人工规则，而是网络自己学出来的。它会根据当前输入 $x_t$ 和上一时刻状态 $h_{t-1}$ 判断：当前该保留什么、写入什么、暴露什么。

从数据流上看，普通 RNN 是：

```text
x_t + h_{t-1}
-> nonlinear transform
-> h_t
```

LSTM/GRU 则变成：

```text
x_t + previous state
-> gates
-> decide how much old information to keep
-> decide how much new information to write
-> new state
```

这就是“门控”的核心含义：它不是额外加一个分类器，而是在状态更新路径上加可学习的流量控制。

---

## 三、LSTM 的核心：在 hidden state 之外再引入 cell state

LSTM 相比普通 RNN 最大的变化，是把状态拆成两条：

- $c_t$：cell state，主要负责长期记忆；
- $h_t$：hidden state，主要负责当前输出和传给下一步的可见状态。

可以把 LSTM 的数据流写成：

```text
x_t, h_{t-1}, c_{t-1}
-> forget gate f_t
-> input gate i_t
-> candidate memory c_tilde
-> update cell state c_t
-> output gate o_t
-> hidden state h_t
```

这里的关键是 $c_t$。它提供了一条更平滑的长期记忆通道，不再让所有信息都挤在 $h_t$ 里。hidden state 仍然存在，但它不再独自承担全部记忆压力。

---

## 四、LSTM 的三个门分别做什么

LSTM 通常包含三个门：forget gate、input gate、output gate。

第一，forget gate 决定旧记忆保留多少：

$$
f_t = \sigma(W_f[x_t,h_{t-1}] + b_f)
$$

它作用在上一时刻的 cell state 上：

$$
f_t \odot c_{t-1}
$$

如果某些维度的 $f_t$ 接近 1，对应旧记忆会被保留；如果接近 0，对应旧记忆会被遗忘。

第二，input gate 决定新信息写入多少。LSTM 会先生成候选记忆：

$$
\tilde{c}_t = \tanh(W_c[x_t,h_{t-1}] + b_c)
$$

再用 input gate 控制写入比例：

$$
i_t = \sigma(W_i[x_t,h_{t-1}] + b_i)
$$

写入部分就是：

$$
i_t \odot \tilde{c}_t
$$

第三，cell state 合并旧记忆和新记忆：

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
$$

这条公式是 LSTM 最关键的地方。它不是把旧状态和新输入粗暴混在一起，而是分成“保留多少旧记忆”和“写入多少新记忆”两件事。

第四，output gate 决定当前 hidden state 暴露多少 cell state：

$$
o_t = \sigma(W_o[x_t,h_{t-1}] + b_o)
$$

$$
h_t = o_t \odot \tanh(c_t)
$$

也就是说，cell state 可以保存较长期的信息，但当前输出不一定要把所有内部记忆都暴露出来。output gate 控制的是“当前时刻拿哪些记忆出来用”。

---

## 五、LSTM 的公式和数据流完整串起来

把上面的步骤合在一起，LSTM 一个时间步的完整计算是：

$$
f_t = \sigma(W_f[x_t,h_{t-1}] + b_f)
$$

$$
i_t = \sigma(W_i[x_t,h_{t-1}] + b_i)
$$

$$
\tilde{c}_t = \tanh(W_c[x_t,h_{t-1}] + b_c)
$$

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
$$

$$
o_t = \sigma(W_o[x_t,h_{t-1}] + b_o)
$$

$$
h_t = o_t \odot \tanh(c_t)
$$

对应到数据流：

```text
concat = [x_t, h_{t-1}]

forget gate:  concat -> sigmoid -> f_t
input gate:   concat -> sigmoid -> i_t
candidate:    concat -> tanh    -> c_tilde

old memory:   c_{t-1} * f_t
new memory:   c_tilde * i_t
cell state:   c_t = old memory + new memory

output gate:  concat -> sigmoid -> o_t
hidden state: h_t = o_t * tanh(c_t)
```

这样看，LSTM 的结构就不神秘了。它只是把普通 RNN 的一次性状态更新，拆成了几个明确的决策：忘多少、写多少、输出多少。

---

## 六、LSTM 的手写代码：每一行对应哪个结构

下面用一个简化版 LSTM cell 展示具体实现。真实框架会把矩阵合并做加速，但逻辑是一致的。

```python
import torch
import torch.nn as nn


class ManualLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim

        self.forget = nn.Linear(concat_dim, hidden_dim)
        self.input = nn.Linear(concat_dim, hidden_dim)
        self.candidate = nn.Linear(concat_dim, hidden_dim)
        self.output = nn.Linear(concat_dim, hidden_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        concat = torch.cat([x_t, h_prev], dim=-1)

        f_t = torch.sigmoid(self.forget(concat))
        i_t = torch.sigmoid(self.input(concat))
        c_tilde = torch.tanh(self.candidate(concat))

        c_t = f_t * c_prev + i_t * c_tilde

        o_t = torch.sigmoid(self.output(concat))
        h_t = o_t * torch.tanh(c_t)

        return h_t, c_t
```

逐行对应关系是：

- `concat = torch.cat([x_t, h_prev], dim=-1)`：把当前输入和上一时刻 hidden state 放在一起，作为所有门的判断依据；
- `f_t = sigmoid(...)`：计算 forget gate，决定旧 cell state 保留多少；
- `i_t = sigmoid(...)`：计算 input gate，决定候选记忆写入多少；
- `c_tilde = tanh(...)`：生成当前时间步可能写入的新记忆；
- `c_t = f_t * c_prev + i_t * c_tilde`：更新长期记忆通道；
- `o_t = sigmoid(...)`：计算 output gate；
- `h_t = o_t * tanh(c_t)`：从 cell state 中取出一部分作为当前 hidden state。

如果把它沿时间循环起来，就是一个完整的 LSTM：

```python
class ManualLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.cell = ManualLSTMCell(input_dim, hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        h = x.new_zeros(batch_size, self.hidden_dim)
        c = x.new_zeros(batch_size, self.hidden_dim)

        outputs = []
        for t in range(seq_len):
            h, c = self.cell(x[:, t, :], h, c)
            outputs.append(h)

        return torch.stack(outputs, dim=1)
```

这里的循环对应时间展开，`h` 和 `c` 在每个时间步都会更新。普通 RNN 只有一条 `h`，LSTM 则同时维护 `h` 和 `c`。

---

## 七、GRU 的核心：保留门控，但合并状态

GRU 可以看作是更轻量的门控 RNN。它没有单独的 cell state，只维护 hidden state：

$$
h_t
$$

但它仍然保留门控思想，用两个门控制状态更新：

- update gate $z_t$：决定旧状态保留多少、新状态写入多少；
- reset gate $r_t$：决定生成候选状态时，旧历史参与多少。

GRU 的数据流可以写成：

```text
x_t, h_{t-1}
-> update gate z_t
-> reset gate r_t
-> candidate hidden h_tilde
-> mix old hidden and candidate hidden
-> h_t
```

它的公式是：

$$
z_t = \sigma(W_z[x_t,h_{t-1}] + b_z)
$$

$$
r_t = \sigma(W_r[x_t,h_{t-1}] + b_r)
$$

$$
\tilde{h}_t = \tanh(W_h[x_t,r_t\odot h_{t-1}] + b_h)
$$

$$
h_t = (1-z_t)\odot h_{t-1} + z_t\odot \tilde{h}_t
$$

这里最容易混淆的是 update gate。它不是简单地“是否更新”，而是在旧状态和候选状态之间做插值：

- $z_t$ 接近 0：更多保留旧状态 $h_{t-1}$；
- $z_t$ 接近 1：更多采用新候选状态 $\tilde{h}_t$。

reset gate 控制的是生成候选状态时要不要参考旧历史。如果 $r_t$ 很小，候选状态更依赖当前输入；如果 $r_t$ 很大，候选状态会更多结合过去。

---

## 八、GRU 的手写代码：update gate 和 reset gate 如何工作

```python
class ManualGRUCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim

        self.update = nn.Linear(concat_dim, hidden_dim)
        self.reset = nn.Linear(concat_dim, hidden_dim)
        self.candidate = nn.Linear(concat_dim, hidden_dim)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([x_t, h_prev], dim=-1)

        z_t = torch.sigmoid(self.update(concat))
        r_t = torch.sigmoid(self.reset(concat))

        candidate_input = torch.cat([x_t, r_t * h_prev], dim=-1)
        h_tilde = torch.tanh(self.candidate(candidate_input))

        h_t = (1 - z_t) * h_prev + z_t * h_tilde
        return h_t
```

这段代码里：

- `z_t` 是 update gate，决定最终状态更像旧状态还是候选状态；
- `r_t * h_prev` 是 reset gate 的作用，它先筛选旧历史，再参与候选状态生成；
- `h_t = (1 - z_t) * h_prev + z_t * h_tilde` 是 GRU 的核心混合公式。

和 LSTM 相比，GRU 少了单独的 cell state，也少了 output gate，所以参数更少、结构更紧凑。很多中等长度序列任务里，GRU 会是一个很实用的折中。

---

## 九、LSTM 和 GRU 与任务接口的关系

LSTM/GRU 改的是序列主干，不是任务本身。

如果做语言模型，输出头仍然可以是词表分类：

```python
class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        h, _ = self.lstm(x)
        logits = self.head(h)
        return logits
```

训练 loss 仍然是按时间步预测下一个 token：

```python
criterion = nn.CrossEntropyLoss()

inputs = tokens[:, :-1]
targets = tokens[:, 1:]

logits = model(inputs)
loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
```

这说明 LSTM/GRU 并没有改变“监督怎么落下”，而是改变了“为了做好这个监督，历史状态如何更稳定地传递”。

如果放到 Seq2Seq 里，LSTM/GRU 可以分别作为 Encoder 和 Decoder：

```text
source sequence -> LSTM/GRU Encoder -> final state
final state -> LSTM/GRU Decoder -> target sequence
```

这就自然接到下一篇。门控递推让 Encoder 更强，但如果 Decoder 只能拿到 Encoder 的最后一个状态，整段源序列仍然被压成一个固定向量。这个固定向量瓶颈，正是 Seq2Seq + Attention 要继续解决的问题。

---

## 十、LSTM/GRU 的优势与局限

LSTM/GRU 的优势很明确。

第一，它们把“记忆管理”写进了结构。状态不再只是被动递推，而是通过门控主动筛选。

第二，它们显著缓解了普通 RNN 的长距离依赖问题。cell state、update gate 这类路径，让重要信息更容易跨时间步保留下来。

第三，它们保持了 RNN 的基本接口。无论做语言模型、序列标注、时间序列预测，还是作为 Seq2Seq 的 Encoder/Decoder，都可以替换普通 RNN 主干。

但它们的局限也同样清楚。

- 循环链仍然存在，训练和推理仍然按时间步串行；
- 远距离位置之间的信息交互仍然要沿递推链传递；
- 在早期 Seq2Seq 中，即使用 LSTM/GRU 做 Encoder，整段输入仍然常被压缩成最后一个状态；
- 门控解决的是“怎么记”，还没有解决“解码时怎么按需访问源序列不同位置”。

---

## 十一、把 LSTM 与 GRU 放回主线上看

RNN 建立了 hidden state，让模型能沿时间处理序列。

LSTM 在 hidden state 之外引入 cell state，并用 forget/input/output gate 控制长期记忆如何保留、写入和暴露。

GRU 保留门控思想，但把结构压缩得更轻，用 update gate 和 reset gate 在旧状态与新候选状态之间做选择。

所以，从 RNN 到 LSTM/GRU，主线不是“公式变复杂”，而是：

> **状态不应该被无差别改写，而应该被有选择地管理。**

下一步，Seq2Seq 会把这些递推单元组织成 Encoder-Decoder，用来处理“输入序列到输出序列”的任务。但它会继续暴露新的问题：即便状态管理更强，如果所有源端信息仍然被压进一个固定向量，解码器生成不同目标词时还是不够灵活。

Attention 接下来要解决的，正是这个“如何按需访问源序列”的问题。
