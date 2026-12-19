import math
import random

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt  # for making figures
from pathlib import Path

words = (
    (Path(__file__).resolve().parent.parent / "makemore" / "names.txt")
    .read_text()
    .splitlines()
)

chars = sorted(set(list("".join(words))))

stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}

num_of_chars = 3
embeding_dimension = 10
num_of_input = num_of_chars * embeding_dimension
num_of_nerons = 200
vocab_size = 27
batch_size = 32
num_of_steps = 200000


def convert_to_train_set(words):
    """
    emma -> emma.
    ... -> e
    ..e -> m
    .em -> m
    emm -> a
    mma -> .
    """
    train_set = []
    target_set = []
    for word in words:
        seq = word + "."
        context = [0] * num_of_chars
        for ch in seq:
            train_set.append(context)
            target_set.append(stoi[ch])
            context = context[1:] + [stoi[ch]]
    return torch.tensor(train_set), torch.tensor(target_set)


@torch.no_grad()
def calculate_loss(x_set, y_set, mlp, bnmean, bnstd):
    C, W1, W2, B2, bngain, bnbias = mlp
    # Embedding layer
    embeding = C[x_set]
    view_in = embeding.view(-1, num_of_input)  # concatenate the vectors
    # Linear layer
    hpreact = view_in @ W1  # + B1  # hidden layer pre-activation
    # BatchNorm layer
    # -------------------------------------------------------------
    # 不用 x_set 自己的均值/标准差, 用训练时顺带估计的 running 均值/标准差
    hpreact = bngain * (hpreact - bnmean) / bnstd + bnbias
    # -------------------------------------------------------------
    # Non-linearity
    layer_1 = torch.tanh(hpreact)  # hidden layer
    # Output layer
    logits = layer_1 @ W2 + B2
    return F.cross_entropy(logits, y_set)


def plot_h(hpreact, h, step):
    """
    看 tanh 有没有饱和:
    - hpreact: 进 tanh 之前的值, 绝对值很大 -> tanh 输出贴近 ±1
    - h: tanh 的输出, 如果大量堆在 -1 和 1 两头, 说明饱和严重, 梯度传不回去
    - 白色格子: |h| > 0.99 的位置; 某一整列都是白的 = 这个 neuron 对整个 batch 都饱和 (dead)
    """
    # 画图不需要梯度, detach 掉; imshow 不接受 requires_grad 的张量
    hpreact = hpreact.detach()
    h = h.detach()
    saturated = h.abs() > 0.99  # [batch_size, num_of_nerons] 的布尔矩阵

    # 饱和比例: True 当 1, False 当 0, 求平均
    saturated_ratio = saturated.float().mean().item()
    # 整列都饱和的 neuron 个数: 每一列 (dim 0 是 batch) 全为 True
    dead_neurons = saturated.all(dim=0).sum().item()
    print(
        f"step {step}: saturated ratio {saturated_ratio:.3f}, dead neurons {dead_neurons}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    # view(-1) 把 [batch_size, num_of_nerons] 拉平成一维, 所有数放进同一个直方图
    axes[0].hist(hpreact.view(-1).tolist(), bins=50)
    axes[0].set_title("hpreact (before tanh)")
    axes[1].hist(h.view(-1).tolist(), bins=50)
    axes[1].set_title("h = tanh(hpreact)")
    # aspect="auto": 矩阵是 32x200 的扁长条, 拉伸到和左边两张图一样高
    axes[2].imshow(saturated, cmap="gray", interpolation="nearest", aspect="auto")
    axes[2].set_title("|h| > 0.99 (white = saturated)")
    axes[2].set_xlabel("neuron")
    axes[2].set_ylabel("sample in batch")
    fig.suptitle(f"step {step}")
    plt.show()  # 关掉窗口后训练才会继续


def mlp(train_set, target_set):
    # train_set, target_set = convert_to_train_set(words)
    # Embedding layer: 每个char 用 embeding_dimension 维向量表示
    C = torch.randn(vocab_size, embeding_dimension)
    num_of_input = num_of_chars * embeding_dimension
    # Linear layer (hidden)
    """
    tanh 会导致过大过小的数值收敛到一个数 1 或者 0，导致整个neuron 不会再被更新/dead 
    https://docs.pytorch.org/docs/2.15/nn.init.html#torch.nn.init.kaiming_normal_
    有数学论证的
    """
    tanh_std = (5 / 3) / (num_of_input**0.5)
    W1 = torch.randn((num_of_input, num_of_nerons)) * tanh_std
    # B1 = torch.randn(num_of_nerons) * 0.01  # 后面接 BatchNorm, B1 会被减均值抵消, 不需要
    # Output layer: 输出27的字符
    """
    tanh 饱和: 预激活值的绝对值很大时, 输出贴近 1 或 -1, 局部导数 1 - t**2 接近 0,
    梯度传不回去, 这个 neuron 前面的 W1/B1 在这些样本上几乎不更新。
    如果一个 neuron 对所有样本都饱和, 它就永远不会再更新 (dead neuron)。
    """
    # 先乘完再打开 requires_grad: 这样 W2/B2 本身是叶子节点, 梯度才会存在它们身上
    W2 = torch.randn((num_of_nerons, vocab_size)) * 0.01
    B2 = torch.randn(vocab_size) * 0
    # learning_rate = 0.1
    # BatchNorm parameters
    bngain = torch.ones((1, num_of_nerons))
    bnbias = torch.zeros((1, num_of_nerons))
    # BatchNorm buffers: 不是参数, 不靠梯度更新, 训练时用动量顺带估计
    bnmean_running = torch.zeros((1, num_of_nerons))
    bnstd_running = torch.ones((1, num_of_nerons))

    parameters = [C, W1, W2, B2, bngain, bnbias]
    for p in parameters:
        p.requires_grad = True

    # no tained loss: 26.405664443969727, uniform: 3.295836866004329
    # 训练前 running 均值/标准差还是初始值 0 和 1, 相当于没有做归一化
    print(
        f"no tained loss: {calculate_loss(train_set, target_set, parameters, bnmean_running, bnstd_running)}, uniform: {-torch.tensor(1 / 27).log()}"
    )
    # W2 = W2 * 0.01
    # B2 = torch.zeros(27, requires_grad= True, dtype=torch.float)

    # with torch.no_grad():
    #     W2 *= 0.01
    #     B2.zero_()
    # # no tained loss after opmize: 3.2845265865325928, uniform: 3.295836866004329
    # print(
    #     f"no tained loss after opmize: {calculate_loss(train_set, target_set, parameters)}, uniform: {-math.log(1 / 27)}"
    # )
    lr_start, lr_end = 0.1, 0.01

    for i in range(num_of_steps):
        """mini batch: 随机取出几个"""
        idx = torch.randint(0, train_set.shape[0], (batch_size,))
        learning_rate = lr_start * (lr_end / lr_start) ** (i / num_of_steps)
        train_mini_batch = train_set[idx]
        target_mini_batch = target_set[idx]
        """forward: """
        # Embedding layer
        # 取出所有的train set 的对应的未被优化的值
        embeding = C[train_mini_batch]
        """
        W1.shape -> [6, 100] 
        embeding.shape -> [n, 3, 2]
        目标 embedding @ W1 + B1 目前不兼容怎么办
        embeding.view(-1, 6) -> [n, 6]
        输入的维度要符合 neuron layer 的定义
        """
        view_in = embeding.view(-1, num_of_input)  # concatenate the vectors
        # Linear layer
        """
        make hpreact gaussian
        an article from google
        BatchNorm 前面这一层可以不要 bias B1:
        B1 对 batch 里每个样本都加同一个数, batch 均值也正好多出 B1,
        hpreact - hpreact_mean 时 B1 被原样减掉; 平移也不改变标准差,
        所以输出和 B1 无关, B1.grad 恒为 0 (实测 ~1e-6, 只是浮点误差), 训练中不会更新。
        偏置的作用由后面的 bnbias 接管。
        """
        hpreact = view_in @ W1  # + B1  # hidden layer pre-activation
        # BatchNorm layer
        # -------------------------------------------------------------
        hpreact_mean = hpreact.mean(0, keepdim=True)
        hpreact_std = hpreact.std(0, keepdim=True)
        hpreact = bngain * ((hpreact - hpreact_mean) / hpreact_std) + bnbias
        with torch.no_grad():
            bnmean_running = 0.999 * bnmean_running + 0.001 * hpreact_mean
            bnstd_running = 0.999 * bnstd_running + 0.001 * hpreact_std
        # -------------------------------------------------------------
        # Non-linearity
        layer_1 = torch.tanh(hpreact)  # hidden layer

        # 只看第一步: 这时还没训练, 看的是初始化本身好不好
        if i == 0:
            plot_h(hpreact, layer_1, i)
        # Output layer
        logits = layer_1 @ W2 + B2

        # back progation 准备工作
        for param in parameters:
            param.grad = None
        loss = F.cross_entropy(logits, target_mini_batch)
        loss.backward()
        for param in parameters:
            param.data += -(learning_rate * param.grad)
    # running 均值/标准差不是参数 (不靠梯度更新), 单独返回
    return [C, W1, W2, B2, bngain, bnbias], bnmean_running, bnstd_running


random.shuffle(words)
length_words = len(words)
len1 = int(0.8 * length_words)
len2 = int(0.9 * length_words)

x_train, y_train = convert_to_train_set(words[:len1])
x_dev, y_dev = convert_to_train_set(words[len1:len2])
x_test, y_test = convert_to_train_set(words[len2:])

trained_mlp, bnmean_running, bnstd_running = mlp(x_train, y_train)


print(
    f"loss of train set: {calculate_loss(x_train, y_train, trained_mlp, bnmean_running, bnstd_running)}"
)
print(
    f"loss of dev set: {calculate_loss(x_dev, y_dev, trained_mlp, bnmean_running, bnstd_running)}"
)
print(
    f"loss of test set: {calculate_loss(x_test, y_test, trained_mlp, bnmean_running, bnstd_running)}"
)


@torch.no_grad()
def word_generator(num_of_samples=10):
    C, W1, W2, B2, bngain, bnbias = trained_mlp
    names = []

    for _ in range(num_of_samples):
        context = [0] * num_of_chars
        out = []
        while True:
            # Embedding layer
            embeding = C[torch.tensor(context)]
            # Linear layer
            hpreact = embeding.view(1, -1) @ W1  # + B1
            # BatchNorm layer
            # 只有 1 个样本, 不能用它自己的均值/标准差, 用训练时估计的 running 值
            hpreact = bngain * (hpreact - bnmean_running) / bnstd_running + bnbias
            # Non-linearity
            h = torch.tanh(hpreact)
            # Output layer
            logits = h @ W2 + B2
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(
                probs,
                num_samples=1,
            ).item()
            out.append(ix)
            context = context[1:] + [ix]
            if ix == 0:
                break
        names.append("".join(itos[i] for i in out))
    return names


"""
报错了：
因为 embeding = C[train_set]（第 51 行）和 h = embeding.view(...)（第 71 行）写在了循环外面，第二次 backward() 时要重走一段已经被释放的计算图。

PyTorch 每做一次运算就在计算图里记一个节点。C → embeding → h 这一段只在循环外建了一次。
循环里每轮都新建 h → layer_1 → logits → loss 这一段，但它们都接在同一个旧的 h 上。
第 1 轮 loss.backward() 一路回传到 C，然后 PyTorch 为了省内存，把走过的图的中间值全部释放，包括 C → embeding → h 那段。
第 2 轮 loss.backward() 又要经过 h → embeding → C，而这段已经被释放，于是报错。
修法：把 embedding 查表和 view 挪进循环，让每轮前向都从 C 重新建完整的图：

"""
for name in word_generator(5):
    print(name)
