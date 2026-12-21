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

random.shuffle(words)
length_words = len(words)
len1 = int(0.8 * length_words)
len2 = int(0.9 * length_words)

x_train, y_train = convert_to_train_set(words[:len1])
x_dev, y_dev = convert_to_train_set(words[len1:len2])
x_test, y_test = convert_to_train_set(words[len2:])

class Linear:
    def __init__(self, fan_in, fan_out, bias=True):
        self.weights = torch.randn(fan_in, fan_out) / fan_in**0.5
        # out_j = x_1 * w_1j + x_2 * w_2j + ... + x_30 * w_30j + b_j
        self.bias = torch.zeros(fan_out) if bias == True else None
    def __call__(self, x):
        # self.out = self.weights @ x 矩阵乘法 A @ B 要求 A 的列数等于 B 的行数：
        self.out = x @ self.weights
        if self.bias is not None:
            self.out += self.bias
        return self.out
    def parameters(self):
        return [self.weights] + ([] if self.bias is None else [self.bias]) 


class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        # 形状和 x.mean(dim=0, keepdim=True) 一样是 (1, dim), 更新前后形状不变
        self.running_mean = torch.zeros((1, dim)) # mean ideally is 0
        self.running_var = torch.ones((1, dim))
    def __call__(self, x):
        if self.training:
            # dim=0 沿 batch 维求平均: x 是 (batch, dim), 结果是 (1, dim), 即每个 neuron (每一列) 在这个 batch 上的平均值
            x_mean = x.mean(dim=0, keepdim=True)
            x_var = x.var(dim=0, keepdim=True)
        else:
            x_mean = self.running_mean
            x_var = self.running_var
        x_hat = (x - x_mean) / (x_var + self.eps) ** 0.5 
        self.out = self.gamma * x_hat + self.beta

        if self.training:
             with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * x_mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * x_var
        return self.out
    def parameters(self):
        return [self.gamma, self.beta]

class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []

C = torch.randn((vocab_size, embeding_dimension))

# 每个 Linear 后面都接 BatchNorm, bias 会被减均值抵消 (梯度实测 ~1e-9), 所以都用 bias=False
layers = [
    Linear(num_of_chars * embeding_dimension, num_of_nerons, bias=False), BatchNorm1d(num_of_nerons), Tanh(),
    Linear(num_of_nerons, num_of_nerons, bias=False), BatchNorm1d(num_of_nerons), Tanh(),
    Linear(num_of_nerons, num_of_nerons, bias=False), BatchNorm1d(num_of_nerons), Tanh(),
    Linear(num_of_nerons, num_of_nerons, bias=False), BatchNorm1d(num_of_nerons), Tanh(),
    Linear(num_of_nerons, vocab_size, bias=False), BatchNorm1d(vocab_size)
]

with torch.no_grad():
    # 最后一层输出 logits: 缩小 gamma, 让初始输出接近均匀分布, 初始 loss 接近 -log(1/27) ≈ 3.30
    layers[-1].gamma *= 0.1
    # 其他 Linear 层乘 tanh 的增益 5/3, 抵消 tanh 对分布的压缩
    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            layer.weights *= 5 / 3

parameters = [C] + [p for layer in layers for p in layer.parameters()]

for p in parameters:
    p.requires_grad = True

steps = 10000
sample_size = 32

for i in range(steps):
    ix = torch.randint(0, x_train.shape[0], (sample_size,))
    x_sample = x_train[ix]
    y_sample = y_train[ix]
    embeding = C[x_sample]

    x = embeding.view(embeding.shape[0], -1) # concatenate the vectors
    if(i==0):
        print(x.shape)
    for layer in layers:
        x = layer(x)

    loss = F.cross_entropy(x, y_sample)

    for p in parameters:
        p.grad = None

    loss.backward()

    # step learning rate decay: 前 75% 的步数用 0.1, 之后用 0.01 (steps=200000 时就是视频里的 150000)
    lr = 0.1 if i < int(steps * 0.75) else 0.01
    for p in parameters:
        p.data += -(lr * p.grad)

    # 一共打印 10 次, 不管 steps 设成多少
    if i % (steps // 10) == 0:
        print(f"{i:7d}/{steps}: {loss.item():.4f}")


# 推理模式: BatchNorm 改用训练时估计的 running 均值/方差
for layer in layers:
    layer.training = False


@torch.no_grad()
def split_loss(x_set, y_set):
    x = C[x_set].view(x_set.shape[0], -1)
    for layer in layers:
        x = layer(x)
    return F.cross_entropy(x, y_set).item()


print(f"loss of train set: {split_loss(x_train, y_train)}")
print(f"loss of dev set: {split_loss(x_dev, y_dev)}")
print(f"loss of test set: {split_loss(x_test, y_test)}")


@torch.no_grad()
def word_generator(num_of_samples=10):
    names = []

    for _ in range(num_of_samples):
        context = [0] * num_of_chars
        out = []
        while True:
            embeding = C[torch.tensor([context])]          # [1, 3, 10]
            x = embeding.view(embeding.shape[0], -1)
            for layer in layers:
                x = layer(x)
            probs = F.softmax(x, dim=1)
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


names = word_generator()
print(names)