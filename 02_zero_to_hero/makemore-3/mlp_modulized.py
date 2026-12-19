import random
from pathlib import Path

import torch
import torch.nn.functional as F

num_of_chars = 3
embeding_dimension = 10
num_of_input = num_of_chars * embeding_dimension
num_of_nerons = 200
vocab_size = 27
batch_size = 32
num_of_steps = 200000

words = (
    (Path(__file__).resolve().parent.parent / "makemore" / "names.txt")
    .read_text()
    .splitlines()
)

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}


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


random.seed(42)
random.shuffle(words)
len1 = int(0.8 * len(words))
len2 = int(0.9 * len(words))

# X: [n, num_of_chars] 每行是 3 个字符的编号; Y: [n] 每条样本的下一个字符编号
Xtr, Ytr = convert_to_train_set(words[:len1])  # 80% 训练
Xdev, Ydev = convert_to_train_set(words[len1:len2])  # 10% 验证
Xte, Yte = convert_to_train_set(words[len2:])  # 10% 测试


class Linear:
    def __init__(self, fan_in, fan_out, bias=True):
        # kaiming initialization
        self.weight = torch.randn((fan_in, fan_out)) / fan_in**0.5
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])


class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        # 初始值的规律: 用来乘/除的取 1, 用来加/减的取 0, 一开始都"什么也不改变"
        #   out = gamma * (x - mean) / sqrt(var + eps) + beta
        # parameters (trained with backprop)
        # 初始时 out = 1 * xhat + 0 = xhat, 输出就是刚归一化好的分布 (均值 0, 标准差 1);
        # 之后网络想要别的尺度/偏移, 可以靠梯度自己学出来
        self.gamma = torch.ones(dim)  # 乘上去 -> 1
        self.beta = torch.zeros(dim)  # 加上去 -> 0
        # buffers (trained with a running 'momentum update')
        # 不靠梯度更新, 只给推理时用; 初始猜测取标准分布的均值 0 和方差 1
        self.running_mean = torch.zeros(dim)  # 被减掉 -> 0
        self.running_var = torch.ones(
            dim
        )  # 被除掉 -> 1 (不能是 0, 否则除以 sqrt(eps) 会爆)

    def __call__(self, x):
        # calculate the forward pass
        if self.training:
            # x: [batch, dim]. mean(0) 沿第 0 维 (样本) 求平均, 把这一维压掉:
            # 得到每个神经元在这一批样本上的均值 (写哪一维, 哪一维就消失)
            # keepdim=True 把压掉的维保留成长度 1 -> [1, dim], 和 x 相减时广播不会出错
            xmean = x.mean(0, keepdim=True)  # batch mean
            xvar = x.var(0, keepdim=True)  # batch variance
        else:
            # 推理时没有"一批"可统计 (比如一次只生成一个字符), 改用训练中攒下的统计量
            xmean = self.running_mean
            xvar = self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # normalize to unit variance

        self.out = self.gamma * xhat + self.beta
        # update the buffers
        if self.training:
            with torch.no_grad():
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * xmean
                self.running_var = (
                    1 - self.momentum
                ) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []


n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 100  # the number of neurons in the hidden layer of the MLP
g = torch.Generator().manual_seed(2147483647)  # for reproducibility

C = torch.randn((vocab_size, n_embd))
# layers = [
#     Linear(n_embd * num_of_chars, n_hidden, bias=False),
#     BatchNorm1d(n_hidden),
#     Tanh(),
#     Linear(n_hidden, n_hidden, bias=False),
#     BatchNorm1d(n_hidden),
#     Tanh(),
#     Linear(n_hidden, n_hidden, bias=False),
#     BatchNorm1d(n_hidden),
#     Tanh(),
#     Linear(n_hidden, n_hidden, bias=False),
#     BatchNorm1d(n_hidden),
#     Tanh(),
#     Linear(n_hidden, n_hidden, bias=False),
#     BatchNorm1d(n_hidden),
#     Tanh(),
#     Linear(n_hidden, vocab_size, bias=False),
#     BatchNorm1d(vocab_size),
# ]
layers = [
  Linear(n_embd * num_of_chars, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, vocab_size),
]

with torch.no_grad():
    # last layer: make less confident
    # layers[-1].gamma *= 0.1 
    layers[-1].weight *= 0.1
    # all other layers: apply gain
    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            # layer.weight *= 1 # 5/3
            layer.weight *= 5/3

parameters = [C] + [p for layer in layers for p in layer.parameters()]

print(sum(p.nelement() for p in parameters)) # number of parameters in total
for p in parameters:
  p.requires_grad = True

# same optimization as last time
max_steps = 200000
batch_size = 32
lossi = []
ud = []

for i in range(max_steps):
  
  # minibatch construct
  ix = torch.randint(0, Xtr.shape[0], (batch_size,))
  Xb, Yb = Xtr[ix], Ytr[ix] # batch X,Y
  
  # forward pass
  emb = C[Xb] # embed the characters into vectors
  x = emb.view(emb.shape[0], -1) # concatenate the vectors
  for layer in layers:
    x = layer(x)
  loss = F.cross_entropy(x, Yb) # loss function
  
  # backward pass
  for layer in layers:
    layer.out.retain_grad() # AFTER_DEBUG: would take out retain_graph
  for p in parameters:
    p.grad = None
  loss.backward()
  
  # update
  lr = 0.1 if i < 150000 else 0.01 # step learning rate decay
  for p in parameters:
    p.data += -lr * p.grad

  # track stats
  if i % 10000 == 0: # print every once in a while
    print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
  lossi.append(loss.log10().item())
  with torch.no_grad():
    ud.append([((lr*p.grad).std() / p.data.std()).log10().item() for p in parameters])

  if i >= 1000:
    break # AFTER_DEBUG: would take out obviously to run full optimization