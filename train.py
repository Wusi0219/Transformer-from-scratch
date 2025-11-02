#!/usr/bin/env python3
"""
Minimal Encoder-only Transformer for tiny_shakespeare (character-level)
运行：
    python train.py
效果：
    5 分钟内在 CPU 上见到 loss 下降；自动生成 results/loss.png
"""
import os, math, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---------- 0 超参 ----------
block_size = 128      # 字符级序列长度
batch_size = 64
n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.1
max_iters = 2000
lr = 3e-4
eval_interval = 100
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device =', device)

# ---------- 1 数据 ----------
print("loading local tiny_shakespeare.txt ...")

# 确保 tiny_shakespeare.txt 在同一目录下
if not os.path.exists("tiny_shakespeare.txt"):
    raise FileNotFoundError(
        "请先下载 https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt\n"
        "并保存为 tiny_shakespeare.txt 到本目录。"
    )

with open("tiny_shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 构建字符表
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"数据加载完成，共 {len(text):,} 字符，{vocab_size} 种唯一字符。")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
def encode(s): return [stoi[c] for c in s]
def decode(l): return ''.join([itos[i] for i in l])

class CharDataset(Dataset):
    def __init__(self, enc): self.enc = enc
    def __len__(self): return len(self.enc) - block_size
    def __getitem__(self, idx):
        x = torch.tensor(self.enc[idx:idx+block_size], dtype=torch.long)
        y = torch.tensor(self.enc[idx+1:idx+block_size+1], dtype=torch.long)
        return x, y

full_enc = encode(text)
split = int(0.9 * len(full_enc))
train_ds = CharDataset(full_enc[:split])
val_ds = CharDataset(full_enc[split:])
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, drop_last=True)

# ---------- 2 模型 ----------
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2,-1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        wei = nn.functional.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v
        return out

class MultiHead(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHead(n_head, n_embd // n_head)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.position_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
    def forward(self, idx, targets=None):
        B,T = idx.shape
        tok_emb = self.token_emb(idx)
        pos_emb = self.position_emb(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = nn.functional.cross_entropy(logits, targets)
        return logits, loss

model = Transformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# ---------- 3 训练 ----------
os.makedirs("results", exist_ok=True)
history = []

print("开始训练 ...")
for step in tqdm(range(max_iters)):
    xb, yb = next(iter(train_loader))
    xb, yb = xb.to(device), yb.to(device)
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    history.append(loss.item())
    if step % eval_interval == 0:
        print(f"step {step:5d} | loss {loss.item():.4f}")

# ---------- 4 画图 ----------
plt.plot(history)
plt.xlabel("steps")
plt.ylabel("loss")
plt.title("Transformer on tiny_shakespeare (char-level)")
plt.savefig("results/loss.png", dpi=150)
print("训练完成，图片已保存为 results/loss.png")

# ---------- 5 保存模型 ----------
torch.save(model.state_dict(), "results/model.pt")
print("模型参数已保存为 results/model.pt")