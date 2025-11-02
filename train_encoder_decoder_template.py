#!/usr/bin/env python3
"""
Encoder–Decoder Transformer (Seq2Seq) on tiny_shakespeare (character-level)
运行：
    python train_encoder_decoder_template.py
效果：
    训练 Encoder–Decoder 模型，并保存结果到 results_encoder_decoder/
"""
import os, math, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---------- 0 超参 ----------
block_size = 64
batch_size = 32
n_layer = 3
n_head = 4
n_embd = 128
dropout = 0.1
max_iters = 1000
lr = 3e-4
eval_interval = 100
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device =', device)

# ---------- 1 数据 ----------
print("loading local tiny_shakespeare.txt ...")
if not os.path.exists("tiny_shakespeare.txt"):
    raise FileNotFoundError(
        "请先下载 https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt\n"
        "并保存为 tiny_shakespeare.txt 到本目录。"
    )

with open("tiny_shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"数据加载完成，共 {len(text):,} 字符，{vocab_size} 种唯一字符。")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

class Seq2SeqDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data) - block_size - 1
    def __getitem__(self, idx):
        src = self.data[idx:idx+block_size]
        tgt = self.data[idx+1:idx+block_size+1]
        return src, tgt

train_loader = DataLoader(Seq2SeqDataset(train_data), batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(Seq2SeqDataset(val_data), batch_size=batch_size, drop_last=True)

# ---------- 2 模型定义 ----------
class SelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, mask_future=False):
        super().__init__()
        self.n_head = n_head
        self.d_k = n_embd // n_head
        self.mask_future = mask_future
        self.q_proj = nn.Linear(n_embd, n_embd)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = nn.Linear(n_embd, n_embd)
        self.o_proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        B, T, C = x.size()
        q = self.q_proj(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        wei = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if self.mask_future:
            mask = torch.tril(torch.ones(T, T, device=x.device))
            wei = wei.masked_fill(mask == 0, float('-inf'))
        wei = torch.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = (wei @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(dropout)
        )
    def forward(self, x): return self.net(x)

class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = SelfAttention(n_embd, n_head)
        self.ff = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = SelfAttention(n_embd, n_head, mask_future=True)
        self.cross_attn = SelfAttention(n_embd, n_head, mask_future=False)
        self.ff = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln3 = nn.LayerNorm(n_embd)
    def forward(self, x, enc_out):
        x = x + self.self_attn(self.ln1(x))
        x = x + self.cross_attn(self.ln2(x + enc_out))
        x = x + self.ff(self.ln3(x))
        return x

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[EncoderBlock() for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
    def forward(self, x):
        B,T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.token_emb(x) + self.pos_emb(pos)
        x = self.blocks(x)
        return self.ln(x)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([DecoderBlock() for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.fc_out = nn.Linear(n_embd, vocab_size)
    def forward(self, x, enc_out):
        B,T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.token_emb(x) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x, enc_out)
        x = self.ln(x)
        return self.fc_out(x)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
    def forward(self, src, tgt):
        enc_out = self.encoder(src)
        logits = self.decoder(tgt, enc_out)
        return logits

model = Transformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# ---------- 3 训练 ----------
os.makedirs("results_encoder_decoder", exist_ok=True)
history = []
print("开始训练（Encoder-Decoder 版）...")

for step in tqdm(range(max_iters)):
    xb, yb = next(iter(train_loader))
    xb, yb = xb.to(device), yb.to(device)
    logits = model(xb, yb)
    B, T, C = logits.shape
    loss = nn.functional.cross_entropy(logits.view(B*T, C), yb.view(B*T))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    history.append(loss.item())
    if step % eval_interval == 0:
        print(f"step {step:5d} | loss {loss.item():.4f}")

# ---------- 4 保存结果 ----------
plt.plot(history)
plt.xlabel("steps")
plt.ylabel("loss")
plt.title("Encoder–Decoder Transformer on tiny_shakespeare")
plt.savefig("results_encoder_decoder/loss_seq2seq.png", dpi=150)
torch.save(model.state_dict(), "results_encoder_decoder/model_seq2seq.pt")
print("训练完成（Encoder-Decoder 版），结果已保存到 results_encoder_decoder/")
