# 🧠 Transformer from Scratch on tiny_shakespeare

本项目为《大型模型基础与应用》课程的期中作业。  
实现了一个从零开始编写的 **Encoder-only Transformer** 模型（PyTorch 实现），  
并在小规模数据集 **tiny_shakespeare** 上进行字符级语言建模任务。

---

## 📦 环境配置

推荐使用 Anaconda 创建独立环境：

```bash
conda create -n transformer python=3.10
conda activate transformer
pip install -r requirements.txt
```

或直接安装依赖：

```bash
pip install torch datasets tqdm matplotlib
```

---

## 📘 数据集

使用 [tiny_shakespeare](https://github.com/karpathy/char-rnn) 数据集。

打开链接：  
[https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

按 **Ctrl + S** 保存为：

```
tiny_shakespeare.txt
```

并放在项目根目录。

---

## 🚀 运行训练

在命令行中执行：

```bash
conda activate transformer
python train.py
```

运行后程序会：

- 自动读取 `tiny_shakespeare.txt`
- 训练一个简化版 Transformer 模型
- 输出 loss 下降过程
- 自动生成以下结果：

```
results/
 ├── loss.png     # 训练损失曲线
 └── model.pt     # 训练好的模型参数
```

示例输出：

```
device = cuda
数据加载完成，共 1,115,394 字符，65 种唯一字符。
开始训练 ...
step     0 | loss 4.2971
step   100 | loss 3.2430
...
训练完成，图片已保存为 results/loss.png
模型参数已保存为 results/model.pt
```

---

## 💾 重新加载模型

要使用训练好的模型，可运行以下代码（例如在 Python 交互环境中）：

```python
from train import Transformer
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Transformer().to(device)
model.load_state_dict(torch.load("results/model.pt", map_location=device))
model.eval()
print("模型加载完成！")
```

---

## 📊 实验结果

loss 曲线如下所示（见 `results/loss.png`）：

![loss curve](results/loss.png)

训练约 5 分钟即可看到 loss 稳定下降，证明模型已正确实现。

---

## ⚙️ 文件结构

```
transformer-local/
│
├── train.py                # 主训练脚本
├── tiny_shakespeare.txt    # 数据集文本文件
├── results/
│   ├── loss.png            # 训练曲线
│   └── model.pt            # 训练模型参数
├── README.md               # 运行说明
├── requirements.txt        # 依赖列表
└── report_template.tex     # LaTeX 报告模板
```

---

## 🧩 实验环境

| 项目 | 说明 |
|------|------|
| 操作系统 | Windows 10 |
| Python 版本 | 3.10 |
| 深度学习框架 | PyTorch |
| 硬件 | CPU / GPU (NVIDIA 可选) |

---

## 🧠 致谢

- [Andrej Karpathy - tiny_shakespeare dataset](https://github.com/karpathy/char-rnn)
- [Vaswani et al., 2017 - Attention is All You Need](https://arxiv.org/abs/1706.03762)

---

✍️ 作者：你的姓名  
学号：XXXXXXXX  
日期：2025 年 11 月
