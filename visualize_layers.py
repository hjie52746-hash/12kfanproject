"""
逐层 t-SNE 可视化 — 观察 1D-2D JCNN 各层特征变换
  (a) 原始数据        (b) 1-D 卷积层
  (c) 2-D 卷积层 1    (d) 2-D 卷积层 2
  (e) 2-D 卷积层 3    (f) 2-D 卷积层 4
  (g) 输出层
"""
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from collections import Counter
import torch

from train import prepro
from model import OneDTwoDJCNN

warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 配置 =====================
BASE_DIR = r'D:\风机数据集\CRWU凯斯西储大学轴承数据\CRWU'
HP_DIRS = ['0fanhp']  # 单 HP 即可，也可改为全部
LENGTH = 1200
NUMBER = 500
RATE = [0.6, 0.1, 0.3]
NORMAL = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "jcnn_model.pth"
MAX_TSNE_SAMPLES = 800      # t-SNE 最大样本数
PCA_PRE_DIM = 50             # PCA 预降维到 50 维

# ===================== 加载数据 =====================
print("加载数据...")
x_train_lst, y_train_lst, x_valid_lst, y_valid_lst, x_test_lst, y_test_lst = [], [], [], [], [], []
for hp in HP_DIRS:
    p = os.path.join(BASE_DIR, hp)
    if os.path.exists(p):
        xt, yt, xv, yv, xte, yte = prepro(p, LENGTH, NUMBER, NORMAL, RATE)
        x_train_lst.append(xt); y_train_lst.append(yt)
        x_valid_lst.append(xv); y_valid_lst.append(yv)
        x_test_lst.append(xte); y_test_lst.append(yte)

x_train = np.vstack(x_train_lst)
y_train = np.concatenate(y_train_lst).astype(int)
x_test = np.vstack(x_test_lst)
y_test = np.concatenate(y_test_lst).astype(int)
idx = np.random.permutation(len(x_train))
x_train, y_train = x_train[idx], y_train[idx]

n_classes = len(np.unique(y_test))
print(f"训练集: {len(x_train)}, 测试集: {len(x_test)}, 类别数: {n_classes}")

# ===================== 加载/训练模型 =====================
model = OneDTwoDJCNN(num_classes=n_classes, signal_length=LENGTH).to(DEVICE)

if os.path.exists(MODEL_PATH):
    print(f"加载已有模型: {MODEL_PATH}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
else:
    print("未找到预训练模型，开始训练...")
    from torch.utils.data import DataLoader, TensorDataset
    import torch.nn as nn
    from train import train_model

    x_valid = np.vstack(x_valid_lst); y_valid = np.concatenate(y_valid_lst).astype(int)
    train_dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(x_valid, dtype=torch.float32),
                                torch.tensor(y_valid, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_model(model, train_loader, val_loader, criterion, optimizer, 100, DEVICE, patience=20)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"模型已保存至 {MODEL_PATH}")

# ===================== 提取各层输出 =====================
print("\n提取各层输出...")
n_plot = min(len(x_test), MAX_TSNE_SAMPLES)
# 按类别均匀采样
class_indices = {}
for i in range(n_classes):
    ci = np.where(y_test == i)[0]
    class_indices[i] = ci
samples_per_class = max(1, n_plot // n_classes)
selected = []
for i in range(n_classes):
    ci = class_indices[i]
    if len(ci) > samples_per_class:
        chosen = np.random.choice(ci, samples_per_class, replace=False)
    else:
        chosen = ci
    selected.extend(chosen.tolist())
selected = np.array(selected)
n_plot = len(selected)
print(f"t-SNE 样本数: {n_plot} (每类约 {samples_per_class})")

X_subset = torch.tensor(x_test[selected], dtype=torch.float32).to(DEVICE)
y_subset = y_test[selected]

model.eval()
with torch.no_grad():
    raw, c1, c2_1, c2_2, c2_3, c2_4, out = model.extract_layer_outputs(X_subset)

# 展平为 2D 数组
layer_outputs = [
    raw.cpu().numpy(),                      # (a) 原始数据
    c1.view(c1.size(0), -1).cpu().numpy(),  # (b) 1-D 卷积层
    c2_1.view(c2_1.size(0), -1).cpu().numpy(),  # (c) 2-D 卷积层 1
    c2_2.view(c2_2.size(0), -1).cpu().numpy(),  # (d) 2-D 卷积层 2
    c2_3.view(c2_3.size(0), -1).cpu().numpy(),  # (e) 2-D 卷积层 3
    c2_4.view(c2_4.size(0), -1).cpu().numpy(),  # (f) 2-D 卷积层 4
    out.cpu().numpy(),                      # (g) 输出层
]

layer_names = [
    "(a) Raw Data",
    "(b) Conv1D Layer 1",
    "(c) Conv2D Layer 1",
    "(d) Conv2D Layer 2",
    "(e) Conv2D Layer 3",
    "(f) Conv2D Layer 4",
    "(g) Output Layer",
]

# ===================== t-SNE 降维 =====================
print("执行 t-SNE 降维 (PCA→50 维预处理)...")
embeddings_2d = []
for i, (name, data) in enumerate(zip(layer_names, layer_outputs)):
    print(f"  {name} — 原始维度: {data.shape[1]}")
    if data.shape[1] > PCA_PRE_DIM:
        pca = PCA(n_components=PCA_PRE_DIM, random_state=42)
        data_reduced = pca.fit_transform(data)
    else:
        data_reduced = data

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, n_plot - 1),
                max_iter=800, learning_rate='auto', init='pca')
    emb = tsne.fit_transform(data_reduced)
    embeddings_2d.append(emb)

# ===================== 可视化 =====================
print("生成可视化...")
fig, axes = plt.subplots(2, 4, figsize=(20, 11))
axes = axes.flatten()
cmap = plt.cm.tab10
n_visible = np.minimum(n_classes, 10)

for i in range(7):
    ax = axes[i]
    emb = embeddings_2d[i]
    name = layer_names[i]

    for c in range(n_visible):
        mask = y_subset == c
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=[cmap(c)], label=f'Class {c}',
                   alpha=0.55, s=12)

    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    # 只在最后一个子图显示图例
    if i == 6:
        ax.legend(loc='upper left', fontsize=5, ncol=2,
                  bbox_to_anchor=(1.01, 1.0), borderaxespad=0.)

# 隐藏第 8 个空白子图
axes[7].set_visible(False)

plt.suptitle('t-SNE Visualization of 1D-2D JCNN Layer Outputs',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig("tsne_layer_outputs.png", dpi=300, bbox_inches="tight")
plt.show()
print("\n图片已保存至 tsne_layer_outputs.png")
