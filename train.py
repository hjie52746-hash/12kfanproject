"""
训练脚本 — 1D-2D JCNN 轴承故障诊断
  数据预处理: .mat 加载 → DE信号提取 → 滑动窗口切片 → 标准化 → 6:1:3 划分
  模型:       JCNN (1×Conv1D + 4×Conv2D Blocks + 2×Dense)
  损失函数:   交叉熵 (Cross-Entropy)
  优化器:     Adam
  可视化:     训练曲线 / 混淆矩阵 / t-SNE / 分类报告
"""
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.io import loadmat
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from model import OneDTwoDJCNN

warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================================================================
# 第一部分：数据预处理
# ===============================================================================
def prepro(d_path, length=1200, number=500, normal=True, rate=None):
    """
    从指定路径加载 .mat 文件，切分并标准化，按比例划分训练/验证/测试集。
    rate 格式: [train_rate, val_rate, test_rate]，如 [0.6, 0.1, 0.3]
    """
    if rate is None:
        rate = [0.6, 0.1, 0.3]
    filenames = os.listdir(d_path)

    def capture(original_path):
        """加载目录内所有 .mat 文件，提取 DE_time 信号并 ravel 为 1D"""
        files = {}
        for i in filenames:
            file_path = os.path.join(original_path, i)
            file = loadmat(file_path)
            for key in file.keys():
                if 'DE_time' in key:
                    files[i] = file[key].ravel()
                    break
        return files

    def slice_enc(data, slice_rate=rate[1] + rate[2]):
        """
        滑动窗口切分样本。
        训练样本从信号开头按 step=150 依次截取 length=1200 的窗口；
        测试样本从训练样本结束位置之后开始截取，避免数据泄漏。
        """
        keys = data.keys()
        Train_Samples = {}
        Test_Samples = {}
        for i in keys:
            slice_data = data[i]
            samp_train = int(number * (1 - slice_rate))
            Train_sample = []
            Test_Sample = []

            for j in range(samp_train):
                sample = slice_data[j * 150: j * 150 + length]
                Train_sample.append(sample)

            offset = samp_train * 150 + length
            for h in range(number - samp_train):
                sample = slice_data[offset + h * 150: offset + h * 150 + length]
                Test_Sample.append(sample)
            Train_Samples[i] = Train_sample
            Test_Samples[i] = Test_Sample
        return Train_Samples, Test_Samples

    def add_labels(train_test):
        """按文件顺序为样本附加标签 (0, 1, 2, ...)"""
        X, Y = [], []
        label = 0
        for i in filenames:
            x = train_test[i]
            X += x
            Y += [label] * len(x)
            label += 1
        return X, Y

    def scalar_stand(Train_X, Test_X):
        """对训练集和测试集统一做标准化（在合并数据上拟合 scaler）"""
        data_all = np.vstack((Train_X, Test_X))
        scalar = StandardScaler().fit(data_all)
        Train_X = scalar.transform(Train_X)
        Test_X = scalar.transform(Test_X)
        return Train_X, Test_X

    def valid_test_slice(Test_X, Test_Y):
        """用分层采样将测试部分再切分为验证集和测试集"""
        test_size = rate[2] / (rate[1] + rate[2])
        ss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        Test_Y = np.asarray(Test_Y, dtype=np.int32)
        for train_index, test_index in ss.split(Test_X, Test_Y):
            X_valid, X_test = Test_X[train_index], Test_X[test_index]
            Y_valid, Y_test = Test_Y[train_index], Test_Y[test_index]
        return X_valid, Y_valid, X_test, Y_test

    # ---- 执行预处理流水线 ----
    data = capture(original_path=d_path)
    train, test = slice_enc(data)
    Train_X, Train_Y = add_labels(train)
    Test_X, Test_Y = add_labels(test)

    if normal:
        Train_X, Test_X = scalar_stand(Train_X, Test_X)

    Train_X = np.asarray(Train_X)
    Test_X = np.asarray(Test_X)
    Valid_X, Valid_Y, Test_X, Test_Y = valid_test_slice(Test_X, Test_Y)

    return Train_X, Train_Y, Valid_X, Valid_Y, Test_X, Test_Y


# ===============================================================================
# 第二部分：训练引擎
# ===============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        correct += (outputs.argmax(1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        outputs = model(X)
        loss = criterion(outputs, y)
        total_loss += loss.item() * X.size(0)
        correct += (outputs.argmax(1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, criterion, optimizer,
                num_epochs, device, patience=15):
    """完整训练流程，记录每个 epoch 的指标，支持早停"""
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc, best_epoch, no_improve = 0.0, 0, 0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{num_epochs}  "
                  f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc*100:.2f}%  "
                  f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc*100:.2f}%")

        if no_improve >= patience:
            print(f"早停于 epoch {epoch}，最佳验证准确率: {best_acc*100:.2f}% (epoch {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_acc


# ===============================================================================
# 第三部分：可视化
# ===============================================================================
def plot_training_curves(history, save_path="training_curves.png"):
    """绘制训练/验证损失与准确率曲线"""
    epochs = range(1, len(history['train_loss']) + 1)
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history['train_loss'], label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(epochs, history['val_loss'], label='Val Loss', color='#d62728', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2.plot(epochs, [a * 100 for a in history['train_acc']], label='Train Acc', color='#1f77b4', linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history['val_acc']], label='Val Acc', color='#d62728', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"训练曲线已保存至：{save_path}")


def plot_confusion_matrix(y_true, y_pred, labels, save_path="confusion_matrix.png"):
    """绘制归一化混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    _, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm[i, j]:.2f}' if cm[i, j] > 0 else '0',
                    ha='center', va='center', fontsize=6,
                    color='white' if cm[i, j] > 0.5 else 'black')

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix (Normalized)')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存至：{save_path}")


def plot_tsne(features, labels, label_names, save_path="tsne_features.png"):
    """t-SNE 降维可视化特征分布"""
    n_classes = len(np.unique(labels))
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features) - 1))
    features_2d = tsne.fit_transform(features)

    _, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.tab10
    for i in range(n_classes):
        mask = labels == i
        ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[cmap(i)], label=label_names[i] if i < len(label_names) else f'Class {i}',
                   alpha=0.6, s=20)
    ax.set_title('t-SNE Feature Visualization')
    ax.legend(loc='upper right', fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"t-SNE 图已保存至：{save_path}")


# ===============================================================================
# 第四部分：结果导出
# ===============================================================================
def save_training_log(history, filename="training_log.csv"):
    df = pd.DataFrame({
        "epoch": list(range(1, len(history['train_acc']) + 1)),
        "train_acc": history['train_acc'],
        "val_acc": history['val_acc'],
        "train_loss": history['train_loss'],
        "val_loss": history['val_loss'],
    })
    df.to_csv(filename, index=False, encoding="utf-8-sig")
    print(f"训练日志已保存至：{filename}")


def save_test_predictions(X_test, y_true, model, device, label_names, filename="test_predictions.csv"):
    """导出测试集预测结果（含每个类别的置信度）"""
    model.eval()
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, _ = model(X_tensor, return_features=True)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        y_pred = logits.argmax(1).cpu().numpy()

    df = pd.DataFrame({
        "sample_id": list(range(1, len(y_true) + 1)),
        "true_label": y_true,
        "pred_label": y_pred,
        "is_correct": (y_pred == y_true).astype(int),
    })
    for i in range(probs.shape[1]):
        name = label_names[i] if i < len(label_names) else f"class_{i}"
        df[f"{name}_confidence"] = probs[:, i]

    df.to_csv(filename, index=False, encoding="utf-8-sig")
    print(f"测试集预测结果已保存至：{filename}")
    return y_pred


# ===============================================================================
# 第五部分：主函数
# ===============================================================================
if __name__ == '__main__':
    # ==============================
    # 1. 配置参数
    # ==============================
    length = 1200       # 每个样本的信号长度
    number = 500         # 每个故障类型的最大样本数
    normal = True        # 是否标准化
    rate = [0.6, 0.1, 0.3]  # 训练:验证:测试 = 6:1:3

    # CRWU 凯斯西储大学轴承数据集路径
    base_dir = r'D:\风机数据集\CRWU凯斯西储大学轴承数据\CRWU'
    hp_dirs = ['0fanhp', '1fanhp', '2fanhp', '3fanhp']

    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"设备: {DEVICE}")
    print(f"数据集路径: {base_dir}")
    print(f"加载子目录: {hp_dirs}")
    print(f"数据划分比例: 训练 {rate[0]} / 验证 {rate[1]} / 测试 {rate[2]}")
    print(f"信号长度: {length}, 每类最大样本数: {number}")

    # ==============================
    # 2. 加载并预处理数据
    # ==============================
    x_train_lst, y_train_lst, x_valid_lst, y_valid_lst, x_test_lst, y_test_lst = [], [], [], [], [], []
    all_filenames = []

    for hp in hp_dirs:
        p = os.path.join(base_dir, hp)
        if not os.path.exists(p):
            print(f"跳过不存在的目录: {p}")
            continue
        print(f"\n处理目录: {p}")
        xt, yt, xv, yv, xte, yte = prepro(p, length, number, normal, rate)
        x_train_lst.append(xt)
        y_train_lst.append(yt)
        x_valid_lst.append(xv)
        y_valid_lst.append(yv)
        x_test_lst.append(xte)
        y_test_lst.append(yte)
        all_filenames.extend(os.listdir(p))

        print(f"  训练: {len(xt)}, 验证: {len(xv)}, 测试: {len(xte)}")

    x_train = np.vstack(x_train_lst)
    y_train = np.concatenate(y_train_lst).astype(int)
    x_valid = np.vstack(x_valid_lst)
    y_valid = np.concatenate(y_valid_lst).astype(int)
    x_test = np.vstack(x_test_lst)
    y_test = np.concatenate(y_test_lst).astype(int)

    # 打乱训练集
    idx = np.random.permutation(len(x_train))
    x_train, y_train = x_train[idx], y_train[idx]

    n_classes = len(np.unique(np.concatenate([y_train, y_valid, y_test])))
    print(f"\n总样本 — 训练: {len(x_train)}, 验证: {len(x_valid)}, 测试: {len(x_test)}")
    print(f"类别数: {n_classes}")

    # 生成标签名（跨 HP 取公共前缀）
    base_names = []
    for f in sorted(os.listdir(os.path.join(base_dir, hp_dirs[0]))):
        base = f.rsplit('_', 1)[0] if '_' in f else f.replace('.mat', '')
        base_names.append(base)
    label_names = base_names[:n_classes] if len(base_names) >= n_classes else [f'Class_{i}' for i in range(n_classes)]
    print(f"标签名: {label_names}")

    # ==============================
    # 3. 构建 DataLoader
    # ==============================
    train_dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(x_valid, dtype=torch.float32),
                                torch.tensor(y_valid, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(x_test, dtype=torch.float32),
                                 torch.tensor(y_test, dtype=torch.long))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ==============================
    # 4. 初始化模型并训练
    # ==============================
    model = OneDTwoDJCNN(num_classes=n_classes, signal_length=length).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\n{'='*60}")
    print(f"开始训练 — {NUM_EPOCHS} epochs, LR={LEARNING_RATE}, Batch={BATCH_SIZE}")
    print(f"{'='*60}")

    history, best_val_acc = train_model(
        model, train_loader, val_loader, criterion, optimizer,
        NUM_EPOCHS, DEVICE, patience=20
    )

    # ==============================
    # 5. 测试集评估
    # ==============================
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n{'='*60}")
    print(f"测试集结果 — Loss: {test_loss:.4f}, Accuracy: {test_acc*100:.2f}%")
    print(f"{'='*60}")

    y_pred = save_test_predictions(x_test, y_test, model, DEVICE, label_names,
                                   filename="test_predictions.csv")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=label_names[:n_classes], digits=4))

    # ==============================
    # 6. 可视化
    # ==============================
    save_training_log(history, "training_log.csv")
    plot_training_curves(history, "training_curves.png")
    plot_confusion_matrix(y_test, y_pred, label_names[:n_classes], "confusion_matrix.png")

    # t-SNE: 抽取测试集特征
    model.eval()
    test_tensor = torch.tensor(x_test[:2000], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        _, features = model(test_tensor, return_features=True)
    plot_tsne(features.cpu().numpy(), y_test[:2000], label_names[:n_classes], "tsne_features.png")

    # ==============================
    # 7. 保存模型
    # ==============================
    torch.save(model.state_dict(), "jcnn_model.pth")
    print("\n模型已保存至 jcnn_model.pth")
    print("全部完成!")
