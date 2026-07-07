import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np


# ==================== 1. 模型定义 ====================
class FA_Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_normal_(self.weight, nonlinearity='relu')
        self.register_buffer('B', torch.randn(out_features, in_features))
        self.x = None

    def forward(self, x):
        self.x = x
        return torch.mm(x, self.weight) + self.bias


class FANetwork(nn.Module):
    def __init__(self, input_size=784, hidden_size=100, output_size=10):
        super().__init__()
        self.fc1 = FA_Linear(input_size, hidden_size)
        self.fc2 = FA_Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = F.relu(self.fc1(x))
        out = self.fc2(h)
        return h, out


# ==================== 2. Gram矩阵有效秩计算 ====================
def gram_effective_rank(model, dataloader, device, max_samples=5000):
    """
    计算特征表示的Gram矩阵有效秩（论文Figure 4g,h的方法）
    Gram矩阵 = 特征向量的余弦相似度
    """
    model.eval()
    features_list = []
    total_samples = 0

    with torch.no_grad():
        for data, _ in dataloader:
            data = data.to(device)
            h, _ = model(data)
            features_list.append(h)
            total_samples += data.size(0)
            if total_samples >= max_samples:
                break

    # 拼接特征 [N, 100]
    features = torch.cat(features_list, dim=0)[:max_samples]

    # 归一化后计算Gram矩阵（余弦相似度）
    features_norm = F.normalize(features, dim=1)
    gram = torch.mm(features_norm, features_norm.T)  # [N, N]

    # 对Gram矩阵做SVD
    U, S, V = torch.svd(gram)
    # 只取正奇异值
    S = S[S > 1e-6]

    if len(S) == 0:
        return 0.0, S.cpu().numpy()

    # 计算有效秩
    p = S / S.sum()
    entropy = -(p * torch.log(p + 1e-10)).sum()
    erank = torch.exp(entropy)
    return erank.item(), S.cpu().numpy()


# ==================== 3. FA训练函数 ====================
def train_fa(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for data, target in dataloader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        h, output = model(data)
        loss = criterion(output, target)

        softmax_out = F.softmax(output, dim=1)
        delta_out = softmax_out - F.one_hot(target, num_classes=10).float()
        delta_h = torch.mm(delta_out, model.fc2.B) * (h > 0).float()

        x = model.fc1.x
        grad_W2 = torch.mm(h.T, delta_out)
        grad_b2 = delta_out.sum(dim=0)
        grad_W1 = torch.mm(x.T, delta_h)
        grad_b1 = delta_h.sum(dim=0)

        lr = optimizer.param_groups[0]['lr']
        with torch.no_grad():
            model.fc2.weight -= lr * grad_W2
            model.fc2.bias -= lr * grad_b2
            model.fc1.weight -= lr * grad_W1
            model.fc1.bias -= lr * grad_b1

        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
    return total_loss / len(dataloader), 100. * correct / total


def test(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in dataloader:
            data = data.to(device)
            target = target.to(device)
            _, output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return 100. * correct / total


# ==================== 4. 主程序 ====================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 数据加载
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    criterion = nn.CrossEntropyLoss()

    # --- 对照组1：随机初始化 ---
    print("\n===== Random Init =====")
    model_random = FANetwork().to(device)
    rand_erank, rand_S = gram_effective_rank(model_random, train_loader, device)
    print(f"Gram Matrix Effective Rank: {rand_erank:.2f}")

    # --- 对照组2：无预训练，数据训练20epoch ---
    print("\n===== Exp1: Data Training 20 epochs =====")
    model_data = FANetwork().to(device)
    optimizer = torch.optim.Adam(model_data.parameters(), lr=0.0001)

    for epoch in range(20):
        loss, acc = train_fa(model_data, train_loader, optimizer, criterion, device)
        if (epoch + 1) % 5 == 0:
            test_acc = test(model_data, test_loader, device)
            print(f"Epoch {epoch + 1}: Loss={loss:.4f}, Test={test_acc:.2f}%")

    data_erank, data_S = gram_effective_rank(model_data, train_loader, device)
    print(f"Gram Matrix Effective Rank: {data_erank:.2f}")

    # --- 实验组：预训练10epoch + 微调20epoch ---
    print("\n===== Exp2: Pretrain 10ep + Finetune 20ep =====")
    model_pre = FANetwork().to(device)

    # 预训练
    PRETRAIN_SAMPLES = 50000
    noise_data = torch.randn(PRETRAIN_SAMPLES, 784)
    noise_labels = torch.randint(0, 10, (PRETRAIN_SAMPLES,))
    noise_loader = DataLoader(TensorDataset(noise_data, noise_labels), batch_size=64, shuffle=True)

    optimizer_pre = torch.optim.Adam(model_pre.parameters(), lr=0.0001)

    # 记录预训练过程中Gram矩阵有效秩变化
    erank_history = []
    epochs_recorded = []

    for epoch in range(10):
        loss, _ = train_fa(model_pre, noise_loader, optimizer_pre, criterion, device)
        if (epoch + 1) % 2 == 0:
            e, _ = gram_effective_rank(model_pre, train_loader, device)
            erank_history.append(e)
            epochs_recorded.append(epoch + 1)
            print(f"Pretrain Epoch {epoch + 1}: Loss={loss:.4f}, Gram_ERank={e:.2f}")

    pre_erank, pre_S = gram_effective_rank(model_pre, train_loader, device)
    print(f"[After Pretrain] Gram ER: {pre_erank:.2f}")

    # 微调
    optimizer_ft = torch.optim.Adam(model_pre.parameters(), lr=0.0001)
    for epoch in range(20):
        loss, acc = train_fa(model_pre, train_loader, optimizer_ft, criterion, device)
        if (epoch + 1) % 5 == 0:
            test_acc = test(model_pre, test_loader, device)
            print(f"Finetune Epoch {epoch + 1}: Loss={loss:.4f}, Test={test_acc:.2f}%")

    final_erank, final_S = gram_effective_rank(model_pre, train_loader, device)
    print(f"[After Finetune] Gram ER: {final_erank:.2f}")

    # --- 可视化 ====================
    print("\n===== Generating Plots =====")

    # 图1：预训练过程中Gram有效秩变化
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_recorded, erank_history, 'o-', color='blue', linewidth=2, markersize=6)
    plt.xlabel('Pretraining Epoch')
    plt.ylabel('Gram Matrix Effective Rank')
    plt.title('Effective Dimensionality of Feature Representation')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gram_erank_curve.png', dpi=150)
    print("Saved: gram_erank_curve.png")
    plt.close()

    # 图2：奇异值谱对比
    plt.figure(figsize=(10, 5))
    plt.plot(rand_S[:100], 'o-', label=f'Random (ER={rand_erank:.1f})', alpha=0.7)
    plt.plot(data_S[:100], 's-', label=f'Data Only (ER={data_erank:.1f})', alpha=0.7)
    plt.plot(final_S[:100], '^-', label=f'Pretrain+Data (ER={final_erank:.1f})', alpha=0.7)
    plt.xlabel('Singular Value Index')
    plt.ylabel('Singular Value')
    plt.title('Singular Value Spectrum of Gram Matrix')
    plt.legend()
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('gram_spectrum.png', dpi=150)
    print("Saved: gram_spectrum.png")
    plt.close()

    # 图3：三组有效秩柱状图
    plt.figure(figsize=(8, 5))
    labels = ['Random Init', 'Data Only', 'Pretrain+Data']
    values = [rand_erank, data_erank, final_erank]
    colors = ['gray', 'orange', 'blue']
    plt.bar(labels, values, color=colors, alpha=0.7)
    plt.ylabel('Gram Matrix Effective Rank')
    plt.title('Effective Dimensionality Comparison')
    for i, v in enumerate(values):
        plt.text(i, v + 1, f'{v:.1f}', ha='center', fontsize=12)
    plt.tight_layout()
    plt.savefig('gram_erank_comparison.png', dpi=150)
    print("Saved: gram_erank_comparison.png")
    plt.close()

    # 总结
    print(f"\n{'=' * 50}")
    print("SUMMARY: Gram Matrix Effective Rank")
    print(f"{'=' * 50}")
    print(f"{'State':<20} {'Effective Rank':<15} {'Reduction':<15}")
    print(f"{'-' * 50}")
    print(f"{'Random Init':<20} {rand_erank:<15.2f} {'-':<15}")
    print(f"{'Data Only':<20} {data_erank:<15.2f} {rand_erank - data_erank:<15.2f}")
    print(f"{'Pretrain+Data':<20} {final_erank:<15.2f} {rand_erank - final_erank:<15.2f}")
    print(f"{'=' * 50}")