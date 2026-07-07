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


# ==================== 2. 对齐角度（测FC2） ====================
def compute_alignment_angle(model, layer='fc2'):
    with torch.no_grad():
        if layer == 'fc1':
            W, B = model.fc1.weight, model.fc1.B
        else:
            W, B = model.fc2.weight, model.fc2.B
        cos_sim = F.cosine_similarity(W.T, B, dim=1)
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
        angles = torch.acos(cos_sim) * 180 / 3.14159
        return angles.mean().item(), angles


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
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            _, output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return 100. * correct / total


# ==================== 4. 主程序（精简版） ====================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # --- 实验1：无预训练，只跑20 epoch ---
    print("\n===== Exp1: FA w/o pretrain (20 epochs) =====")
    model_wo = FANetwork().to(device)
    optimizer = torch.optim.Adam(model_wo.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(20):
        loss, acc = train_fa(model_wo, train_loader, optimizer, criterion, device)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            test_acc = test(model_wo, test_loader, device)
            print(f"Epoch {epoch + 1}: Loss={loss:.4f}, Test={test_acc:.2f}%")

    wo_angle, wo_angles = compute_alignment_angle(model_wo)

    # --- 实验2：预训练10 epoch + 微调20 epoch ---
    print("\n===== Exp2: Pretrain 10ep + Finetune 20ep =====")
    model_w = FANetwork().to(device)

    # 预训练
    PRETRAIN_SAMPLES = 50000
    noise_data = torch.randn(PRETRAIN_SAMPLES, 784)
    noise_labels = torch.randint(0, 10, (PRETRAIN_SAMPLES,))
    noise_loader = DataLoader(TensorDataset(noise_data, noise_labels), batch_size=64, shuffle=True)

    optimizer_pre = torch.optim.Adam(model_w.parameters(), lr=0.0001)

    alignment_history, alignment_epochs = [], []
    init_angle, _ = compute_alignment_angle(model_w)
    alignment_history.append(init_angle)
    alignment_epochs.append(0)
    print(f"Pretrain Epoch 0: FC2 Angle={init_angle:.2f}°")

    for epoch in range(10):
        loss, _ = train_fa(model_w, noise_loader, optimizer_pre, criterion, device)
        if (epoch + 1) % 2 == 0:
            angle, _ = compute_alignment_angle(model_w)
            alignment_history.append(angle)
            alignment_epochs.append(epoch + 1)
            print(f"Pretrain Epoch {epoch + 1}: Loss={loss:.4f}, FC2 Angle={angle:.2f}°")

    pretrain_angle, _ = compute_alignment_angle(model_w)

    # 微调
    print(">>> Finetune...")
    optimizer_ft = torch.optim.Adam(model_w.parameters(), lr=0.0001)
    for epoch in range(20):
        loss, acc = train_fa(model_w, train_loader, optimizer_ft, criterion, device)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            test_acc = test(model_w, test_loader, device)
            print(f"Finetune Epoch {epoch + 1}: Loss={loss:.4f}, Test={test_acc:.2f}%")

    final_angle, final_angles = compute_alignment_angle(model_w)

    # --- 画图 ---
    print("\n===== Generating Plots =====")

    # 图1：预训练角度变化曲线
    plt.figure(figsize=(8, 5))
    plt.plot(alignment_epochs, alignment_history, 'o-', color='blue', linewidth=2, markersize=6)
    plt.xlabel('Pretraining Epoch')
    plt.ylabel('FC2 Alignment Angle (°)')
    plt.title('Weight Alignment to Synaptic Feedback (FC2)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('alignment_curve_fc2.png', dpi=150)
    print("Saved: alignment_curve_fc2.png")
    plt.close()

    # 图2：三组对比
    model_random = FANetwork().to(device)
    rand_angle, rand_angles = compute_alignment_angle(model_random)

    plt.figure(figsize=(10, 5))
    bins = np.linspace(0, 180, 30)
    plt.hist(rand_angles.cpu().numpy(), bins=bins, alpha=0.5, label=f'Random ({rand_angle:.1f}°)', color='gray')
    plt.hist(wo_angles.cpu().numpy(), bins=bins, alpha=0.5, label=f'Data only ({wo_angle:.1f}°)', color='orange')
    plt.hist(final_angles.cpu().numpy(), bins=bins, alpha=0.5, label=f'Pretrain+Data ({final_angle:.1f}°)',
             color='blue')
    plt.xlabel('Alignment Angle (°)')
    plt.ylabel('Number of Neurons')
    plt.legend()
    plt.axvline(x=90, color='red', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig('alignment_dist_fc2.png', dpi=150)
    print("Saved: alignment_dist_fc2.png")
    plt.close()

    print(f"\n===== Summary =====")
    print(f"Random init:     {rand_angle:.2f}°")
    print(f"Data only:       {wo_angle:.2f}° (Δ={rand_angle - wo_angle:.2f}°)")
    print(f"After pretrain:  {pretrain_angle:.2f}° (Δ={rand_angle - pretrain_angle:.2f}°)")
    print(f"After finetune:  {final_angle:.2f}°")