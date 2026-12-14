import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from pathlib import Path

# 固定随机种子，保证每次训练结果可复现
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)

# ============ 数据预处理 ============
# CIFAR-10 每个通道的均值/标准差（用于归一化，是公开的标准值）
mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

# 训练集：加数据增强（随机裁剪 + 随机水平翻转），再归一化
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
# 测试集：只归一化，不做增强
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

data_root = r"D:\智能算法设计与实践\data"

all_train_aug = torchvision.datasets.CIFAR10(
    root=data_root, train=True, download=False, transform=train_transform
)
all_train_eval = torchvision.datasets.CIFAR10(
    root=data_root, train=True, download=False, transform=test_transform
)
test_set = torchvision.datasets.CIFAR10(
    root=data_root, train=False, download=False, transform=test_transform
)

# 固定划分：45,000 张训练，5,000 张验证
indices = torch.randperm(50000, generator=torch.Generator().manual_seed(seed))
train_indices = indices[5000:].tolist()
val_indices = indices[:5000].tolist()

trainset = Subset(all_train_aug, train_indices)
val_set = Subset(all_train_eval, val_indices)

batch_size = 128
train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

# ============ 定义 CNN 模型 ============
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)   # 3x32x32 -> 32x32x32
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)                             # 长宽缩小一半
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # -> 64x16x16
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # -> 128x8x8
        self.bn3 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 4 * 4, 128)                     # 全连接层
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)                              # 输出 10 个类别

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 32x16x16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 64x8x8
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # 128x4x4
        x = x.view(x.size(0), -1)                        # 展平成一维
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = SimpleCNN().to(device)

# ============ 损失函数 + 优化器 ============
criterion = nn.CrossEntropyLoss()          # 分类问题常用的损失函数
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ============ 训练 ============
num_epochs = 20

def train_one_epoch():
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()          # 清空上一步的梯度
        outputs = model(images)        # 前向传播
        loss = criterion(outputs, labels)
        loss.backward()                # 反向传播，算梯度
        optimizer.step()               # 更新权重
        running_loss += loss.item()
        _, predictions = outputs.max(1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    return running_loss / len(train_loader), 100.0 * correct / total

def evaluate(loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():              # 测试阶段不计算梯度，省显存
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predictions = outputs.max(1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total

for epoch in range(1, num_epochs + 1):
    loss, train_acc = train_one_epoch()
    test_acc = evaluate(test_loader)
    print(f"Epoch {epoch:2d}/{num_epochs}  Loss={loss:.4f}  训练准确率={train_acc:.2f}%  测试准确率={test_acc:.2f}%")

print("训练完成！")

checkpoint_path = Path(__file__).resolve().parent / "simple_cnn_tune_checkpoint.pth"

torch.save({
    "epoch": num_epochs,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "test_accuracy": test_acc,
}, checkpoint_path)

print("模型已保存至：", checkpoint_path)
