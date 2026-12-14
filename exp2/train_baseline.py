"""CIFAR-10 基准实验。直接运行训练，--resume 目录 续训，--export-tb 目录 补写曲线。"""
import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SEED = 42
BATCH_SIZE = 128
LR = 0.001
EPOCHS = 20
PATIENCE = 0  # 基准实验看完整曲线。改为 5 可在连续 5 轮验证准确率未提高时停止。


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


def make_loaders(smoke, cuda):
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    augmented = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                    transforms.RandomHorizontalFlip(),
                                    transforms.ToTensor(), normalize])
    clean = transforms.Compose([transforms.ToTensor(), normalize])
    # 沿用原调优版的划分。验证图片不做随机裁剪或翻转。
    train = datasets.CIFAR10(DATA, train=True, transform=augmented, download=False)
    val = datasets.CIFAR10(DATA, train=True, transform=clean, download=False)
    ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED)).tolist()
    train_ids, val_ids = ids[5000:], ids[:5000]
    if smoke:
        train_ids, val_ids = train_ids[:256], val_ids[:128]
    options = dict(batch_size=BATCH_SIZE, num_workers=0, pin_memory=cuda)
    return (DataLoader(Subset(train, train_ids), shuffle=True, **options),
            DataLoader(Subset(val, val_ids), shuffle=False, **options))


def run_epoch(model, loader, device, optimizer=None):
    # 只有训练阶段更新参数。验证时关闭 Dropout，冻结批归一化统计量。
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, 100 * correct / count


def save_history(folder, rows):
    tmp = folder / "history.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(folder / "history.csv")


def draw(folder, rows):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 4), layout="constrained")
    epochs = [r["epoch"] for r in rows]
    best = max(rows, key=lambda r: r["val_acc"])["epoch"]
    for ax, key, title in zip(fig.subplots(1, 2), ["loss", "acc"], ["Cross-entropy", "Accuracy (%)"]):
        for split, label, color in [("train", "Train", "#2463A8"), ("val", "Validation", "#BC5018")]:
            ax.plot(epochs, [r[f"{split}_{key}"] for r in rows], ".-", label=label, color=color)
        ax.axvline(best, ls="--", color="#596673", label=f"Best validation accuracy (epoch {best})")
        ax.set(xlabel="Epoch", ylabel=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(folder / "curves.png", dpi=160)


def open_tb(folder, rows, required=False):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        if required:
            raise SystemExit("请先在 pytorch 环境安装 tensorboard。")
        print("未安装 TensorBoard，保留 CSV 和曲线图，之后可用 --export-tb 补写。")
        return None
    writer = SummaryWriter(str(folder / "tb"), purge_step=1 if rows else None)
    for row in rows:
        write_tb(writer, row)
    return writer


def write_tb(writer, row):
    for key in ("train_loss", "val_loss", "train_acc", "val_acc", "lr"):
        writer.add_scalar(key, float(row[key]), int(row["epoch"]))
    writer.flush()


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true", help="仅检查两轮小样本")
    group.add_argument("--resume", type=Path, help="指定已有实验目录")
    group.add_argument("--export-tb", type=Path, help="根据 CSV 补写 TensorBoard 日志")
    args = parser.parse_args()
    if args.export_tb:
        with (args.export_tb / "history.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        open_tb(args.export_tb, rows, required=True).close()
        print("日志已保存", args.export_tb / "tb")
        return

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    state = None
    if args.resume:
        folder = args.resume.resolve()
        state = torch.load(folder / "last.pth", map_location="cpu", weights_only=True)
        args.smoke = state["config"]["smoke"]
    else:
        prefix = "smoke" if args.smoke else "baseline"
        folder = HERE / "runs" / (prefix + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
        folder.mkdir(parents=True, exist_ok=False)
    epochs = 2 if args.smoke else EPOCHS
    config = dict(smoke=args.smoke, seed=SEED, batch_size=BATCH_SIZE, lr=LR, epochs=epochs,
                  optimizer="Adam", patience=PATIENCE, dropout=0.5, precision="FP32",
                  gpu=torch.cuda.get_device_name() if cuda else "CPU",
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    print("输出目录", folder, flush=True)
    print(config["gpu"], "小样本检查" if args.smoke else "正式基准实验", flush=True)
    if state and state["config"] != config:
        raise SystemExit("实验配置或设备有变化，请恢复原配置后续训。")
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    train, val = make_loaders(args.smoke, cuda)
    print(f"训练 {len(train.dataset)} 张，验证 {len(val.dataset)} 张。测试集保留到模型确定后。", flush=True)
    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rows = []
    best_acc, best_epoch = -1, 0
    if state:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        rows = state["history"]
        best_acc, best_epoch = state["best_acc"], state["best_epoch"]
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        if best_epoch == len(rows):
            save_checkpoint(folder / "best.pth", state)
        save_history(folder, rows)
    writer = open_tb(folder, rows)
    try:
        for epoch in range(len(rows) + 1, epochs + 1):
            if PATIENCE and len(rows) - best_epoch >= PATIENCE:
                print("触发早停")
                break
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            train_loss, train_acc = run_epoch(model, train, device, optimizer)
            if cuda:
                torch.cuda.synchronize()
            train_s = time.perf_counter() - start
            val_loss, val_acc = run_epoch(model, val, device)
            if cuda:
                torch.cuda.synchronize()
            row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                       val_loss=val_loss, val_acc=val_acc, lr=optimizer.param_groups[0]["lr"],
                       train_s=train_s, epoch_s=time.perf_counter() - start,
                       peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0)
            rows.append(row)
            improved = val_acc > best_acc
            if improved:
                best_acc, best_epoch = val_acc, epoch
            state = dict(epoch=epoch, config=config, model_state_dict=model.state_dict(),
                         optimizer_state_dict=optimizer.state_dict(), history=rows,
                         best_epoch=best_epoch, best_acc=best_acc, rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if cuda else None)
            save_checkpoint(folder / "last.pth", state)
            if improved:
                save_checkpoint(folder / "best.pth", state)
            save_history(folder, rows)
            if writer:
                write_tb(writer, row)
            print(f"Epoch {epoch:02d}/{epochs}  训练 {train_loss:.4f} / {train_acc:.2f}%  "
                  f"验证 {val_loss:.4f} / {val_acc:.2f}%  {row['epoch_s']:.1f}s  "
                  f"{row['peak_allocated_MiB']:.0f} MiB", "★ 最佳" if improved else "", flush=True)
    finally:
        if writer:
            writer.close()
    draw(folder, rows)
    print(f"最佳验证准确率 {best_acc:.2f}%（第 {best_epoch} 轮）")
    print(f"纯训练 {sum(r['train_s'] for r in rows):.1f}s，含验证 {sum(r['epoch_s'] for r in rows):.1f}s")
    print("结果目录", folder)


if __name__ == "__main__":
    main()
